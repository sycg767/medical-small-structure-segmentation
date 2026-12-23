"""Train a box localizer and compare frozen MedSAM prompts on validation data."""

import argparse
import csv
import json
import math
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models.medsam.adapter import load_model, read_config
from models.medsam.learned_prompts import INPUT_SHAPE, BoxLocalizer, input_pixels, propose
from shared.aggregate import summarize
from shared.contracts import SPEC_VERSION
from shared.dataset import dataset_path, load_sample, read_manifest, release_pins, sha256
from shared.metrics import evaluate
from shared.paths import ROOT, data_root, task_root
from tools.run_medsam_ultrasound import prompt_for, write_json

SETTINGS = {"duke_dme": (90, 12, 3, 10.0), "ultrasound": (22, 24, 1, 4.0)}
PADDINGS = {"tight": 0.04, "padded": 0.20}
GATES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def read_verified(root, row, hashes):
    for field, directory in (("image_path", "images"), ("mask_path", "masks")):
        relative = row[field]
        if sha256(dataset_path(root, relative, directory)) != hashes[relative]:
            raise ValueError(f"{directory} SHA mismatch for {row['sample_id']}")
    return load_sample(root, row)


def training_arrays(root, rows, hashes):
    def prepare(row):
        image, gt = read_verified(root, row, hashes)
        h, w = INPUT_SHAPE
        soft_target = np.array(Image.fromarray(gt * 255).resize((w, h), Image.Resampling.BOX))
        y, x = np.nonzero(gt)
        box_size = None if not y.size else ((x.max() - x.min() + 1) / gt.shape[1],
                                            (y.max() - y.min() + 1) / gt.shape[0])
        return input_pixels(image), soft_target, box_size

    with ThreadPoolExecutor(max_workers=8) as pool:
        images, targets, sizes = zip(*pool.map(prepare, rows))
    fallback = np.median([s for s in sizes if s is not None], axis=0).tolist()
    return torch.from_numpy(np.stack(images))[:, None], torch.from_numpy(np.stack(targets))[:, None], fallback


def augment(images, targets):
    n = len(images)
    scale = torch.empty(n, device=images.device).uniform_(0.90, 1.10)
    flip = torch.randint(2, (n,), device=images.device) * 2 - 1
    affine = torch.zeros((n, 2, 3), device=images.device)
    affine[:, 0, 0] = scale * flip
    affine[:, 1, 1] = scale
    affine[:, :, 2].uniform_(-0.10, 0.10)
    grid = F.affine_grid(affine, images.shape, align_corners=False)
    images = F.grid_sample(images, grid, padding_mode="border", align_corners=False)
    targets = F.grid_sample(targets, grid, align_corners=False)
    shape = (n, 1, 1, 1)
    gain = torch.empty(shape, device=images.device).uniform_(0.85, 1.15)
    offset = torch.empty(shape, device=images.device).uniform_(-0.06, 0.06)
    return (images * gain + offset).clamp(0, 1), targets


def fit(task, root, rows, hashes, device, model, output):
    epochs, batch_size, _, positive_weight = SETTINGS[task]
    started = time.perf_counter()
    images, targets, fallback = training_arrays(root, rows, hashes)
    print(f"[{task}] verified and prepared {len(images)} training images in {time.perf_counter() - started:.1f}s", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0001)
    weight = torch.tensor(positive_weight, device=device)
    history = []
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        batches = torch.randperm(len(images)).split(batch_size)
        for indices in batches:
            x = images[indices].to(device, dtype=torch.float32) / 255
            y = targets[indices].to(device, dtype=torch.float32) / 255
            x, y = augment(x, y)
            positive = y.amax((1, 2, 3)) > 0
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                heat, presence = model(x)
                probs = heat.float().sigmoid()
                overlap = (probs * y).sum((1, 2, 3))
                mass = (probs + y).sum((1, 2, 3))
                dice_loss = ((1 - (2 * overlap + 1e-6) / (mass + 1e-6)) * positive).sum() / positive.sum().clamp_min(1)
                heat_loss = F.binary_cross_entropy_with_logits(heat, y, pos_weight=weight)
                presence_loss = F.binary_cross_entropy_with_logits(presence, positive.float())
                loss = 0.5 * heat_loss + 0.5 * dice_loss + 0.4 * presence_loss
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach()
        scheduler.step()
        value = float(loss_sum / len(batches))
        if not math.isfinite(value):
            raise RuntimeError(f"Nonfinite training loss at epoch {epoch}")
        history.append(dict(epoch=epoch, loss=value, elapsed_s=round(time.perf_counter() - started, 2)))
        if epoch == 1 or epoch == epochs or epoch % 5 == 0:
            print(f"[{task}] epoch {epoch}/{epochs} loss={value:.4f} elapsed={time.perf_counter() - started:.1f}s", flush=True)
        write_json(output / "training_history.json", history)
    checkpoint = output / "localizer.pth"
    temporary = checkpoint.with_suffix(".tmp")
    torch.save({"state_dict": model.cpu().state_dict(), "fallback_size": fallback}, temporary)
    temporary.replace(checkpoint)
    model.to(device)


def box_metrics(prompt, gt, gt_pixels):
    if not gt_pixels:
        return None
    region = np.zeros(gt.shape, dtype=bool)
    for left, top, right, bottom in prompt.boxes:
        region[top:bottom, left:right] = True
    inside = int(np.count_nonzero(region & gt))
    return {"coverage": inside / gt_pixels, "union_area_fraction": float(region.mean()),
            "gt_mask_iou": inside / (gt_pixels + int(region.sum()) - inside)}


def measurements(task, root, rows, hashes, localizer, fallback, device, output, base_cfg_path):
    base = read_config(task, base_cfg_path)
    sam = load_model(task_id=task, device=str(device), config_path=base_cfg_path)
    localizer.eval()
    baseline = base["prompt_strategy"]
    _, _, max_boxes, _ = SETTINGS[task]
    names = ("baseline", *PADDINGS)
    records = []
    for name in names:
        (output / "predictions" / name).mkdir(parents=True, exist_ok=True)
    (output / "records").mkdir(exist_ok=True)
    for index, row in enumerate(rows, 1):
        sample = row["sample_id"]
        path = output / "records" / f"{sample}.json"
        if path.is_file():
            records.append(json.loads(path.read_bytes()))
            continue
        image, gt = read_verified(root, row, hashes)
        gt_pixels = int(gt.sum())
        with torch.inference_mode():
            x = torch.from_numpy(input_pixels(image))[None, None].to(device, dtype=torch.float32) / 255
            logits, presence = localizer(x)
            heat = logits[0, 0].sigmoid().cpu().numpy()
            score = presence.sigmoid().item()
        prompts = (prompt_for(image, baseline), *(propose(heat, gt.shape, padding=pad, max_boxes=max_boxes,
                                                        fallback_size=fallback) for pad in PADDINGS.values()))
        masks = sam.predict_many(image, prompts)
        identity = dict(sample_id=sample, patient_id=row["patient_id"], status="ok")
        item = dict(score=score, empty=dict(identity, **evaluate(np.zeros_like(gt), gt)), variants={})
        for name, prompt, mask in zip(names, prompts, masks):
            destination = output / "predictions" / name / f"{sample}.png"
            temporary = destination.with_suffix(".tmp")
            Image.fromarray(mask * 255).save(temporary, format="PNG")
            temporary.replace(destination)
            item["variants"][name] = dict(metrics=dict(identity, **evaluate(mask, gt)), boxes=prompt.boxes,
                                          localization=box_metrics(prompt, gt, gt_pixels))
        write_json(path, item)
        records.append(item)
        if index == len(rows) or index % 50 == 0:
            print(f"[{task}] MedSAM validation {index}/{len(rows)}", flush=True)
    return records


def positive_dice(summary):
    return summary["gt_positive"]["metrics"]["dice"]["patient_macro"]


def compare(records, sample_ids):
    def summarize_at(name, gate):
        rows = [item["variants"][name]["metrics"] if item["score"] >= gate else item["empty"] for item in records]
        summary = summarize(rows, expected_sample_ids=sample_ids)
        localization = [item["variants"][name]["localization"] for item in records
                        if item["variants"][name]["localization"] is not None]
        summary["ungated_positive_box_median"] = {key: float(np.median([r[key] for r in localization]))
                                                  for key in localization[0]}
        summary["gate"] = gate
        return summary

    baseline = summarize_at("baseline", 0.0)
    box_only = {name: summarize_at(name, 0.0) for name in PADDINGS}
    selected_padding = max(box_only, key=lambda name: positive_dice(box_only[name]))
    reference = box_only[selected_padding]
    candidates = {gate: summarize_at(selected_padding, gate) for gate in GATES}
    positives = reference["gt_positive"]["n_images"]
    allowed_new_misses = math.floor(0.10 * positives)
    eligible = [s for s in candidates.values() if
                s["all"]["n_complete_misses"] <= reference["all"]["n_complete_misses"] + allowed_new_misses
                and positive_dice(s) >= positive_dice(reference) - 0.02]
    selected = min(eligible, key=lambda s: (s["all"]["n_negative_false_positives"], -positive_dice(s), s["gate"]))
    return dict(baseline=baseline, box_only=box_only, selected_padding=selected_padding,
                gate_candidates=candidates, selected=selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=SETTINGS, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("--run-id accepts letters, numbers, hyphens and underscores")

    task = args.task
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    root = task_root(data_root(), task)
    pins = release_pins(task)
    rows, hashes, release = read_manifest(root, task, pins=pins)
    train = [row for row in rows if row["split"] == "train"]
    val = [row for row in rows if row["split"] == "val"]
    output = ROOT / "experiments" / args.run_id
    base_cfg = ROOT / "configs" / f"medsam_{task}_auto_v1.json"
    epochs, batch_size, max_boxes, positive_weight = SETTINGS[task]
    source_files = ("tools/validate_medsam_learned_prompts.py", "models/medsam/learned_prompts.py",
                    "models/medsam/adapter.py", "models/medsam/automatic_prompts.py", "shared/metrics.py",
                    "shared/aggregate.py", "tools/run_medsam_ultrasound.py")
    config = dict(
        task_id=task, model_id="medsam", split="val", train_split="train", prompt_mode="auto",
        prompt_protocol="learned_heatmap_box_presence_v1", spec_version=SPEC_VERSION, seed=args.seed,
        dataset_version=release["dataset_version"], splits_sha256=pins["splits.csv"], release_hashes=pins,
        base_config=base_cfg.relative_to(ROOT).as_posix(), base_config_sha256=sha256(base_cfg),
        checkpoint_sha256=read_config(task, base_cfg)["checkpoint_sha256"], device=str(device),
        torch_version=str(torch.__version__), python_version=sys.version.split()[0],
        code_commit_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        source_sha256={name: sha256(ROOT / name) for name in source_files},
        training=dict(n_images=len(train), input_shape=list(INPUT_SHAPE), epochs=epochs, batch_size=batch_size,
                      positive_heat_weight=positive_weight, optimizer="AdamW", lr=0.0015),
        validation=dict(n_images=len(val), max_boxes=max_boxes, paddings=PADDINGS, gate_candidates=list(GATES),
                        gate_rule="min negative FP with at most 10% added complete misses and <=0.02 positive Dice loss"),
    )
    provenance = output / "config.json"
    if args.resume:
        if json.loads(provenance.read_bytes()) != config:
            raise ValueError("Existing run configuration or sources differ")
    else:
        output.mkdir(exist_ok=False)
        write_json(provenance, config)

    model = BoxLocalizer().to(device)
    checkpoint = output / "localizer.pth"
    if not checkpoint.is_file():
        fit(task, root, train, hashes, device, model, output)
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model.load_state_dict(saved["state_dict"])
    print(f"[{task}] localizer ready; comparing prompts on all {len(val)} validation images", flush=True)
    records = measurements(task, root, val, hashes, model, saved["fallback_size"], device, output, base_cfg)
    outcome = compare(records, {row["sample_id"] for row in val})
    selected = outcome["selected"]
    padding = outcome["selected_padding"]
    write_json(output / "selected_prompt.json", dict(
        task_id=task, protocol=config["prompt_protocol"], score_threshold=selected["gate"], padding=PADDINGS[padding],
        max_boxes=max_boxes, fallback_size=saved["fallback_size"], localizer_sha256=sha256(checkpoint),
        input_shape=list(INPUT_SHAPE), baseline_checkpoint_sha256=config["checkpoint_sha256"],
    ))
    outcome.update(task_id=task, model_id="medsam", spec_version=SPEC_VERSION, split="val", prompt_mode="auto",
                   dataset_version=config["dataset_version"], splits_sha256=config["splits_sha256"])
    write_json(output / "summary.json", outcome)
    with (output / "per_sample.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ("variant", "presence_score", *records[0]["empty"])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in records:
            variants = {name: v["metrics"] for name, v in item["variants"].items()}
            variants["selected"] = variants[padding] if item["score"] >= selected["gate"] else item["empty"]
            for name, row in variants.items():
                writer.writerow(dict(variant=name, presence_score=item["score"], **row))
    write_json(output / "run_meta.json", dict(
        status="VAL_COMPLETE", command=[sys.executable, "-m", "tools.validate_medsam_learned_prompts", *sys.argv[1:]],
        config_sha256=sha256(provenance), localizer_sha256=sha256(checkpoint),
        device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        completed_samples=len(records),
    ))
    for name, summary in (("baseline", outcome["baseline"]), (padding, outcome["box_only"][padding]),
                          ("selected", selected)):
        print(f"[{task}] {name}: Dice all={summary['all']['metrics']['dice']['patient_macro']:.4f} "
              f"positive={positive_dice(summary):.4f} FP={summary['all']['n_negative_false_positives']} "
              f"misses={summary['all']['n_complete_misses']} gate={summary['gate']:.2f}", flush=True)


if __name__ == "__main__":
    main()
