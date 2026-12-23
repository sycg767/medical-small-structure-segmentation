"""Fit a hard-negative-aware localizer and crop verifier on ultrasound train only."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models.medsam.learned_prompts import INPUT_SHAPE, BoxLocalizer, propose
from models.medsam.ultrasound_prompt_v2 import BoxVerifier, normalized_boxes, proposal_crops
from shared.dataset import read_manifest, release_pins, sha256
from shared.paths import ROOT, data_root, task_root
from tools.run_medsam_ultrasound import write_json
from tools.validate_medsam_learned_prompts import augment, training_arrays

TASK = "ultrasound"
REFERENCE = ROOT / "experiments/C_medsam_ultrasound_val_learned_prompts_001"
SEED = 42
LOCALIZER_EPOCHS = 14
VERIFIER_EPOCHS = 15
BATCH_SIZE = 32
DEVICE = "cuda:0"


def save_weights(model, destination):
    temp = destination.with_suffix(".tmp")
    torch.save(model.state_dict(), temp)
    temp.replace(destination)


def fit_localizer(model, images, targets, directory):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0007, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, LOCALIZER_EPOCHS, eta_min=0.00007)
    weight = torch.tensor(4.0, device=DEVICE)
    h, w = INPUT_SHAPE
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h, device=DEVICE), torch.linspace(0, 1, w, device=DEVICE),
                            indexing="ij")
    coords = torch.stack((xx.flatten(), yy.flatten()), dim=1)
    history = []
    for epoch in range(1, LOCALIZER_EPOCHS + 1):
        model.train()
        running = torch.zeros((), device=DEVICE)
        batches = torch.randperm(len(images)).split(BATCH_SIZE)
        for indices in batches:
            x = images[indices].to(DEVICE, dtype=torch.float32) / 255
            y = targets[indices].to(DEVICE, dtype=torch.float32) / 255
            x, y = augment(x, y)
            actual = y.flatten(1)
            positives = actual.amax(1) > 0
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                heat, presence = model(x)
            logits = heat.float().flatten(1)
            prob = logits.sigmoid()
            positive_count = positives.sum().clamp_min(1)
            mass = (prob + actual).sum(1)
            dice = (1 - (2 * (prob * actual).sum(1) + 1e-6) / (mass + 1e-6))
            centroids = (prob.square() @ coords) / prob.square().sum(1, keepdim=True).clamp_min(1e-6)
            target_centroids = (actual @ coords) / actual.sum(1, keepdim=True).clamp_min(1e-6)
            offset = (centroids - target_centroids).abs().mean(1)
            spikes = logits.topk(max(1, logits.shape[1] // 256), dim=1).values
            hardest = F.softplus(spikes).mean(1)
            loss = (
                0.5 * F.binary_cross_entropy_with_logits(logits, actual, pos_weight=weight)
                + (0.5 * dice + 0.35 * offset).mul(positives).sum() / positive_count
                + 0.35 * hardest.mul(~positives).sum() / (~positives).sum().clamp_min(1)
                + 0.30 * F.binary_cross_entropy_with_logits(presence.float(), positives.float())
            )
            loss.backward()
            optimizer.step()
            running += loss.detach()
        schedule.step()
        value = float(running / len(batches))
        if not np.isfinite(value):
            raise ValueError("Nonfinite localizer loss")
        history.append({"epoch": epoch, "loss": value})
        print(f"Localizer {epoch}/{LOCALIZER_EPOCHS} loss={value:.4f}", flush=True)
    write_json(directory / "localizer_history.json", history)


def training_candidates(reference, localizer, images, targets, fallback):
    """Use high-response proposals from both models and jittered training GT boxes."""
    rng = np.random.default_rng(SEED)
    height, width = INPUT_SHAPE
    positions, boxes, labels = [], [], []
    reference.eval()
    localizer.eval()
    with torch.inference_mode():
        for start in range(0, len(images), BATCH_SIZE):
            batch = images[start:start + BATCH_SIZE].to(DEVICE, dtype=torch.float32) / 255
            heat = [model(batch)[0][:, 0].sigmoid().cpu().numpy() for model in (reference, localizer)]
            for index, (first, second) in enumerate(zip(*heat), start):
                target = targets[index, 0].numpy().astype(np.float32)
                total = target.sum()
                proposals = {box for patch in (first, second)
                             for box in propose(patch, INPUT_SHAPE, padding=0.04, max_boxes=2,
                                                fallback_size=fallback).boxes}
                if total:
                    yy, xx = np.nonzero(target)
                    left, top, right, bottom = int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1
                    box_w, box_h = right - left, bottom - top
                    proposals.add((left, top, right, bottom))
                    for shift, scale in ((rng.uniform(-0.16, 0.16, 2), 1.05),
                                         (rng.uniform(-0.14, 0.14, 2), 1.15),
                                         (rng.choice((-1.1, 1.1), 2), 1.0)):
                        cx = (left + right) / 2 + float(shift[0]) * box_w
                        cy = (top + bottom) / 2 + float(shift[1]) * box_h
                        proposals.add((max(0, int(cx - scale * box_w / 2)), max(0, int(cy - scale * box_h / 2)),
                                       min(width, int(cx + scale * box_w / 2)), min(height, int(cy + scale * box_h / 2))))
                for l, t, r, b in sorted(proposals):
                    if r <= l or b <= t:
                        continue
                    coverage = target[t:b, l:r].sum() / total if total else 0.0
                    if coverage >= 0.70 or coverage <= 0.25:
                        positions.append(index)
                        boxes.append((l, t, r, b))
                        labels.append(float(coverage >= 0.70))
    return (torch.tensor(positions), torch.tensor(normalized_boxes(boxes, INPUT_SHAPE), dtype=torch.float32),
            torch.tensor(labels, dtype=torch.float32))


def fit_verifier(model, images, positions, boxes, labels, directory):
    # Cache small crop tensors on the host. The input images remain in the frozen training set.
    crop_parts = []
    for index in torch.arange(len(positions)).split(128):
        x = images[positions[index]].to(DEVICE, dtype=torch.float32) / 255
        crops = proposal_crops(x, boxes[index].to(DEVICE))
        crop_parts.append((crops.cpu() * 255).round().to(torch.uint8))
    crops = torch.cat(crop_parts)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, VERIFIER_EPOCHS, eta_min=0.00010)
    positive_weight = ((labels == 0).sum() / (labels == 1).sum()).to(DEVICE)
    history = []
    for epoch in range(1, VERIFIER_EPOCHS + 1):
        model.train()
        running = torch.zeros((), device=DEVICE)
        batches = torch.randperm(len(labels)).split(72)
        for ids in batches:
            x = crops[ids].to(DEVICE, dtype=torch.float32) / 255
            candidate = boxes[ids].to(DEVICE)
            y = labels[ids].to(DEVICE)
            shape = (len(ids), 1, 1, 1)
            gain = torch.empty(shape, device=DEVICE).uniform_(0.85, 1.15)
            offset = torch.empty(shape, device=DEVICE).uniform_(-0.06, 0.06)
            x = (x * gain + offset).clamp(0, 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                prediction = model(x, candidate)
            logits = prediction.float()
            error = F.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=positive_weight)
            hard = (logits.sigmoid() - y).abs().detach()
            loss = (error * (0.25 + hard.square())).mean()
            loss.backward()
            optimizer.step()
            running += loss.detach()
        schedule.step()
        value = float(running / len(batches))
        if not np.isfinite(value):
            raise ValueError("Nonfinite verifier loss")
        history.append({"epoch": epoch, "loss": value})
        print(f"Verifier {epoch}/{VERIFIER_EPOCHS} loss={value:.4f}", flush=True)
    write_json(directory / "verifier_history.json", history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="C_medsam_ultrasound_val_prompt_v2_001")
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}:
        parser.error("Use a single directory name as run ID")
    directory = ROOT / "experiments" / args.run_id
    directory.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    root = task_root(data_root(), TASK)
    pins = release_pins(TASK)
    rows, hashes, release = read_manifest(root, TASK, pins=pins)
    train = [row for row in rows if row["split"] == "train"]
    ref_cfg = json.loads((REFERENCE / "config.json").read_bytes())
    ref_meta = json.loads((REFERENCE / "run_meta.json").read_bytes())
    checkpoint = REFERENCE / "localizer.pth"
    if (ref_cfg["train_split"] != "train" or ref_cfg["release_hashes"] != pins
            or ref_meta["localizer_sha256"] != sha256(checkpoint)):
        raise ValueError("Unverified training-only source checkpoint")
    initial = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = dict(task_id=TASK, train_split="train", selection_split="val", training_samples=len(train), seed=SEED,
               dataset_version=release["dataset_version"], release_hashes=pins, device=DEVICE,
               python=sys.version.split()[0], torch_version=str(torch.__version__),
               code_commit_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               localizer_epochs=LOCALIZER_EPOCHS, verifier_epochs=VERIFIER_EPOCHS,
               initial_localizer_sha256=ref_meta["localizer_sha256"], fallback_size=initial["fallback_size"],
               source_sha256={name: sha256(ROOT / name) for name in ("tools/train_ultrasound_prompt_v2.py",
                   "models/medsam/ultrasound_prompt_v2.py", "models/medsam/learned_prompts.py",
                   "tools/validate_medsam_learned_prompts.py")})
    write_json(directory / "config.json", cfg)
    start = time.perf_counter()
    images, targets, _ = training_arrays(root, train, hashes)
    print(f"Verified and prepared {len(images)} training images", flush=True)
    reference = BoxLocalizer().to(DEVICE)
    reference.load_state_dict(initial["state_dict"])
    localizer = BoxLocalizer().to(DEVICE)
    localizer.load_state_dict(initial["state_dict"])
    fit_localizer(localizer, images, targets, directory)
    save_weights(localizer, directory / "localizer_v2.pth")
    positions, boxes, labels = training_candidates(reference, localizer, images, targets, initial["fallback_size"])
    if not labels.any() or labels.all():
        raise ValueError("Training requires both matched and unmatched candidates")
    print(f"Verifier fitting on {len(labels)} train proposals ({int(labels.sum())} matches)", flush=True)
    verifier = BoxVerifier().to(DEVICE)
    fit_verifier(verifier, images, positions, boxes, labels, directory)
    save_weights(verifier, directory / "verifier_v2.pth")
    write_json(directory / "train_meta.json", dict(status="TRAIN_COMPLETE", elapsed_s=time.perf_counter() - start,
        config_sha256=sha256(directory / "config.json"), prompt_training_proposals=len(labels),
        prompt_training_matches=int(labels.sum()), weights={name: sha256(directory / name)
            for name in ("localizer_v2.pth", "verifier_v2.pth")}))


if __name__ == "__main__":
    main()
