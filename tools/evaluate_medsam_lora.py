"""Evaluate merged MedSAM LoRA weights with frozen prompts, then register full runs."""

import argparse
import csv
import json
import subprocess
import sys
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models.medsam.adapter import load_model, scale_boxes
from scripts.evaluate import evaluate_directory
from scripts.summarize_results import FIELDS, REGISTER, render_benchmark
from shared.contracts import SPEC_VERSION, validate_mask
from shared.dataset import read_manifest, release_pins, sha256
from shared.paths import ROOT, data_root, task_root
from tools.finetune_medsam import preprocess_image
from tools.finetune_medsam_lora import DEVICE, PLANS, output_path, recipe
from tools.medsam_joint_inputs import image_prompts, read_image, save_json
from tools.run_medsam_ultrasound import examples


def freeze(task, folder):
    plan = json.loads((folder / "recipe.json").read_bytes())
    trained = json.loads((folder / "trained.json").read_bytes())
    if plan != recipe(task) or trained["recipe_sha256"] != sha256(folder / "recipe.json"):
        raise ValueError("Training code or inputs changed")
    base_dir = ROOT / "results/member_c" / plan["parent"]
    base = json.loads((base_dir / "config.json").read_bytes())
    cfg = {k: base[k] for k in ("spec_version", "task_id", "model_id", "preprocess", "input_size_or_patch",
                                "threshold", "postprocess", "prompt_strategy")}
    cfg.update({k: trained[k] for k in ("checkpoint_path", "checkpoint_sha256", "dataset_version")})
    cfg.update(experiment_id=plan["experiment_id"], source="local:medsam_joint_lora_" + task + "_001",
               splits_sha256=plan["release_hashes"]["splits.csv"], split="test", prompt_mode="auto",
               seed=plan["seed"], code_commit_sha=plan["code_commit_sha"], finetune=plan,
               selected=trained["best"], eval_precision="float32",
               eval_sources={p: sha256(ROOT / p) for p in ("tools/evaluate_medsam_lora.py",
                             "tools/run_medsam_ultrasound.py", "scripts/evaluate.py")})
    path = folder / "config.json"
    if path.exists() and json.loads(path.read_bytes()) != cfg:
        raise ValueError("Evaluation config changed")
    save_json(path, cfg)
    return cfg, trained


def prefetch(rows, prompts, root, hashes):
    """Bound CPU RAM while overlapping official CPU resize with GPU inference."""
    def load(row):
        image = read_image(root, row, hashes)
        prompt = prompts[row["sample_id"]]
        return image, prompt, preprocess_image(image) if prompt.boxes else None

    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = deque()
        for row in rows:
            pending.append((row, pool.submit(load, row)))
            if len(pending) >= 6:
                r, future = pending.popleft()
                yield r, future.result()
        while pending:
            r, future = pending.popleft()
            yield r, future.result()


@torch.inference_mode()
def predict_ready(predictor, image, prompt, tensor):
    """Use the same original-space probability interpolation and union as the adapter."""
    shape = image.shape[:2]
    if tensor is None:
        return predictor.predict(image, prompt=prompt)
    sam = predictor.model
    embedding = sam.image_encoder(tensor.to(DEVICE))
    pe = sam.prompt_encoder.get_dense_pe()
    mask = np.zeros(shape, np.uint8)
    for box in torch.as_tensor(scale_boxes(prompt.boxes, shape), device=DEVICE):
        sparse, dense = sam.prompt_encoder(points=None, boxes=box.view(1, 1, 4), masks=None)
        logits, _ = sam.mask_decoder(image_embeddings=embedding, image_pe=pe,
                                    sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                    multimask_output=False)
        prob = F.interpolate(logits.sigmoid(), size=shape, mode="bilinear", align_corners=False)
        mask |= (prob[0, 0] > predictor.threshold).cpu().numpy().astype(np.uint8)
    validate_mask(mask, shape)
    return mask


def infer(folder, cfg, rows, root, hashes):
    task = cfg["task_id"]
    prompts = image_prompts(root, rows, hashes, cfg["prompt_strategy"])
    predictor = load_model(task_id=task, device=DEVICE, config_path=folder / "config.json")
    traces, pred = folder / "records", folder / "predictions"
    for path in (traces, pred):
        path.mkdir(exist_ok=True)
    todo = []
    for row in rows:
        sid = row["sample_id"]
        boxes = [list(b) for b in prompts[sid].boxes]
        if task != "chase_db1":
            prior = ROOT / "experiments" / f"C_medsam_{task}_test_learned_prompts_001" / "records"
            if json.loads((prior / f"{sid}.json").read_bytes())["boxes"] != boxes:
                raise ValueError("Prompt mismatch vs frozen baseline")
        trace = traces / f"{sid}.json"
        if trace.exists():
            old = json.loads(trace.read_bytes())
            if old["boxes"] != boxes or old["sha256"] != sha256(pred / f"{sid}.png"):
                raise ValueError("Cached prediction mismatch")
        else:
            todo.append(row)
    matched = False
    for pos, (row, (image, prompt, tensor)) in enumerate(prefetch(todo, prompts, root, hashes), 1):
        mask = predict_ready(predictor, image, prompt, tensor)
        if prompt.boxes and not matched:
            if not np.array_equal(mask, predictor.predict(image, prompt=prompt)):
                raise ValueError("Prefetch and adapter predictions disagree")
            matched = True
            print(task, "first prompted prediction agrees pixel-for-pixel with load_model.predict", flush=True)
        sid = row["sample_id"]
        path = pred / f"{sid}.png"
        temp = path.with_suffix(".tmp")
        Image.fromarray(mask * 255).save(temp, format="PNG")
        temp.replace(path)
        save_json(traces / f"{sid}.json", dict(boxes=prompt.boxes, sha256=sha256(path)))
        if pos % 50 == 0 or pos == len(todo):
            print(task, f"saved {pos + len(rows)-len(todo)}/{len(rows)}", flush=True)
    return sum(bool(p.boxes) for p in prompts.values())


def write_table(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def patients(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["patient_id"]].append(row)
    for pid, rows in groups.items():
        positive = [r for r in rows if r["gt_positive"]]
        yield dict(patient_id=pid, n_images=len(rows), n_positive=len(positive),
                   dice=mean(r["dice"] for r in rows), iou=mean(r["iou"] for r in rows),
                   positive_dice=mean(r["dice"] for r in positive) if positive else None,
                   positive_iou=mean(r["iou"] for r in positive) if positive else None,
                   negative_fp=sum(r["empty_case"] == "pred_only" for r in rows),
                   positive_empty=sum(r["empty_case"] == "gt_only" for r in rows))


def register(folder, cfg, summary, meta):
    target = ROOT / "results/member_c" / cfg["experiment_id"]
    row = dict(experiment_id=target.name, kind="extension", owner="C", model_id="medsam",
               task_id=cfg["task_id"], code_commit_sha=cfg["code_commit_sha"], dataset_version=cfg["dataset_version"],
               splits_sha256=cfg["splits_sha256"], config_path=(target/"config.json").relative_to(ROOT).as_posix(),
               weight_source=cfg["source"], checkpoint_sha256=cfg["checkpoint_sha256"], seed=str(cfg["seed"]),
               evaluation_version=SPEC_VERSION, prompt_protocol="auto", status="PASS",
               result_path=(target/"summary.json").relative_to(ROOT).as_posix())
    render_benchmark()
    before = REGISTER.read_bytes()
    with REGISTER.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames) != FIELDS:
            raise ValueError("Invalid experiment registry header")
        previous = list(reader)
    existing = [r for r in previous if r["experiment_id"] == target.name]
    if existing and existing != [row]:
        raise ValueError("Experiment ID conflict")
    target.mkdir(exist_ok=True)
    for key, value in (("config", cfg), ("summary", summary), ("run_meta", meta)):
        path = target / (key + ".json")
        if path.exists():
            if path.read_bytes() != (folder / path.name).read_bytes():
                raise ValueError("Conflicting existing public evidence")
        else:
            save_json(path, value)
    if not existing:
        temp = REGISTER.with_suffix(".lora.tmp")
        write_table(temp, previous + [row])
        if REGISTER.read_bytes() != before:
            raise ValueError("Registry edited concurrently")
        temp.replace(REGISTER)
    subprocess.run([sys.executable, "scripts/summarize_results.py"], cwd=ROOT, check=True)


def run(task):
    folder = output_path(task)
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    cfg, trained = freeze(task, folder)
    root = task_root(data_root(), task)
    manifest, hashes, proof = read_manifest(root, task, pins=release_pins(task))
    rows = [r for r in manifest if r["split"] == "test"]
    print("Evaluating", cfg["experiment_id"], task, len(rows), flush=True)
    prompted = infer(folder, cfg, rows, root, hashes)
    print(task, "verifying frozen release and recomputing original-space metrics", flush=True)
    records, summary = evaluate_directory(task, "test", folder / "predictions", model="medsam", prompt_mode="auto")
    write_table(folder / "per_sample.csv", records)
    write_table(folder / "per_patient.csv", list(patients(records)))
    examples(records, {r["sample_id"]: r for r in rows}, folder, root)
    summary.update(baseline_experiment_id=cfg["finetune"]["parent"], experiment_id=cfg["experiment_id"],
                   status="PASS", prompt_strategy_id=cfg["prompt_strategy"]["protocol"])
    meta = {k: cfg[k] for k in ("task_id", "model_id", "experiment_id", "code_commit_sha", "dataset_version",
                               "splits_sha256", "checkpoint_sha256", "split", "prompt_mode", "seed")}
    meta.update(status="PASS", expected_samples=len(rows), completed_samples=len(records), failed_samples=0,
                config_sha256=sha256(folder / "config.json"), training=trained.copy(), prompted_samples=prompted,
                device=DEVICE, gpu=torch.cuda.get_device_name(0), evaluation_version=SPEC_VERSION,
                torch_version=str(torch.__version__), command=["python", "-m", "tools.evaluate_medsam_lora",
                "--task", task], eval_session_s=time.monotonic()-started, eval_peak_bytes=torch.cuda.max_memory_allocated())
    meta["training"]["command"] = ["python", "-m", "tools.finetune_medsam_lora", *trained["command"][2:]]
    meta_path = folder / "run_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_bytes())
    save_json(folder / "summary.json", summary)
    save_json(meta_path, meta)
    register(folder, cfg, summary, meta)
    for group in ["all", "gt_positive"]:
        print(task, group, {k: round(v["patient_macro"], 6) if v["patient_macro"] is not None else None
                            for k, v in summary[group]["metrics"].items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task", required=True, choices=[*PLANS, "all"])
    args = cli.parse_args()
    for task_id in (PLANS if args.task == "all" else [args.task]):
        run(task_id)
        torch.cuda.empty_cache()
