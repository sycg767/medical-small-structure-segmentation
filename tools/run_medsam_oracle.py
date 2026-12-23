"""Run official MedSAM Oracle tight-box evaluation across the three frozen test splits."""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import label

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.medsam.adapter import load_model
from shared.aggregate import summarize
from shared.contracts import Prompt, SPEC_VERSION, validate_prompt
from shared.dataset import load_sample, read_samples, release_pins, sha256, verify
from shared.metrics import evaluate
from shared.paths import ROOT, data_root, task_root, weight_path

EXP_IDS = {"chase_db1": "C-EXP-004", "duke_dme": "C-EXP-005", "ultrasound": "C-EXP-006"}


def oracle_boxes(mask: np.ndarray, task_id: str) -> tuple[tuple[int, int, int, int], ...]:
    h, w = mask.shape
    if task_id == "chase_db1":
        ys, xs = np.nonzero(mask > 0)
        return ((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),)
    labeled, count = label(mask > 0, structure=np.ones((3, 3), dtype=np.int32))
    boxes = []
    for idx in range(1, count + 1):
        ys, xs = np.nonzero(labeled == idx)
        if ys.size < 4:
            continue
        boxes.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    if not boxes:
        ys, xs = np.nonzero(mask > 0)
        boxes.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    return tuple(boxes)


def git_head_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def run_task(task_id: str, device: str, seed: int = 42) -> dict:
    exp_id = EXP_IDS[task_id]
    run_id = f"C_medsam_{task_id}_oracle_001"
    dataset = task_root(data_root(), task_id)
    release = verify(dataset, task_id, pins=release_pins(task_id))
    rows = [r for r in read_samples(dataset, "test") if r.get("has_foreground") == "1"]

    base_cfg_path = ROOT / "configs" / f"medsam_{task_id}.json"
    cfg = json.loads(base_cfg_path.read_text(encoding="utf-8"))
    cfg["prompt_strategy"] = {
        "source": "oracle",
        "protocol": "gt_tight_box_v1",
        "box_rule": "foreground_union_tight_box" if task_id == "chase_db1" else "connected_components_tight_boxes_min4px",
        "selection_split_sha256": release["hashes"]["splits.csv"],
    }

    ckpt_path = weight_path(cfg["checkpoint_path"])
    ckpt_sha = sha256(ckpt_path)
    if ckpt_sha != cfg["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint SHA mismatch: {ckpt_sha}")

    exp_dir = ROOT / "experiments" / run_id
    pred_dir = exp_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pub_dir = ROOT / "results" / "member_c" / exp_id
    pub_dir.mkdir(parents=True, exist_ok=True)

    cfg_text = json.dumps(cfg, indent=2, ensure_ascii=False) + "\n"
    (exp_dir / "config.json").write_text(cfg_text, encoding="utf-8")
    (pub_dir / "config.json").write_text(cfg_text, encoding="utf-8")
    cfg_sha = sha256(pub_dir / "config.json")

    model = load_model(task_id=task_id, device=device, checkpoint_path=ckpt_path, config_path=base_cfg_path)

    # Warmup on first sample
    first_img, first_gt = load_sample(dataset, rows[0])
    first_boxes = oracle_boxes(first_gt, task_id)
    _ = model.predict(first_img, prompt=Prompt(first_boxes, "oracle"))
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    records = []
    prompts_log = []
    infer_times = []
    prompt_times = []

    for idx, row in enumerate(rows, 1):
        img, gt = load_sample(dataset, row)
        t0 = time.perf_counter()
        boxes = oracle_boxes(gt, task_id)
        prompt = Prompt(boxes, "oracle")
        validate_prompt(prompt, img.shape[:2])
        p_ms = (time.perf_counter() - t0) * 1000

        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        pred = model.predict(img, prompt=prompt)
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        i_ms = (time.perf_counter() - t1) * 1000

        Image.fromarray((pred * 255).astype(np.uint8), mode="L").save(pred_dir / f"{row['sample_id']}.png")
        m = evaluate(pred, gt)
        records.append(dict(sample_id=row["sample_id"], patient_id=row["patient_id"], status="ok", **m))
        prompts_log.append(dict(sample_id=row["sample_id"], n_boxes=len(boxes), boxes=boxes))
        prompt_times.append(p_ms)
        infer_times.append(i_ms)
        if idx % 50 == 0 or idx == len(rows):
            print(f"[{task_id}] {idx}/{len(rows)}  last_dice={m['dice']:.4f}  infer_ms={i_ms:.1f}", flush=True)

    expected_ids = {r["sample_id"] for r in rows}
    summary = summarize(records, expected_sample_ids=expected_ids)
    summary.update({
        "task_id": task_id,
        "model_id": "medsam",
        "split": "test",
        "prompt_mode": "oracle",
        "scope": "GT-positive oracle subset",
        "dataset_version": release["dataset_version"],
        "splits_sha256": release["hashes"]["splits.csv"],
        "run_id": run_id,
        "status": "PASS",
        "mean_timing_ms": {
            "prompt_ms": float(np.mean(prompt_times)),
            "inference_ms": float(np.mean(infer_times)),
            "total_ms": float(np.mean(prompt_times) + np.mean(infer_times)),
        },
    })

    run_meta = {
        "spec_version": SPEC_VERSION,
        "run_id": run_id,
        "experiment_id": exp_id,
        "model_id": "medsam",
        "task_id": task_id,
        "split": "test",
        "dataset_version": release["dataset_version"],
        "splits_sha256": release["hashes"]["splits.csv"],
        "dataset_files_sha256": release["hashes"]["dataset_files.sha256"],
        "dataset_meta_sha256": release["hashes"]["dataset_meta.json"],
        "checkpoint_sha256": ckpt_sha,
        "config_sha256": cfg_sha,
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") and torch.cuda.is_available() else None,
        "seed": seed,
        "prompt_mode": "oracle",
        "expected_samples": len(rows),
        "completed_samples": len(records),
        "failed_samples": 0,
        "status": "PASS",
        "command": ["python", "-m", "tools.run_medsam_oracle", "--task", task_id, "--device", device],
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.startswith("cuda") else 0,
        "code_commit_sha": git_head_sha(),
    }

    with (exp_dir / "per_sample.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    with (exp_dir / "prompts.jsonl").open("w", encoding="utf-8") as f:
        for item in prompts_log:
            f.write(json.dumps(item) + "\n")

    summary_text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    meta_text = json.dumps(run_meta, indent=2, allow_nan=False) + "\n"
    (exp_dir / "summary.json").write_text(summary_text, encoding="utf-8")
    (exp_dir / "run_meta.json").write_text(meta_text, encoding="utf-8")
    (pub_dir / "summary.json").write_text(summary_text, encoding="utf-8")
    (pub_dir / "run_meta.json").write_text(meta_text, encoding="utf-8")

    print(
        f"DONE {exp_id} ({task_id} oracle): "
        f"n={len(rows)}  dice={summary['gt_positive']['metrics']['dice']['patient_macro']:.4f}  "
        f"iou={summary['gt_positive']['metrics']['iou']['patient_macro']:.4f}  "
        f"hd95={summary['gt_positive']['metrics']['hd95']['patient_macro']:.2f}",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("chase_db1", "duke_dme", "ultrasound", "all"), default="all")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    tasks = ("chase_db1", "duke_dme", "ultrasound") if args.task == "all" else (args.task,)
    for tid in tasks:
        run_task(tid, args.device)


if __name__ == "__main__":
    main()
