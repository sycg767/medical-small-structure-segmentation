"""Validate automatic box candidates and evaluate frozen MedSAM runs on the local GPU."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from models.medsam.adapter import load_model, read_config
from shared.aggregate import summarize
from shared.contracts import Prompt, SPEC_VERSION, TASK_IDS, validate_mask
from shared.metrics import evaluate
from shared.dataset import release_pins, sha256, verify
from shared.paths import data_root, task_root

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda:0"
SEED = 42
WARMUP = 1
STRATEGIES = {
    "center_medium": [0.27, 0.22, 0.73, 0.78],
    "upper_medium": [0.27, 0.12, 0.73, 0.62],
    "center_tight": [0.34, 0.28, 0.66, 0.72],
}
METRIC_FIELDS = ("dice", "iou", "precision", "recall", "hd95", "hd95_unit", "tp", "fp", "fn", "tn",
                 "gt_positive", "pred_positive", "empty_case")
FIELDS = ("sample_id", "patient_id", "status", "error", *METRIC_FIELDS, "inference_ms", "prompt_ms", "total_ms")


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8", newline="\n")
    temporary.replace(path)


def log(directory, message):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    with (directory / "logs.txt").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def prompt_for(image, strategy):
    if "region" in strategy:
        from models.medsam.automatic_prompts import candidate_prompt
        return candidate_prompt(image, strategy)
    if int(image.max()) - int(image.min()) < strategy["min_dynamic_range"]:
        return Prompt((), "auto")
    h, w = image.shape[:2]
    x0, y0, x1, y1 = strategy["relative_box"]
    box = (int(x0 * w), int(y0 * h), int(np.ceil(x1 * w)), int(np.ceil(y1 * h)))
    return Prompt((box,), "auto")


def validation_sample(rows):
    grouped = defaultdict(list)
    for row in rows:
        if row["split"] == "val":
            grouped[row["patient_id"], row["has_foreground"]].append(row)
    pilot = []
    for _, group in sorted(grouped.items()):
        ranked = sorted(group, key=lambda row: hashlib.sha256(f'{SEED}/{row["sample_id"]}'.encode()).digest())
        pilot.extend(ranked[:4])
    return sorted(pilot, key=lambda row: row["sample_id"])


def pixels(path, mode):
    with Image.open(path) as image:
        return np.array(image.convert(mode))


def examples(rows, manifest, directory, dataset):
    positives = [r for r in rows if r["gt_positive"]]
    false_positive = [r for r in rows if r["empty_case"] == "pred_only"]
    choices = {}
    if positives:
        choices["best_positive"] = max(positives, key=lambda r: r["dice"])
        choices["worst_positive"] = min(positives, key=lambda r: r["dice"])
    if false_positive:
        choices["negative_false_positive"] = max(false_positive, key=lambda r: r["fp"])
    target = directory / "examples"
    target.mkdir(exist_ok=True)
    for label, row in choices.items():
        sample = row["sample_id"]
        source = manifest[sample]
        rgb = pixels(dataset / source["image_path"], "RGB")
        gt = pixels(dataset / source["mask_path"], "L") != 0
        prediction = pixels(directory / "predictions" / f"{sample}.png", "L") != 0
        overlay = rgb.copy()
        for mask, color in ((gt, np.array([50, 230, 170])), (prediction, np.array([255, 160, 70]))):
            overlay[mask] = (overlay[mask] * 0.50 + color * 0.50).astype(np.uint8)
        Image.fromarray(overlay).save(target / f"{label}_{sample}.png")
    write_json(target / "index.json", {label: {k: row[k] for k in ("sample_id", "dice", "fp", "fn")}
                                      for label, row in choices.items()})


def run(task, rows, strategy, model_config, release, split, run_id, resume):
    import torch

    directory = ROOT / "experiments" / run_id
    dataset = task_root(data_root(), task)
    strategy_id = strategy["strategy_id"]
    config = {**read_config(task, model_config), "prompt_strategy": strategy}
    config_bytes = (json.dumps(config, ensure_ascii=False, indent=2) + "\n").encode()
    cfg_sha = hashlib.sha256(config_bytes).hexdigest()
    try:
        code_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL,
                                           text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        code_sha = None
    metadata = dict(spec_version=SPEC_VERSION, run_id=run_id, model_id="medsam", task_id=task, split=split,
                    code_commit_sha=code_sha,
                    dataset_version=release["dataset_version"], splits_sha256=release["hashes"]["splits.csv"],
                    dataset_files_sha256=release["hashes"]["dataset_files.sha256"],
                    dataset_meta_sha256=release["hashes"]["dataset_meta.json"],
                    checkpoint_sha256=config["checkpoint_sha256"], config_sha256=cfg_sha,
                    predictor_source_sha256=sha256(ROOT / "models/medsam/adapter.py"),
                    runner_source_sha256=sha256(Path(__file__)), shared_metrics_sha256=sha256(ROOT / "shared/metrics.py"),
                    prompt_source_sha256=sha256(ROOT / "models/medsam/automatic_prompts.py") if "region" in strategy else None,
                    device=DEVICE, gpu=torch.cuda.get_device_name(0), seed=SEED, prompt_mode="auto",
                    environment_versions={"python": sys.version.split()[0], "torch": str(torch.__version__),
                        "cuda": torch.version.cuda, **{name: importlib.metadata.version(name) for name in
                        ("numpy", "scipy", "Pillow", "scikit-image", "segment-anything")}},
                    timing_protocol=dict(warmup=WARMUP, batch_size=1, precision="float32", cuda_sync=True,
                                         load_and_io_excluded=True, prompt_ms_recorded_separately=True),
                    expected_samples=len(rows), completed_samples=0, failed_samples=0, status="RUNNING",
                    command=[sys.executable, "-m", "tools.run_medsam_ultrasound", *sys.argv[1:]])
    config_path = directory / "config.json"
    meta_path = directory / "run_meta.json"
    if directory.exists():
        if not resume:
            raise FileExistsError(f"Run exists: {run_id}")
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        dynamic = {"completed_samples", "failed_samples", "status", "command"}
        if any(existing[key] != value for key, value in metadata.items() if key not in dynamic) or sha256(config_path) != cfg_sha:
            raise ValueError(f"Existing run does not match the frozen inputs: {run_id}")
        if existing["status"] == "PASS":
            return json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    else:
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "predictions").mkdir()
        (directory / "records").mkdir()
        config_path.write_bytes(config_bytes)
    manifest = {row["sample_id"]: row for row in rows}
    if not rows or len(manifest) != len(rows):
        raise ValueError("Invalid sample set")
    write_json(meta_path, metadata)
    log(directory, f"START {strategy_id}, {split}, {len(rows)} expected samples, {DEVICE}")
    predictor = load_model(task_id=task, device=DEVICE, config_path=config_path)
    first = pixels(dataset / rows[0]["image_path"], "RGB")
    predictor.predict(first, prompt=prompt_for(first, strategy))
    torch.cuda.synchronize(DEVICE)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    measurements, prompts = [], []
    for index, row in enumerate(rows, 1):
        sample = row["sample_id"]
        shape = int(row["height"]), int(row["width"])
        record_path = directory / "records" / f"{sample}.json"
        prediction_path = directory / "predictions" / f"{sample}.png"
        previous = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else None
        if previous and previous["row"]["status"] == "ok":
            if previous["prediction_sha256"] != sha256(prediction_path):
                raise ValueError(f"Prediction changed during resume: {sample}")
            result, trace = previous["row"], previous["prompt"]
        else:
            result = dict(sample_id=sample, patient_id=row["patient_id"], status="ok", error="")
            trace = dict(sample_id=sample, source="auto", boxes=[], strategy_id=strategy_id, prompt_ms=None)
            pred_hash = None
            try:
                image = pixels(dataset / row["image_path"], "RGB")
                start = time.perf_counter()
                prompt = prompt_for(image, strategy)
                prompt_ms = (time.perf_counter() - start) * 1000
                trace.update(boxes=prompt.boxes, prompt_ms=prompt_ms, zero_proposals=not prompt.boxes)
                torch.cuda.synchronize(DEVICE)
                start = time.perf_counter()
                prediction = predictor.predict(image, prompt=prompt)
                torch.cuda.synchronize(DEVICE)
                inference_ms = (time.perf_counter() - start) * 1000
                validate_mask(prediction, shape)
                # The evaluation loop loads the reference only after generating the prompt and prediction.
                gt = (pixels(dataset / row["mask_path"], "L") != 0).astype(np.uint8)
                result.update(evaluate(prediction, gt), inference_ms=inference_ms,
                              prompt_ms=prompt_ms, total_ms=inference_ms + prompt_ms)
                temp_pred = prediction_path.with_suffix(".tmp")
                Image.fromarray(prediction * 255).save(temp_pred, format="PNG")
                temp_pred.replace(prediction_path)
                pred_hash = sha256(prediction_path)
            except (ValueError, RuntimeError, OSError) as error:
                result = dict(sample_id=sample, patient_id=row["patient_id"], status="error", error=str(error))
                log(directory, f"ERROR {sample}: {error}")
            write_json(record_path, dict(row=result, prompt=trace, prediction_sha256=pred_hash))
        measurements.append(result)
        prompts.append(trace)
        metadata["completed_samples"] += result["status"] == "ok"
        metadata["failed_samples"] += result["status"] == "error"
        if index == 1 or index % 20 == 0 or index == len(rows):
            log(directory, f"Processed {index}/{len(rows)}, failed={metadata['failed_samples']}")
            write_json(meta_path, metadata)
        if result["status"] == "error":
            # Keep GPU/IO failures visible and permit a targeted resume without treating them as empty masks.
            break

    with (directory / "per_sample.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(measurements)
    with (directory / "prompts.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for trace in prompts:
            stream.write(json.dumps(trace, allow_nan=False) + "\n")
    if metadata["failed_samples"]:
        metadata["status"] = "PARTIAL"
        write_json(meta_path, metadata)
        raise RuntimeError(f"Incomplete evaluation: {run_id}")
    if {p.stem for p in (directory / "predictions").glob("*.png")} != set(manifest):
        raise RuntimeError("Predictions do not cover the expected sample set")
    summary = summarize(measurements, expected_sample_ids=set(manifest))
    summary.update(strategy_id=strategy_id, split=split, run_id=run_id, status="PASS",
                   zero_proposals=sum(trace["zero_proposals"] for trace in prompts),
                   mean_timing_ms={field: float(np.mean([r[field] for r in measurements]))
                                   for field in ("inference_ms", "prompt_ms", "total_ms")})
    if split == "test":
        examples(measurements, manifest, directory, dataset)
    write_json(directory / "summary.json", summary)
    metadata.update(status="PASS", cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(DEVICE))
    write_json(meta_path, metadata)
    log(directory, f"PASS {run_id}, {len(rows)} samples")
    return summary


def main(task, stage, resume):
    import torch

    if SPEC_VERSION != "1.3" or not torch.cuda.is_available():
        raise RuntimeError("Shared v1.3 and local CUDA are required")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    dataset = task_root(data_root(), task)
    base_config = ROOT / f"configs/medsam_{task}.json"
    final_config = ROOT / f"configs/medsam_{task}_auto_v1.json"
    release = verify(dataset, task, pins=release_pins(task))
    with (dataset / "splits.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if stage in ("val", "both"):
        scores = {}
        if task == "ultrasound":
            pilot = validation_sample(rows)
            pilot_method = "up to four positive and four negative frames per validation patient, SHA256 rank with seed 42"
            candidates = {name: dict(strategy_id=name, relative_box=box, min_dynamic_range=8,
                                      source="auto", protocol="spatial_prior_single_box_v1")
                          for name, box in STRATEGIES.items()}
        else:
            pilot = [row for row in rows if row["split"] == "val"]
            pilot_method = "all images of the frozen validation split"
            profile = ROOT / "configs/medsam_prompt_candidates_v1.json"
            settings = json.loads(profile.read_text(encoding="utf-8"))[task]
            candidates = {name: {**settings[name], "strategy_id": name, "source": "auto", "protocol": "image_only_boxes_v1"}
                          for name in settings}
        for name, strategy in candidates.items():
            scores[name] = run(task, pilot, strategy, base_config, release, "val",
                               f"C_medsam_{task}_val_{name}_001", resume)
        # Prefer performance on positive images; use all-image Dice for ties.
        def key(name):
            summary = scores[name]
            return tuple(summary[group]["metrics"]["dice"]["patient_macro"] for group in ("gt_positive", "all"))
        winner = max(candidates, key=key)
        chosen = {**candidates[winner], "selection_split_sha256": release["hashes"]["splits.csv"],
                  "selection_rule": "max gt_positive patient-macro Dice; ties by all patient-macro Dice",
                  "validation_pilot": pilot_method,
                  "validation_runs": {name: {"run_id": score["run_id"], "n_images": score["all"]["n_images"],
                                               "dice_gt_positive_and_all": key(name)} for name, score in scores.items()}}
        final = {**read_config(task, base_config), "prompt_strategy": chosen}
        if final_config.exists():
            if json.loads(final_config.read_text(encoding="utf-8")) != json.loads(json.dumps(final)):
                raise FileExistsError(f"Existing frozen prompt strategy differs: {final_config}")
        else:
            write_json(final_config, final)
        print(f"Frozen validation-selected strategy: {winner}", flush=True)
    if stage in ("test", "both"):
        strategy = read_config(task, final_config)["prompt_strategy"]
        if strategy["selection_split_sha256"] != release["hashes"]["splits.csv"]:
            raise ValueError("Prompt strategy was selected on a different data split")
        for selected in strategy["validation_runs"].values():
            check = ROOT / "experiments" / selected["run_id"] / "run_meta.json"
            if not check.is_file():
                check = ROOT / "results/member_c/validation" / selected["run_id"] / "run_meta.json"
            evidence = json.loads(check.read_text(encoding="utf-8"))
            if evidence["status"] != "PASS" or evidence["split"] != "val" or evidence["splits_sha256"] != release["hashes"]["splits.csv"]:
                raise ValueError("Missing complete validation evidence for frozen prompt strategy")
        test_rows = [row for row in rows if row["split"] == "test"]
        run(task, test_rows, strategy, final_config, release, "test", f"C_medsam_{task}_auto_001", resume)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task", choices=TASK_IDS, default="ultrasound")
    cli.add_argument("--stage", choices=("val", "test", "both"), default="both")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    main(args.task, args.stage, args.resume)
