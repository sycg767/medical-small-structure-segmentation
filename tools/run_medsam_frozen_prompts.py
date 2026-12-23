"""Freeze validation-selected MedSAM prompts and evaluate held-out test images."""

import argparse
import csv
import json
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from statistics import mean

import numpy as np
import torch
from PIL import Image

from models.medsam.adapter import load_model, read_config
from models.medsam.learned_prompts import INPUT_SHAPE, BoxLocalizer, input_pixels, propose
from scripts.evaluate import evaluate_directory
from scripts.summarize_results import FIELDS, REGISTER
from shared.contracts import SPEC_VERSION, Prompt
from shared.dataset import dataset_path, read_manifest, release_pins, sha256
from shared.paths import ROOT, data_root, task_root, weight_path
from tools.calibrate_medsam_heat_gate import heat_score
from tools.run_medsam_ultrasound import examples, write_json

EXPERIMENTS = {"duke_dme": ("C-EXP-010", "C-EXP-002"), "ultrasound": ("C-EXP-011", "C-EXP-003")}
DEVICE = "cuda:0"
SOURCE_FILES = (
    "tools/run_medsam_frozen_prompts.py",
    "tools/calibrate_medsam_heat_gate.py",
    "models/medsam/learned_prompts.py",
    "models/medsam/adapter.py",
    "shared/dataset.py",
    "shared/metrics.py",
    "shared/aggregate.py",
    "scripts/evaluate.py",
)


def _paths(task):
    experiment, baseline = EXPERIMENTS[task]
    return (ROOT / "results/member_c" / experiment, ROOT / "results/member_c" / baseline,
            ROOT / "experiments" / f"C_medsam_{task}_test_learned_prompts_001")


def register(cfg, status):
    path, _, _ = _paths(cfg["task_id"])
    result_path = path / "summary.json"
    with REGISTER.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames) != FIELDS:
            raise ValueError("Invalid experiment registry header")
        rows = list(reader)
    new = dict(
        experiment_id=path.name, kind="extension", owner="C", model_id="medsam", task_id=cfg["task_id"],
        code_commit_sha=cfg["code_commit_sha"], dataset_version=cfg["dataset_version"],
        splits_sha256=cfg["splits_sha256"], config_path=(path / "config.json").relative_to(ROOT).as_posix(),
        weight_source=cfg["source"], checkpoint_sha256=cfg["checkpoint_sha256"], seed=str(cfg["seed"]),
        evaluation_version=SPEC_VERSION, prompt_protocol="auto", status=status,
        result_path=result_path.relative_to(ROOT).as_posix() if status == "PASS" else "",
    )
    for index, row in enumerate(rows):
        if row["experiment_id"] == path.name:
            if any(row[key] != new[key] for key in FIELDS if key not in {"status", "result_path"}):
                raise ValueError(f"Existing experiment ID has different provenance: {path.name}")
            if row["status"] == "PASS" and status != "PASS":
                return
            rows[index] = new
            break
    else:
        rows.append(new)
    temporary = REGISTER.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(REGISTER)
    subprocess.run([sys.executable, "scripts/summarize_results.py"], cwd=ROOT, check=True)


def prepare_freeze(task):
    path, baseline, _ = _paths(task)
    run_id = f"C_medsam_{task}_val_learned_prompts_001"
    val = ROOT / "results/member_c/validation" / run_id
    selection_path = val / "heat_gate/config.json"
    calibration_path = val / "heat_gate/summary.json"
    selected = json.loads(selection_path.read_bytes())
    calibration = json.loads(calibration_path.read_bytes())
    training = json.loads((val / "config.json").read_bytes())
    localizer = ROOT / "experiments" / run_id / "localizer.pth"
    base_cfg = read_config(task, baseline / "config.json")
    pins = release_pins(task)
    if (calibration["split"] != "val" or calibration["splits_sha256"] != pins["splits.csv"]
            or training["release_hashes"] != pins or selected["task_id"] != task
            or selected["score"] != "heat_top_1_over_256" or selected["input_shape"] != list(INPUT_SHAPE)
            or calibration["selected"]["score"] != selected["score"]
            or calibration["selected"]["gate"] != selected["score_threshold"]
            or calibration["parent_config_sha256"] != sha256(val / "config.json")
            or calibration["parent_summary_sha256"] != sha256(val / "summary.json")
            or training["source_sha256"]["models/medsam/learned_prompts.py"] != sha256(ROOT / SOURCE_FILES[2])
            or training["source_sha256"]["models/medsam/adapter.py"] != sha256(ROOT / SOURCE_FILES[3])
            or calibration["calibrator_sha256"] != sha256(ROOT / SOURCE_FILES[1])
            or selected["localizer_sha256"] != calibration["localizer_sha256"]
            or selected["localizer_sha256"] != sha256(localizer)
            or selected["baseline_checkpoint_sha256"] != base_cfg["checkpoint_sha256"]
            or sha256(weight_path(base_cfg["checkpoint_path"])) != base_cfg["checkpoint_sha256"]):
        raise ValueError(f"Validation provenance check failed for {task}")
    return path, {
        **base_cfg, "experiment_id": path.name, "split": "test", "prompt_mode": "auto",
        "prompt_strategy": {**selected, "localizer_path": localizer.relative_to(ROOT).as_posix(),
                            "box_device": DEVICE, "score_device": "cpu", "score_batch_size": 24},
        "seed": training["seed"], "dataset_version": calibration["dataset_version"],
        "splits_sha256": pins["splits.csv"], "release_hashes": pins,
        "validation_selection": {"path": selection_path.relative_to(ROOT).as_posix(),
                                 "sha256": sha256(selection_path), "summary_sha256": sha256(calibration_path)},
        "baseline_config_sha256": sha256(baseline / "config.json"),
        "baseline_summary_sha256": sha256(baseline / "summary.json"),
        "baseline_experiment_id": baseline.name,
        "code_commit_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {name: sha256(ROOT / name) for name in SOURCE_FILES},
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def infer_test(cfg, path, output, dataset, rows, hashes):
    strategy = cfg["prompt_strategy"]
    weights = ROOT / strategy["localizer_path"]
    if sha256(weights) != strategy["localizer_sha256"]:
        raise ValueError("Localizer checkpoint SHA mismatch")
    state = torch.load(weights, map_location="cpu", weights_only=True)["state_dict"]
    scorer = BoxLocalizer().eval()
    scorer.load_state_dict(state)
    locator = BoxLocalizer().to(DEVICE).eval()
    locator.load_state_dict(state)
    predictor = load_model(task_id=cfg["task_id"], device=DEVICE, config_path=path / "config.json")
    records = output / "records"
    predictions = output / "predictions"
    records.mkdir(exist_ok=True)
    predictions.mkdir(exist_ok=True)
    batch_size = strategy["score_batch_size"]
    accepted = 0
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            images = []
            for row in batch:
                relative = row["image_path"]
                image_path = dataset_path(dataset, relative, "images")
                if sha256(image_path) != hashes[relative]:
                    raise ValueError("Test input SHA mismatch")
                with Image.open(image_path) as image:
                    images.append(np.asarray(image.convert("RGB")))
            inputs = torch.from_numpy(np.stack([input_pixels(image) for image in images]))[:, None].float() / 255
            scores = heat_score(scorer(inputs)[0]).tolist()
            for sample, image, pixels, score in zip(batch, images, inputs, scores):
                sample_id = sample["sample_id"]
                trace_path = records / f"{sample_id}.json"
                prediction_path = predictions / f"{sample_id}.png"
                if trace_path.is_file():
                    trace = json.loads(trace_path.read_bytes())
                    if trace["prediction_sha256"] != sha256(prediction_path) or trace["score"] != score:
                        raise ValueError("Saved inference differs from the frozen run")
                    accepted += bool(trace["boxes"])
                    continue
                started = time.perf_counter()
                prompt = Prompt((), "auto")
                if score >= strategy["score_threshold"]:
                    logits, _ = locator(pixels[None].to(DEVICE))
                    prompt = propose(logits[0, 0].sigmoid().cpu().numpy(), image.shape[:2], padding=strategy["padding"],
                                     max_boxes=strategy["max_boxes"], fallback_size=strategy["fallback_size"])
                mask = predictor.predict(image, prompt=prompt)
                accepted += bool(prompt.boxes)
                temporary = prediction_path.with_suffix(".tmp")
                Image.fromarray(mask * 255).save(temporary, format="PNG")
                temporary.replace(prediction_path)
                write_json(trace_path, dict(sample_id=sample_id, score=score, boxes=prompt.boxes,
                                            inference_and_io_ms=(time.perf_counter() - started) * 1000,
                                            prediction_sha256=sha256(prediction_path)))
            print(f"[{cfg['task_id']}] {min(start + len(batch), len(rows))}/{len(rows)} "
                  f"predictions saved ({accepted} prompted)", flush=True)
    return accepted


def _write_metrics(output, rows, name):
    path = output / f"{name}.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_pair(cfg, baseline, output, rows):
    task = cfg["task_id"]
    archive = ROOT / "experiments" / f"C_medsam_{task}_auto_001"
    if (sha256(baseline / "config.json") != cfg["baseline_config_sha256"]
            or sha256(baseline / "summary.json") != cfg["baseline_summary_sha256"]):
        raise ValueError("Baseline evidence changed after freeze")
    for row in rows:
        sample_id = row["sample_id"]
        trace = json.loads((archive / "records" / f"{sample_id}.json").read_bytes())
        if trace["prediction_sha256"] != sha256(archive / "predictions" / f"{sample_id}.png"):
            raise ValueError("Archived baseline prediction SHA mismatch")
    old_rows, old = evaluate_directory(task, "test", archive / "predictions", model="medsam", prompt_mode="auto")
    expected = json.loads((baseline / "summary.json").read_bytes())
    if any(old[group] != expected[group] for group in ("all", "gt_positive")):
        raise ValueError("Replayed baseline differs from registered results")
    new_rows, new = evaluate_directory(task, "test", output / "predictions", model="medsam", prompt_mode="auto")
    _write_metrics(output, old_rows, "baseline_per_sample")
    _write_metrics(output, new_rows, "per_sample")
    patients = defaultdict(list)
    for row in new_rows:
        patients[row["patient_id"]].append(row)
    per_patient = []
    for patient, group in patients.items():
        positive = [row["dice"] for row in group if row["gt_positive"]]
        per_patient.append(dict(patient_id=patient, n_images=len(group), n_positive=len(positive),
                                all_dice=mean(row["dice"] for row in group),
                                positive_dice=mean(positive) if positive else None,
                                false_positives=sum(row["empty_case"] == "pred_only" for row in group),
                                complete_misses=sum(row["empty_case"] == "gt_only" for row in group)))
    _write_metrics(output, per_patient, "per_patient")
    return new_rows, old, new


def run(task):
    path, baseline, output = _paths(task)
    config_path = path / "config.json"
    cfg = json.loads(config_path.read_bytes())
    pins = release_pins(task)
    if (cfg["task_id"] != task or cfg["split"] != "test" or cfg["release_hashes"] != pins
            or any(sha256(ROOT / file) != digest for file, digest in cfg["source_sha256"].items())
            or sha256(ROOT / cfg["validation_selection"]["path"]) != cfg["validation_selection"]["sha256"]):
        raise ValueError("Frozen test commitment no longer matches its sources")
    dataset = task_root(data_root(), task)
    samples, hashes, release = read_manifest(dataset, task, pins=pins)
    rows = [row for row in samples if row["split"] == "test"]
    if release["dataset_version"] != cfg["dataset_version"]:
        raise ValueError("Test release differs from the frozen commitment")
    torch.set_num_threads(4)
    torch.manual_seed(cfg["seed"])
    output.mkdir(exist_ok=True)
    runtime = dict(config_sha256=sha256(config_path), torch_version=str(torch.__version__),
                   python_version=sys.version.split()[0],
                   package_versions={name: version(name) for name in ("numpy", "scipy", "Pillow", "scikit-image")},
                   gpu=torch.cuda.get_device_name(DEVICE), device=DEVICE)
    runtime_path = output / "runtime.json"
    if runtime_path.is_file() and json.loads(runtime_path.read_bytes()) != runtime:
        raise ValueError("Resume requires the original frozen configuration and runtime")
    write_json(runtime_path, runtime)
    started = time.perf_counter()
    try:
        accepted = infer_test(cfg, path, output, dataset, rows, hashes)
        print(f"[{task}] replaying original masks and evaluating both arms", flush=True)
        evaluated, old, new = evaluate_pair(cfg, baseline, output, rows)
        examples(evaluated, {row["sample_id"]: row for row in rows}, output, dataset)
        new.update(prompt_strategy_id="learned_tight_box_heat_gate_v1", baseline_experiment_id=baseline.name)
        write_json(output / "comparison.json", {"baseline": old, "optimized": new})
    except Exception:
        register(cfg, "FAILED")
        raise
    meta = {**runtime, **{key: cfg[key] for key in ("task_id", "model_id", "split", "prompt_mode", "dataset_version",
                                                   "splits_sha256", "checkpoint_sha256", "seed", "code_commit_sha",
                                                   "source_sha256")},
            "status": "PASS", "expected_samples": len(rows), "completed_samples": len(evaluated), "failed_samples": 0,
            "localizer_sha256": cfg["prompt_strategy"]["localizer_sha256"], "prompted_samples": accepted,
            "baseline_source": "archived_original_auto_predictions_verified_and_recomputed",
            "command": ["python", "-m", "tools.run_medsam_frozen_prompts", "run", "--task", task],
            "last_session_elapsed_s": round(time.perf_counter() - started, 2)}
    write_json(path / "summary.json", new)
    write_json(path / "run_meta.json", meta)
    register(cfg, "PASS")
    for name, summary in (("baseline", old), ("optimized", new)):
        all_rows, positive = summary["all"], summary["gt_positive"]
        print(f"[{task}] {name} all={all_rows['metrics']['dice']['patient_macro']:.6f} "
              f"positive={positive['metrics']['dice']['patient_macro']:.6f} "
              f"false_positives={all_rows['n_negative_false_positives']} "
              f"complete_misses={all_rows['n_complete_misses']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    parser.add_argument("--task", choices=("both", *EXPERIMENTS), default="both")
    args = parser.parse_args()
    tasks = tuple(EXPERIMENTS) if args.task == "both" else (args.task,)
    if args.stage == "freeze":
        configs = [prepare_freeze(task) for task in tasks]
        if any(path.exists() for path, _ in configs):
            raise FileExistsError("An experiment directory already exists")
        for path, cfg in configs:
            path.mkdir()
            write_json(path / "config.json", cfg)
            register(cfg, "RUNNING")
            print(f"Frozen {cfg['task_id']}: {sha256(path / 'config.json')}", flush=True)
    else:
        if not all((_paths(task)[0] / "config.json").is_file() for task in tasks):
            raise FileNotFoundError("Freeze all requested tasks before testing")
        for task in tasks:
            run(task)


if __name__ == "__main__":
    main()
