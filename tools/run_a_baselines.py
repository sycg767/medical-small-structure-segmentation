"""Reproducible val-only tuning and formal test export for member A baselines."""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import platform
import shutil
import sys
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import PIL
import scipy

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from models.traditional import build_config, predict_array
from scripts.evaluate import evaluate_directory
from shared.contracts import SPEC_VERSION, TASK_IDS
from shared.dataset import RELEASES, FrozenDataset, release_pins, sha256

MODELS = ("otsu", "adaptive_threshold")
SEED = 0
EXP_IDS = {
    ("otsu", "chase_db1"): "A-EXP-001",
    ("otsu", "duke_dme"): "A-EXP-002",
    ("otsu", "ultrasound"): "A-EXP-003",
    ("adaptive_threshold", "chase_db1"): "A-EXP-004",
    ("adaptive_threshold", "duke_dme"): "A-EXP-005",
    ("adaptive_threshold", "ultrasound"): "A-EXP-006",
}


def _base_config(model: str, task: str) -> dict:
    if task == "chase_db1":
        preprocess = {
            "channel": "green",
            "clahe": {"enabled": True, "clip_limit": 2.0, "tile_grid_size": [8, 8]},
            "denoise": {"median_kernel": 3},
            "invert": True,
            "gaussian_sigma": 0.0,
        }
    elif task == "duke_dme":
        preprocess = {
            "channel": "gray",
            "clahe": {"enabled": False, "clip_limit": 2.0, "tile_grid_size": [8, 8]},
            "denoise": {"median_kernel": 0},
            "invert": True,
            "gaussian_sigma": 0.0,
        }
    else:
        preprocess = {
            "channel": "gray",
            "clahe": {"enabled": False, "clip_limit": 2.0, "tile_grid_size": [8, 8]},
            "denoise": {"median_kernel": 5},
            "invert": False,
            "gaussian_sigma": 0.0,
        }
    threshold = ({"method": "otsu"} if model == "otsu"
                 else {"method": "adaptive_gaussian", "block_size": 31, "c": 3.0})
    return {
        "spec_version": SPEC_VERSION,
        "model_id": model,
        "task_id": task,
        "checkpoint_path": None,
        "checkpoint_sha256": None,
        "preprocess": preprocess,
        "threshold": threshold,
        "postprocess": {"min_component_area": 0, "morphology": None},
    }


def _candidates(model: str, task: str) -> list[dict]:
    output = []
    if task == "chase_db1":
        clips = [1.0, 2.0, 3.0] if model == "otsu" else [1.0, 2.0]
        medians = [0, 3]
        morphologies = ([None, {"operation": "close", "kernel_size": [3, 3]}]
                        if model == "otsu" else [None])
        blocks = [15, 31, 61] if model != "otsu" else [None]
        offsets = [2.0, 5.0, 8.0] if model != "otsu" else [None]
        for clip in clips:
            for median in medians:
                for morph in morphologies:
                    for block in blocks:
                        for offset in offsets:
                            config = _base_config(model, task)
                            config["preprocess"]["clahe"]["clip_limit"] = clip
                            config["preprocess"]["denoise"]["median_kernel"] = median
                            config["postprocess"]["morphology"] = morph
                            if model != "otsu":
                                config["threshold"]["block_size"] = block
                                config["threshold"]["c"] = offset
                            output.append(config)
    elif task == "duke_dme":
        if model == "otsu":
            for invert in (True, False):
                for clahe in (False, True):
                    for median in (0, 3):
                        for morph in (None, {"operation": "close", "kernel_size": [3, 3]}):
                            config = _base_config(model, task)
                            config["preprocess"]["invert"] = invert
                            config["preprocess"]["clahe"]["enabled"] = clahe
                            config["preprocess"]["denoise"]["median_kernel"] = median
                            config["postprocess"]["morphology"] = morph
                            output.append(config)
        else:
            for invert in (True, False):
                for block in (15, 31, 61):
                    for offset in (1.0, 3.0, 5.0):
                        for median in (0, 3):
                            config = _base_config(model, task)
                            config["preprocess"]["invert"] = invert
                            config["preprocess"]["denoise"]["median_kernel"] = median
                            config["threshold"]["block_size"] = block
                            config["threshold"]["c"] = offset
                            output.append(config)
    else:
        if model == "otsu":
            for invert in (False, True):
                for median in (3, 5, 7):
                    config = _base_config(model, task)
                    config["preprocess"]["invert"] = invert
                    config["preprocess"]["denoise"]["median_kernel"] = median
                    output.append(config)
        else:
            for invert in (False, True):
                for block in (31, 61):
                    for offset in (1.0, 3.0):
                        config = _base_config(model, task)
                        config["preprocess"]["invert"] = invert
                        config["preprocess"]["denoise"]["median_kernel"] = 5
                        config["threshold"]["block_size"] = block
                        config["threshold"]["c"] = offset
                        output.append(config)
    return output


def _dice(prediction: np.ndarray, target: np.ndarray) -> float:
    denominator = int(prediction.sum() + target.sum())
    if denominator == 0:
        return 1.0
    return 2.0 * int(np.count_nonzero(prediction & target)) / denominator


def _score(model: str, config: dict) -> tuple[float, float, int, int]:
    dataset = FrozenDataset(config["task_id"], "val")
    per_image = []
    per_patient = defaultdict(list)
    for image, mask, row in dataset:
        value = _dice(predict_array(image, config, model), mask)
        per_image.append(value)
        per_patient[row["patient_id"]].append(value)
    patient_macro = sum(sum(values) / len(values) for values in per_patient.values()) / len(per_patient)
    image_macro = sum(per_image) / len(per_image)
    return patient_macro, image_macro, len(per_image), len(per_patient)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def tune(model: str, task: str) -> dict:
    candidates = _candidates(model, task)
    scored = []
    for config in candidates:
        valid = build_config(model, task, config)
        patient_macro, image_macro, n_images, n_patients = _score(model, valid)
        scored.append((patient_macro, image_macro, n_images, n_patients, valid))
    scored.sort(key=lambda item: (-item[0], -item[1], json.dumps(item[4], sort_keys=True)))
    best = scored[0]
    run_id = f"A_{model}_{task}_val_{SEED:03d}"
    final = deepcopy(best[4])
    final["selection"] = {
        "split": "val",
        "metric": "patient_macro_dice",
        "score": best[0],
        "image_macro_dice": best[1],
        "candidate_count": len(candidates),
        "run_id": run_id,
        "seed": SEED,
    }
    config_path = ROOT / "configs" / f"{model}_{task}.json"
    _write_json(config_path, final)
    validation_dir = ROOT / "results" / "member_a" / "validation" / run_id
    _write_json(validation_dir / "config.json", final)
    _write_json(validation_dir / "summary.json", {
        "spec_version": SPEC_VERSION,
        "run_id": run_id,
        "model_id": model,
        "task_id": task,
        "split": "val",
        "dataset_version": json.loads((RELEASES / task / "dataset_meta.json").read_text(encoding="utf-8"))["dataset_version"],
        "splits_sha256": release_pins(task)["splits.csv"],
        "selection_metric": "patient_macro_dice",
        "selected_score": best[0],
        "selected_image_macro_dice": best[1],
        "n_images": best[2],
        "n_patients": best[3],
        "candidate_count": len(candidates),
        "top_candidates": [
            {"patient_macro_dice": row[0], "image_macro_dice": row[1], "config": row[4]}
            for row in scored[:3]
        ],
        "status": "PASS",
    })
    print(json.dumps({"stage": "tune", "model_id": model, "task_id": task, "run_id": run_id,
                      "val_patient_macro_dice": best[0], "candidates": len(candidates),
                      "config_path": str(config_path.relative_to(ROOT))}, ensure_ascii=False), flush=True)
    return final


def _run_meta(model: str, task: str, config_path: Path, summary: dict) -> dict:
    pins = release_pins(task)
    meta = json.loads((RELEASES / task / "dataset_meta.json").read_text(encoding="utf-8"))
    expected = meta["split_counts"]["test"]["n_samples"]
    return {
        "spec_version": SPEC_VERSION,
        "run_id": f"A_{model}_{task}_test_{SEED:03d}",
        "model_id": model,
        "task_id": task,
        "split": "test",
        "dataset_version": meta["dataset_version"],
        "splits_sha256": pins["splits.csv"],
        "dataset_files_sha256": pins["dataset_files.sha256"],
        "dataset_meta_sha256": pins["dataset_meta.json"],
        "checkpoint_sha256": "",
        "config_sha256": sha256(config_path),
        "predictor_source_sha256": sha256(ROOT / "models" / model / "adapter.py"),
        "runner_source_sha256": sha256(Path(__file__)),
        "shared_metrics_sha256": sha256(ROOT / "shared" / "metrics.py"),
        "device": "cpu",
        "seed": SEED,
        "prompt_mode": "none",
        "environment_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "Pillow": PIL.__version__,
            "opencv": None,
        },
        "expected_samples": expected,
        "completed_samples": expected,
        "failed_samples": 0,
        "status": "PASS",
        "command": ["python", "-m", "tools.run_a_baselines", "--stage", "test",
                    "--model", model, "--task", task],
        "samples_in_summary": summary["all"]["n_images"],
        "code_commit_sha": "PRE_GIT",
    }


def test_one(model: str, task: str) -> dict:
    experiment_id = EXP_IDS[(model, task)]
    config_path = ROOT / "configs" / f"{model}_{task}.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Run val tuning first: {config_path}")
    adapter = importlib.import_module(f"models.{model}.adapter")
    predictor = adapter.load_model(task_id=task, device="cpu", checkpoint_path=None,
                                   config_path=str(config_path))
    local_dir = ROOT / "experiments" / "member_a" / experiment_id
    prediction_dir = local_dir / "predictions"
    if prediction_dir.exists():
        shutil.rmtree(prediction_dir)
    prediction_dir.mkdir(parents=True)
    dataset = FrozenDataset(task, "test")
    for image, _, row in dataset:
        mask = predictor.predict(image)
        PIL.Image.fromarray(mask * 255).save(prediction_dir / f"{row['sample_id']}.png")

    rows, summary = evaluate_directory(task, "test", prediction_dir, model=model, prompt_mode="none")
    result_dir = ROOT / "results" / "member_a" / experiment_id
    result_dir.mkdir(parents=True, exist_ok=True)
    _write_json(result_dir / "summary.json", summary)
    _write_json(result_dir / "config.json", json.loads(config_path.read_text(encoding="utf-8")))
    _write_json(result_dir / "run_meta.json", _run_meta(model, task, config_path, summary))
    with (local_dir / "per_sample.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"stage": "test", "experiment_id": experiment_id, "model_id": model,
                      "task_id": task, "n_images": summary["all"]["n_images"],
                      "dice": summary["all"]["metrics"]["dice"]["patient_macro"],
                      "result_path": str((result_dir / "summary.json").relative_to(ROOT))},
                     ensure_ascii=False), flush=True)
    return summary


def _selection(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("tune", "test"), required=True)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--task", choices=TASK_IDS)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _selection(argv)
    models = [args.model] if args.model else list(MODELS)
    tasks = [args.task] if args.task else list(TASK_IDS)
    for model in models:
        for task in tasks:
            if args.stage == "tune":
                tune(model, task)
            else:
                test_one(model, task)
    return 0


if __name__ == "__main__":
    sys.exit(main())
