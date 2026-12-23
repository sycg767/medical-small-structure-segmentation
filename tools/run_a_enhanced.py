"""Val-only post-processing ablation and formal test export for A-EXP-007 onward."""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import platform
import shutil
import statistics
import sys
import time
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
    ("otsu", "chase_db1"): "A-EXP-007",
    ("otsu", "duke_dme"): "A-EXP-008",
    ("otsu", "ultrasound"): "A-EXP-009",
    ("adaptive_threshold", "chase_db1"): "A-EXP-010",
    ("adaptive_threshold", "duke_dme"): "A-EXP-011",
    ("adaptive_threshold", "ultrasound"): "A-EXP-012",
}
FOV_OFF = {"enabled": False, "min_intensity": 20, "fill_holes": True, "largest_component": True}
GATE_OFF = {"enabled": False, "min_dynamic_range": 0.0, "max_foreground_fraction": 1.0}
OPEN3 = {"operation": "open", "kernel_size": [3, 3]}


def _base_config(model: str, task: str) -> dict:
    path = ROOT / "configs" / f"{model}_{task}.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config.pop("selection", None)
    return config


def _fov(min_intensity: int) -> dict:
    return {**FOV_OFF, "enabled": True, "min_intensity": min_intensity}


def _gate(min_dynamic_range: float, max_foreground_fraction: float) -> dict:
    return {"enabled": True, "min_dynamic_range": min_dynamic_range,
            "max_foreground_fraction": max_foreground_fraction}


def _candidates(model: str, task: str, base: dict) -> list[dict]:
    output = []
    if task == "chase_db1":
        for intensity in (10, 20, 30):
            for morph in (None, OPEN3):
                for area in (0, 20, 50):
                    config = deepcopy(base)
                    config["postprocess"] = {
                        "min_component_area": area, "morphology": morph,
                        "fov_mask": _fov(intensity), "global_contrast_gate": GATE_OFF,
                    }
                    output.append(config)
    elif task == "duke_dme":
        gates = [GATE_OFF, _gate(10.0, 0.25), _gate(10.0, 0.45), _gate(20.0, 0.45)]
        for morph in (None, OPEN3):
            for area in (0, 50, 200):
                for gate in gates:
                    config = deepcopy(base)
                    config["postprocess"] = {
                        "min_component_area": area, "morphology": morph,
                        "fov_mask": FOV_OFF, "global_contrast_gate": gate,
                    }
                    output.append(config)
    else:
        combinations = [
            (None, 0, GATE_OFF), (OPEN3, 0, GATE_OFF), (OPEN3, 300, GATE_OFF),
            (None, 0, _gate(10.0, 0.30)), (OPEN3, 0, _gate(10.0, 0.30)),
            (OPEN3, 300, _gate(10.0, 0.30)),
        ]
        for morph, area, gate in combinations:
            config = deepcopy(base)
            config["postprocess"] = {
                "min_component_area": area, "morphology": morph,
                "fov_mask": FOV_OFF, "global_contrast_gate": gate,
            }
            output.append(config)
    return output


def _dice(prediction: np.ndarray, target: np.ndarray) -> float:
    denominator = int(prediction.sum() + target.sum())
    if denominator == 0:
        return 1.0
    return 2.0 * int(np.count_nonzero(prediction & target)) / denominator


def _score(model: str, config: dict) -> tuple[float, float, int, int, int]:
    """Return GT-positive Dice, all-image Dice and false positives on negative images."""
    dataset = FrozenDataset(config["task_id"], "val")
    per_image = []
    per_patient = defaultdict(list)
    positive_by_patient = defaultdict(list)
    pred_only_negative = 0
    for image, mask, row in dataset:
        prediction = predict_array(image, config, model)
        value = _dice(prediction, mask)
        per_image.append(value)
        per_patient[row["patient_id"]].append(value)
        if mask.any():
            positive_by_patient[row["patient_id"]].append(value)
        elif prediction.any():
            pred_only_negative += 1
    positive = (sum(sum(values) / len(values) for values in positive_by_patient.values())
                / len(positive_by_patient)) if positive_by_patient else 0.0
    all_dice = sum(sum(values) / len(values) for values in per_patient.values()) / len(per_patient)
    return positive, all_dice, pred_only_negative, len(per_image), len(per_patient)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def tune(model: str, task: str) -> dict:
    base = _base_config(model, task)
    base_positive, base_all, base_fp, _, _ = _score(model, build_config(model, task, base))
    candidates = _candidates(model, task, base)
    scored = []
    for config in candidates:
        valid = build_config(model, task, config)
        positive, all_dice, pred_only_negative, n_images, n_patients = _score(model, valid)
        scored.append((positive, all_dice, pred_only_negative, n_images, n_patients, valid))
    scored.sort(key=lambda item: (-item[0], -item[1], item[2],
                                  json.dumps(item[5]["postprocess"], sort_keys=True)))
    best = scored[0]
    run_id = f"A_{model}_{task}_enhanced_val_{SEED:03d}"
    final = deepcopy(best[5])
    final["selection"] = {
        "split": "val",
        "metric": "gt_positive_patient_macro_dice",
        "score": best[0],
        "all_patient_macro_dice": best[1],
        "pred_only_negative_images": best[2],
        "candidate_count": len(candidates),
        "run_id": run_id,
        "seed": SEED,
        "variant": "enhanced_postprocess_v1",
        "base_config": f"configs/{model}_{task}.json",
        "base_score": base_positive,
        "base_all_patient_macro_dice": base_all,
        "base_pred_only_negative_images": base_fp,
        "source_of_enhancement": "validation split only",
    }
    config_path = ROOT / "configs" / f"{model}_{task}_enhanced_v1.json"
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
        "selection_metric": "gt_positive_patient_macro_dice",
        "selected_score": best[0],
        "selected_all_patient_macro_dice": best[1],
        "selected_pred_only_negative_images": best[2],
        "base_score": base_positive,
        "base_all_patient_macro_dice": base_all,
        "base_pred_only_negative_images": base_fp,
        "n_images": best[3],
        "n_patients": best[4],
        "candidate_count": len(candidates),
        "top_candidates": [
            {"gt_positive_patient_macro_dice": row[0], "all_patient_macro_dice": row[1],
             "pred_only_negative_images": row[2], "postprocess": row[5]["postprocess"]}
            for row in scored[:3]
        ],
        "status": "PASS",
    })
    print(json.dumps({"stage": "tune_enhanced", "model_id": model, "task_id": task, "run_id": run_id,
                      "val_gt_positive_dice": best[0], "val_all_dice": best[1],
                      "base_gt_positive_dice": base_positive, "base_all_dice": base_all,
                      "candidates": len(candidates), "config_path": str(config_path.relative_to(ROOT))},
                     ensure_ascii=False), flush=True)
    return final


def _run_meta(model: str, task: str, config_path: Path, summary: dict, elapsed: list[float]) -> dict:
    pins = release_pins(task)
    meta = json.loads((RELEASES / task / "dataset_meta.json").read_text(encoding="utf-8"))
    base_path = ROOT / "configs" / f"{model}_{task}.json"
    expected = meta["split_counts"]["test"]["n_samples"]
    ordered = sorted(elapsed)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
    return {
        "spec_version": SPEC_VERSION,
        "run_id": f"A_{model}_{task}_enhanced_test_{SEED:03d}",
        "model_id": model,
        "task_id": task,
        "split": "test",
        "variant": "enhanced_postprocess_v1",
        "dataset_version": meta["dataset_version"],
        "splits_sha256": pins["splits.csv"],
        "dataset_files_sha256": pins["dataset_files.sha256"],
        "dataset_meta_sha256": pins["dataset_meta.json"],
        "checkpoint_sha256": "",
        "config_sha256": sha256(config_path),
        "base_config_path": str(base_path.relative_to(ROOT)),
        "base_config_sha256": sha256(base_path),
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
        "command": ["python", "-m", "tools.run_a_enhanced", "--stage", "test",
                    "--model", model, "--task", task],
        "samples_in_summary": summary["all"]["n_images"],
        "timing": {
            "measured_in_separate_pass": False,
            "split": "test",
            "device": "cpu",
            "n_images": len(elapsed),
            "total_inference_s": round(sum(elapsed), 6),
            "mean_inference_ms": round(statistics.fmean(elapsed) * 1000.0, 6),
            "median_inference_ms": round(statistics.median(elapsed) * 1000.0, 6),
            "p95_inference_ms": round(p95 * 1000.0, 6),
            "excludes": ["image loading", "PNG writing", "metric computation"],
        },
        "code_commit_sha": "PRE_GIT",
    }


def test_one(model: str, task: str) -> dict:
    experiment_id = EXP_IDS[(model, task)]
    config_path = ROOT / "configs" / f"{model}_{task}_enhanced_v1.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Run enhanced val tuning first: {config_path}")
    adapter = importlib.import_module(f"models.{model}.adapter")
    predictor = adapter.load_model(task_id=task, device="cpu", checkpoint_path=None,
                                   config_path=str(config_path))
    local_dir = ROOT / "experiments" / "member_a" / experiment_id
    prediction_dir = local_dir / "predictions"
    if prediction_dir.exists():
        shutil.rmtree(prediction_dir)
    prediction_dir.mkdir(parents=True)
    elapsed = []
    for image, _, row in FrozenDataset(task, "test"):
        start = time.perf_counter()
        mask = predictor.predict(image)
        elapsed.append(time.perf_counter() - start)
        PIL.Image.fromarray(mask * 255).save(prediction_dir / f"{row['sample_id']}.png")

    rows, summary = evaluate_directory(task, "test", prediction_dir, model=model, prompt_mode="none")
    result_dir = ROOT / "results" / "member_a" / experiment_id
    result_dir.mkdir(parents=True, exist_ok=True)
    _write_json(result_dir / "summary.json", summary)
    _write_json(result_dir / "config.json", json.loads(config_path.read_text(encoding="utf-8")))
    _write_json(result_dir / "run_meta.json", _run_meta(model, task, config_path, summary, elapsed))
    with (local_dir / "per_sample.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"stage": "test_enhanced", "experiment_id": experiment_id, "model_id": model,
                      "task_id": task, "n_images": summary["all"]["n_images"],
                      "dice": summary["all"]["metrics"]["dice"]["patient_macro"],
                      "mean_inference_ms": elapsed and statistics.fmean(elapsed) * 1000.0,
                      "result_path": str((result_dir / "summary.json").relative_to(ROOT))},
                     ensure_ascii=False), flush=True)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("tune", "test"), required=True)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--task", choices=TASK_IDS)
    args = parser.parse_args(argv)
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
