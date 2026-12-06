"""Validate the experiment register and regenerate its benchmark CSV."""

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path, PurePosixPath

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.contracts import MODEL_IDS, SPEC_VERSION, TASK_IDS
from shared.dataset import DIGEST, RELEASES, release_pins
from shared.paths import ROOT

REGISTER = ROOT / "results/experiment_registry.csv"
SUMMARY = ROOT / "results/benchmark_summary.csv"
FIELDS = ("experiment_id", "kind", "owner", "model_id", "task_id", "code_commit_sha", "dataset_version",
          "splits_sha256", "config_path", "weight_source", "checkpoint_sha256", "seed", "evaluation_version",
          "prompt_protocol", "status", "result_path")
OWNERS = {"otsu": "A", "adaptive_threshold": "A", "unet": "B", "swin_unet": "B", "medsam": "C"}
METRICS = ("dice", "iou", "precision", "recall", "hd95")
SUBSETS = ("all", "gt_positive")


def _local_file(relative, prefix):
    path = PurePosixPath(relative)
    if (relative != path.as_posix() or path.is_absolute() or ".." in path.parts or not path.is_relative_to(prefix)):
        raise ValueError(f"Invalid {prefix} evidence path: {relative!r}")
    file = (ROOT / path).resolve(strict=True)
    if not file.is_relative_to((ROOT / prefix).resolve()) or not file.is_file():
        raise ValueError(f"Evidence is outside the project: {relative}")
    return file


def _evidence(row, test):
    summary_path = _local_file(row["result_path"], f'results/member_{row["owner"].lower()}')
    config_path = _local_file(row["config_path"], ".")
    summary = json.loads(summary_path.read_bytes())
    run = json.loads((summary_path.parent / "run_meta.json").read_bytes())
    expected = {key: row[key] for key in ("task_id", "model_id", "dataset_version", "splits_sha256")}
    expected.update(split="test", prompt_mode=row["prompt_protocol"])
    if any(run.get(key) != value for key, value in expected.items()) or run.get("status") != "PASS":
        raise ValueError(f"Run metadata disagrees with {row['experiment_id']}")
    if row["code_commit_sha"] == "PRE_GIT":
        if not DIGEST.fullmatch(run.get("runner_source_sha256", "")) or run.get("code_commit_sha") != "PRE_GIT":
            raise ValueError("Missing pre-Git source evidence")
    elif not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", row["code_commit_sha"]) or run.get("code_commit_sha") != row["code_commit_sha"]:
        raise ValueError("Missing or mismatched code commit SHA")
    from shared.dataset import sha256
    if run.get("config_sha256") != sha256(config_path) or str(run.get("seed")) != row["seed"]:
        raise ValueError(f"Run config or seed disagrees with {row['experiment_id']}")
    if (run.get("checkpoint_sha256") or "") != row["checkpoint_sha256"]:
        raise ValueError(f"Wrong checkpoint SHA: {row['experiment_id']}")
    if row["model_id"] in {"medsam", "unet", "swin_unet"} and (not row["weight_source"] or not DIGEST.fullmatch(row["checkpoint_sha256"])):
        raise ValueError(f"Missing checkpoint provenance: {row['experiment_id']}")
    if run.get("failed_samples") != 0:
        raise ValueError(f"Failed samples in completed run: {row['experiment_id']}")
    restricted = row["prompt_protocol"] == "oracle"
    expected_samples = test["n_positive_samples"] if restricted else test["n_samples"]
    expected_patients = test["n_positive_patients"] if restricted else test["n_patients"]
    if run.get("completed_samples") != expected_samples or run.get("expected_samples") != expected_samples:
        raise ValueError(f"Incomplete test run: {row['experiment_id']}")
    if summary["all"]["n_images"] != expected_samples or summary["all"]["n_patients"] != expected_patients:
        raise ValueError(f"Test scope differs from the freeze: {row['experiment_id']}")
    if summary["gt_positive"]["n_images"] != test["n_positive_samples"]:
        raise ValueError(f"Positive subset coverage differs: {row['experiment_id']}")
    return summary


def render_benchmark():
    stream = io.StringIO(newline="")
    columns = ["experiment_id", "kind", "owner", "model_id", "task_id", "prompt_protocol", "status", "result_path"]
    for subset in SUBSETS:
        columns.extend(f"{subset}_{field}" for field in ("n_images", "n_patients", *METRICS, "hd95_n_valid", "hd95_coverage"))
    writer = csv.DictWriter(stream, columns, lineterminator="\n")
    writer.writeheader()
    seen, baseline = set(), set()
    with REGISTER.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Unexpected experiment registry columns")
        for row in reader:
            eid, task, model = row["experiment_id"], row["task_id"], row["model_id"]
            kind, owner, prompt = row["kind"], row["owner"], row["prompt_protocol"]
            if (None in row or any(value is None for value in row.values()) or eid in seen
                    or not re.fullmatch(r"[ABC]-EXP-\d{3,}", eid) or eid[0] != owner
                    or task not in TASK_IDS or OWNERS.get(model) != owner or kind not in ("baseline", "extension")
                    or row["evaluation_version"] != SPEC_VERSION or row["status"] not in ("PENDING", "RUNNING", "PASS", "FAILED", "BLOCKED")
                    or (model == "medsam" and prompt not in ("auto", "manual", "oracle"))
                    or (model != "medsam" and prompt != "none")):
                raise ValueError(f"Invalid experiment registration: {eid}")
            seen.add(eid)
            if kind == "baseline":
                if (model, task) in baseline or prompt not in ("auto", "none"):
                    raise ValueError(f"Duplicate or incomparable baseline: {eid}")
                baseline.add((model, task))
            elif owner == "C" and int(eid.split("-")[-1]) < 4:
                raise ValueError(f"C extension collides with baseline IDs: {eid}")
            release = json.loads((RELEASES / task / "dataset_meta.json").read_bytes())
            if row["dataset_version"] != release["dataset_version"] or row["splits_sha256"] != release_pins(task)["splits.csv"]:
                raise ValueError(f"Unknown frozen release: {eid}")
            output = {key: row[key] for key in columns[:8]}
            if row["status"] == "PASS":
                summary = _evidence(row, release["split_counts"]["test"])
                for subset in SUBSETS:
                    group = summary[subset]
                    for key in ("n_images", "n_patients"):
                        output[f"{subset}_{key}"] = group[key]
                    for metric in METRICS:
                        output[f"{subset}_{metric}"] = group["metrics"][metric]["patient_macro"]
                    hd95 = group["metrics"]["hd95"]
                    output[f"{subset}_hd95_n_valid"] = hd95["n_valid_images"]
                    output[f"{subset}_hd95_coverage"] = hd95["valid_image_fraction"]
            writer.writerow(output)
    if baseline != {(model, task) for model in MODEL_IDS for task in TASK_IDS}:
        raise ValueError("Registry must cover every baseline model and task")
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = render_benchmark()
    if args.check:
        if SUMMARY.read_text(encoding="utf-8") != content:
            raise SystemExit("Benchmark is stale. Run scripts/summarize_results.py")
    else:
        temporary = SUMMARY.with_suffix(".csv.tmp")
        temporary.write_text(content, encoding="utf-8", newline="\n")
        temporary.replace(SUMMARY)
    print("Experiment register and benchmark verified")


if __name__ == "__main__":
    main()
