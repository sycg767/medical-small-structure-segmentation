"""Publish verified local FAZ outputs as lightweight Web evidence (no images)."""

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from models.member_a_faz import METHODS, validate_config
from shared.metrics import METRICS
from scripts.summarize_results import FIELDS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def publication(source):
    root_meta = json.loads((source / "run_meta.json").read_bytes())
    proof = json.loads((source / "data_verification.json").read_bytes())
    if (root_meta.get("status") != "PASS" or root_meta.get("test_predictions") != 250
            or proof.get("status") != "PASS" or proof.get("verified_files") != 800
            or proof.get("split_counts") != {"train": 140, "val": 10, "test": 50}
            or proof.get("cross_split_duplicates") != 0):
        raise ValueError("FAZ run has not passed the official full-test gates")
    expected = set(map(str, range(10451, 10501)))
    published, benchmarks, registry = {}, [], []
    destination = ROOT / "results/member_a/faz_official"
    for ordinal, (method, (web_id, _, name)) in enumerate(METHODS.items(), 1):
        directory = source / method
        run = json.loads((directory / "run_meta.json").read_bytes())
        summary = json.loads((directory / "summary.json").read_bytes())
        config = json.loads((directory / "config.json").read_bytes())
        validate_config(config, model_id=web_id)
        if (run.get("status") != "PASS" or run.get("completed_samples") != 50
                or run.get("expected_samples") != 50 or run.get("failed_samples") != 0
                or run.get("config_sha256") != digest(directory / "config.json")
                or run.get("splits_sha256") != proof["splits_sha256"]
                or summary["all"]["n_images"] != 50 or summary["all"]["n_patients"] != 50
                or summary["gt_positive"]["n_images"] != 50):
            raise ValueError("Incomplete or inconsistent FAZ evidence: " + method)
        hashes = json.loads((directory / "prediction_sha256.json").read_bytes())
        if set(hashes) != expected or {p.stem for p in (directory / "predictions").glob("*.png")} != expected:
            raise ValueError("Prediction coverage differs from official test IDs")
        for case, value in hashes.items():
            if digest(directory / "predictions" / (case + ".png")) != value:
                raise ValueError("Prediction digest mismatch")
        with (directory / "per_sample.csv").open(encoding="utf-8", newline="") as stream:
            records = list(csv.DictReader(stream))
        if len(records) != 50 or {r["sample_id"] for r in records} != expected or any(r["status"] != "ok" for r in records):
            raise ValueError("Incomplete per-case metric records")
        eid = f"A-FAZ-{ordinal:03d}"
        target = destination / eid
        for filename in ("summary.json", "config.json", "run_meta.json"):
            published[target / filename] = (directory / filename).read_bytes()
        published[ROOT / "configs" / name] = (directory / "config.json").read_bytes()
        result_path = (target / "summary.json").relative_to(ROOT).as_posix()
        row = dict(experiment_id=eid, kind="baseline" if ordinal <= 2 else "extension", owner="A",
                   model_id=web_id, task_id="octa500_faz", prompt_protocol="none", status="PASS", result_path=result_path)
        for subset in ("all", "gt_positive"):
            group = summary[subset]
            for field in ("n_images", "n_patients"):
                row[f"{subset}_{field}"] = group[field]
            for metric in METRICS:
                row[f"{subset}_{metric}"] = group["metrics"][metric]["patient_macro"]
            row[f"{subset}_hd95_n_valid"] = group["metrics"]["hd95"]["n_valid_images"]
            row[f"{subset}_hd95_coverage"] = group["metrics"]["hd95"]["valid_image_fraction"]
        benchmarks.append(row)
        registration = {key: "" for key in FIELDS}
        registration.update({key: row[key] for key in row if key in registration})
        registration.update(code_commit_sha=run["code_commit_sha"], dataset_version=run["dataset_version"],
                            splits_sha256=run["splits_sha256"], config_path="configs/" + name,
                            weight_source="none", seed="0", evaluation_version="1.3")
        registry.append(registration)
    published[destination / "benchmark_summary.csv"] = csv_text(benchmarks)
    published[destination / "experiment_registry.csv"] = csv_text(registry)
    published[destination / "run_meta.json"] = (source / "run_meta.json").read_bytes()
    return published


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    files = publication(args.source)
    # Preflight the whole publication before writing anything. Existing evidence
    # cannot be replaced with a different experiment under the same IDs.
    for path, contents in files.items():
        if path.exists() and path.read_bytes() != contents:
            raise ValueError("Existing FAZ publication differs: " + path.relative_to(ROOT).as_posix())
        if args.check and not path.is_file():
            raise ValueError("Missing FAZ publication: " + path.relative_to(ROOT).as_posix())
    if not args.check:
        for path, contents in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)
    print(f"FAZ publication {'verified' if args.check else 'written'}: {len(files)} lightweight files, 5 experiments, 250 prediction hashes checked")


if __name__ == "__main__":
    main()
