"""Validate A's five frozen FAZ recipes on the official 140/10/50 split.

All configurations are chosen using the ten validation cases before any test
inference. Raw images are never modified. Predictions and per-case metrics stay
in the local output directory. Publication is a separate explicit operation.
"""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import PIL
import scipy
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from models.member_a_faz import DATASET_VERSION, METHODS, FazPredictor, candidate_grids, make_config
from shared.aggregate import summarize
from shared.contracts import SPEC_VERSION, validate_mask
from shared.metrics import METRICS, evaluate
from web.backend.octa500 import CHANNEL_DIRS, OCTA_DATASET_DIR, SPLIT_RANGES, load_octa_arrays


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_data():
    ids = {split: [str(n) for n in values] for split, values in SPLIT_RANGES.items()}
    if ids != {"train": list(map(str, range(10301, 10441))),
               "val": list(map(str, range(10441, 10451))),
               "test": list(map(str, range(10451, 10501)))}:
        raise ValueError("Web split differs from the official 140/10/50 protocol")
    meta = json.loads((OCTA_DATASET_DIR / "dataset_manifest.json").read_bytes())
    sums_path = OCTA_DATASET_DIR / "SHA256SUMS.txt"
    if digest(sums_path) != meta["sha256sums_file_sha256"]:
        raise ValueError("Dataset file manifest digest mismatch")
    expected_paths = {f"{folder}/{case}.bmp" for values in ids.values() for case in values
                      for folder in ("GT_FAZ", *(f"ProjectionMaps/{c}" for c in CHANNEL_DIRS))}
    recorded = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        value, relative = line.split("  ", 1)
        path = (OCTA_DATASET_DIR / relative).resolve()
        if not path.is_relative_to(OCTA_DATASET_DIR.resolve()) or relative in recorded:
            raise ValueError("Invalid dataset SHA manifest path")
        if digest(path) != value:
            raise ValueError("Dataset SHA mismatch: " + relative)
        recorded[relative] = value
    if set(recorded) != expected_paths:
        raise ValueError("Dataset does not contain exactly the required 800 files")
    cases = {str(case["case_id"]): case["split"] for case in meta["cases"]}
    input_groups, positive_counts = defaultdict(list), defaultdict(int)
    for split, values in ids.items():
        for case in values:
            if cases.get(case) != split:
                raise ValueError("Dataset manifest case split mismatch")
            image, gt, loaded_split = load_octa_arrays(case)
            if loaded_split != split or image.shape != (304, 304, 3):
                raise ValueError("Dataset array layout mismatch")
            # Detect exact duplicate algorithm inputs, including across splits.
            key = hashlib.sha256(image[:, :, 1].tobytes()).hexdigest()
            input_groups[key].append(dict(case_id=case, split=split))
            positive_counts[split] += int(gt.any())
    duplicates = [group for group in input_groups.values() if len(group) > 1]
    if any(len({item["split"] for item in group}) > 1 for group in duplicates):
        raise ValueError("Duplicate algorithm inputs across splits")
    splits_text = "sample_id,patient_id,split\n" + "".join(
        f"{case},{case},{split}\n" for split, values in ids.items() for case in values)
    return ids, splits_text, dict(
        status="PASS", dataset_version=DATASET_VERSION, verified_files=len(recorded),
        dataset_manifest_sha256=digest(OCTA_DATASET_DIR / "dataset_manifest.json"),
        dataset_files_sha256=digest(sums_path),
        splits_sha256=hashlib.sha256(splits_text.encode()).hexdigest(),
        split_counts={k: len(v) for k, v in ids.items()}, positive_counts=dict(positive_counts),
        duplicate_input_groups=duplicates, cross_split_duplicates=0,
        input_protocol="channel 1 = OCTA(ILM_OPL); 304x304; no RGB luminance mixing",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    np.random.seed(0)

    def log(event, **fields):
        record = dict(utc=datetime.now(timezone.utc).isoformat(), event=event, **fields)
        line = json.dumps(record, ensure_ascii=False)
        with (out / "run.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    sources = ["tools/run_a_faz_official.py", "models/member_a_faz.py", "models/member_a_v3.py",
               "models/traditional.py", "shared/metrics.py", "shared/aggregate.py",
               "shared/contracts.py", "web/backend/octa500.py"]
    meta = dict(status="RUNNING", created_utc=datetime.now(timezone.utc).isoformat(),
                command=["python", "tools/run_a_faz_official.py", "--out", str(args.out.as_posix())],
                code_commit_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                working_tree_dirty=True, source_sha256={f: digest(ROOT / f) for f in sources},
                source_archive_sha256=digest(ROOT / "Member_A_Final_V3.zip"),
                environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                                 pillow=PIL.__version__, opencv=cv2.__version__, platform=platform.platform()),
                seed=0, device="cpu", checkpoint_sha256=None, evaluation_version=SPEC_VERSION,
                prompt_mode="none", training="No learned weights; 140 training cases retained, no fitting required",
                selection="Maximum mean Dice over all 10 official validation cases; first candidate wins ties",
                limitations="Existing A algorithms were previously developed on another split of this dataset; this rerun is not a previously unseen external test.")
    save(out / "run_meta.json", meta)
    try:
        ids, splits_text, proof = verify_data()
        save(out / "data_verification.json", proof)
        (out / "splits.csv").write_text(splits_text, encoding="utf-8", newline="\n")
        save(out / "search_grids.json", candidate_grids())
        log("data_verified", files=proof["verified_files"], split_counts=proof["split_counts"])
        val = [load_octa_arrays(case)[:2] for case in ids["val"]]
        configs = {}
        for method, grid in candidate_grids().items():
            directory = out / method
            directory.mkdir()
            scores = []
            for candidate in grid:
                model = FazPredictor(make_config(method, candidate))
                dice = []
                for image, gt in val:
                    mask = model.predict(image)
                    denom = int(mask.sum()) + int(gt.sum())
                    dice.append(2 * int((mask & gt).sum()) / denom if denom else 1.)
                scores.append(dict(settings=candidate, val_dice=float(np.mean(dice))))
            save(directory / "validation.json", scores)
            best = max(scores, key=lambda row: row["val_dice"])
            config = make_config(method, best["settings"])
            config.update(selection_split="val", selection_n=10, val_dice=best["val_dice"], splits_sha256=proof["splits_sha256"])
            save(directory / "config.json", config)
            configs[method] = config
            log("validation_selected", method=method, candidates=len(grid), val_dice=best["val_dice"], settings=best["settings"])
        frozen = {method: digest(out / method / "config.json") for method in configs}
        save(out / "frozen_configs.json", frozen)
        log("all_configs_frozen_before_test")
        final_rows = []
        for ordinal, (method, config) in enumerate(configs.items(), 1):
            directory = out / method
            predictions = directory / "predictions"
            predictions.mkdir()
            model = FazPredictor(config)
            records, prediction_hashes = [], {}
            for case in ids["test"]:
                image, gt, _ = load_octa_arrays(case)
                start = time.perf_counter()
                mask = model.predict(image)
                elapsed = (time.perf_counter() - start) * 1000
                validate_mask(mask, gt.shape)
                target = predictions / f"{case}.png"
                Image.fromarray(mask * 255).save(target)
                with Image.open(target) as saved:
                    restored = (np.asarray(saved) // 255).astype(np.uint8)
                if not np.array_equal(mask, restored):
                    raise ValueError("Prediction PNG roundtrip changed the mask")
                prediction_hashes[case] = digest(target)
                records.append(dict(sample_id=case, patient_id=case, status="ok", inference_ms=elapsed,
                                    **evaluate(restored, gt)))
            summary = summarize(records, expected_sample_ids=set(ids["test"]))
            summary.update(task_id="octa500_faz", model_id=METHODS[method][0], faz_method=method,
                           split="test", prompt_mode="none", dataset_version=DATASET_VERSION,
                           splits_sha256=proof["splits_sha256"], scope="full official 50-case test split",
                           aggregation="patient_macro; one image per original case ID")
            save(directory / "summary.json", summary)
            table(directory / "per_sample.csv", records)
            table(directory / "per_patient.csv", [dict(patient_id=r["patient_id"], **{k: r[k] for k in METRICS}) for r in records])
            save(directory / "prediction_sha256.json", prediction_hashes)
            if digest(directory / "config.json") != frozen[method]:
                raise ValueError("Config changed after validation freeze")
            run = dict(meta, status="PASS", experiment_id=f"A-FAZ-{ordinal:03d}",
                       task_id="octa500_faz", model_id=METHODS[method][0], split="test",
                       dataset_version=DATASET_VERSION, splits_sha256=proof["splits_sha256"],
                       dataset_files_sha256=proof["dataset_files_sha256"],
                       config_sha256=frozen[method], completed_samples=len(records), expected_samples=50,
                       failed_samples=0, input_channel=config["input_channel"],
                       mean_inference_ms=float(np.mean([r["inference_ms"] for r in records])))
            save(directory / "run_meta.json", run)
            line = dict(experiment_id=run["experiment_id"], method=method, model_id=METHODS[method][0],
                        n_images=50, **{k: summary["all"]["metrics"][k]["patient_macro"] for k in METRICS},
                        hd95_n_valid=summary["all"]["metrics"]["hd95"]["n_valid_images"],
                        mean_inference_ms=run["mean_inference_ms"])
            final_rows.append(line)
            log("test_completed", **line)
        table(out / "summary.csv", final_rows)
        meta.update(status="PASS", completed_utc=datetime.now(timezone.utc).isoformat(),
                    experiments=5, test_predictions=250)
        save(out / "run_meta.json", meta)
        log("complete", experiments=5, predictions=250)
    except Exception as error:
        meta.update(status="FAILED", error=str(error))
        save(out / "run_meta.json", meta)
        log("failed", error=str(error))
        raise


if __name__ == "__main__":
    main()
