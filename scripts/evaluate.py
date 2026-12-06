"""Evaluate one complete set of original-space prediction PNGs."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.aggregate import summarize
from shared.contracts import MODEL_IDS, TASK_IDS
from shared.dataset import load_sample, read_samples, release_pins, verify
from shared.metrics import evaluate
from shared.paths import data_root, task_root


def evaluate_directory(task, split, predictions, *, model, prompt_mode, root=None):
    if (model == "medsam") != (prompt_mode != "none"):
        raise ValueError("MedSAM needs a prompt protocol; other baseline models use none")
    dataset = task_root(data_root(root), task)
    release = verify(dataset, task, pins=release_pins(task))
    rows = read_samples(dataset, split)
    if prompt_mode == "oracle":
        rows = [row for row in rows if row["has_foreground"] == "1"]
    expected = {row["sample_id"] for row in rows}
    actual = {path.stem for path in predictions.glob("*.png")}
    if not expected or actual != expected:
        raise ValueError(f"Prediction coverage differs: expected {len(expected)}, found {len(actual)}, missing {len(expected - actual)}")
    output = []
    for row in rows:
        _, mask = load_sample(dataset, row)
        with Image.open(predictions / (row["sample_id"] + ".png")) as image:
            prediction = np.asarray(image)
            if image.format != "PNG" or image.mode != "L" or not np.isin(prediction, (0, 255)).all():
                raise ValueError(f"Prediction is not a binary single-channel PNG: {row['sample_id']}")
        output.append(dict(sample_id=row["sample_id"], patient_id=row["patient_id"], status="ok",
                           **evaluate((prediction != 0).astype(np.uint8), mask)))
    summary = summarize(output, expected_sample_ids=expected)
    return output, {**summary, "task_id": task, "model_id": model, "split": split, "prompt_mode": prompt_mode,
                    "scope": "GT-positive oracle subset" if prompt_mode == "oracle" else "full split",
                    "dataset_version": release["dataset_version"], "splits_sha256": release["hashes"]["splits.csv"]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task", required=True, choices=TASK_IDS)
    cli.add_argument("--model", required=True, choices=MODEL_IDS)
    cli.add_argument("--split", choices=("train", "val", "test"), default="test")
    cli.add_argument("--prompt-mode", choices=("none", "auto", "manual", "oracle"), default="none")
    cli.add_argument("--predictions", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--data-root")
    args = cli.parse_args()
    rows, summary = evaluate_directory(args.task, args.split, args.predictions, model=args.model,
                                       prompt_mode=args.prompt_mode, root=args.data_root)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "per_sample.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
