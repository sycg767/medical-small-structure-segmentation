"""Compare a heatmap-based rejection score on a completed MedSAM validation run."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from models.medsam.learned_prompts import BoxLocalizer, input_pixels
from shared.aggregate import summarize
from shared.dataset import dataset_path, read_manifest, release_pins, sha256
from shared.paths import ROOT, data_root, task_root
from tools.run_medsam_ultrasound import write_json
from tools.validate_medsam_learned_prompts import positive_dice


def heat_score(logits):
    heat = logits.sigmoid().flatten(1)
    return heat.topk(max(1, heat.shape[1] // 256), dim=1).values.mean(1)


def score_validation(root, rows, hashes, model):
    scores = []
    with torch.inference_mode():
        for start in range(0, len(rows), 24):
            batch = []
            for row in rows[start:start + 24]:
                relative = row["image_path"]
                path = dataset_path(root, relative, "images")
                if sha256(path) != hashes[relative]:
                    raise ValueError("Validation image SHA mismatch")
                with Image.open(path) as image:
                    batch.append(input_pixels(np.asarray(image.convert("RGB"))))
            tensor = torch.from_numpy(np.stack(batch))[:, None].float() / 255
            logits, _ = model(tensor)
            scores.extend(heat_score(logits).tolist())
    return np.asarray(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    config = json.loads((run / "config.json").read_bytes())
    meta = json.loads((run / "run_meta.json").read_bytes())
    original = json.loads((run / "summary.json").read_bytes())
    checkpoint = run / "localizer.pth"
    if (meta["status"] != "VAL_COMPLETE" or config["split"] != "val"
            or meta["config_sha256"] != sha256(run / "config.json")
            or meta["localizer_sha256"] != sha256(checkpoint)):
        raise ValueError("Calibration requires a verified, completed validation run")

    task = config["task_id"]
    root = task_root(data_root(), task)
    rows, hashes, release = read_manifest(root, task, pins=release_pins(task))
    if config["release_hashes"] != release["hashes"]:
        raise ValueError("Validation release differs from the parent run")
    val = [row for row in rows if row["split"] == "val"]
    if len(val) != meta["completed_samples"]:
        raise ValueError("Parent run did not cover the full validation split")
    samples = {row["sample_id"] for row in val}
    records = [json.loads((run / "records" / f"{row['sample_id']}.json").read_bytes()) for row in val]
    padding = original["selected_padding"]
    box_only = original["box_only"][padding]
    present = np.array([record["empty"]["gt_positive"] for record in records], dtype=bool)

    torch.set_num_threads(4)
    model = BoxLocalizer().eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"])
    scores = score_validation(root, val, hashes, model)
    quantiles = np.linspace(0, 0.10, 11)
    thresholds = np.unique(np.r_[0.0, np.quantile(scores[present], quantiles)])
    trials = []
    for threshold in thresholds:
        selected_rows = [r["variants"][padding]["metrics"] if score >= threshold else r["empty"]
                         for r, score in zip(records, scores)]
        result = summarize(selected_rows, expected_sample_ids=samples)
        trials.append(dict(result, score="heat_top_1_over_256", gate=float(threshold)))

    available = [*trials, dict(original["selected"], score="presence")]
    eligible = [item for item in available if
                item["all"]["n_complete_misses"] <= box_only["all"]["n_complete_misses"] + int(0.10 * present.sum())
                and positive_dice(item) >= positive_dice(box_only) - 0.02]
    selected = min(eligible, key=lambda item: (item["all"]["n_negative_false_positives"], -positive_dice(item)))
    output = run / "heat_gate_calibration"
    output.mkdir(exist_ok=False)
    summary = dict(task_id=task, split="val", prompt_mode="auto", dataset_version=config["dataset_version"],
                   splits_sha256=config["splits_sha256"], selected_padding=padding,
                   parent_config_sha256=meta["config_sha256"], parent_summary_sha256=sha256(run / "summary.json"),
                   calibrator_sha256=sha256(ROOT / "tools/calibrate_medsam_heat_gate.py"),
                   localizer_sha256=meta["localizer_sha256"], positive_quantiles=quantiles.tolist(),
                   source_score="mean of the largest 1/256 of heatmap probabilities",
                   presence_gate=original["selected"], heat_gate_trials=trials, selected=selected)
    write_json(output / "summary.json", summary)
    selection = json.loads((run / "selected_prompt.json").read_bytes())
    selection.update(score=selected["score"], score_threshold=selected["gate"])
    write_json(output / "selected_prompt.json", selection)
    print(f"[{task}] {selected['score']} gate={selected['gate']:.4f}: "
          f"all Dice={selected['all']['metrics']['dice']['patient_macro']:.4f} "
          f"positive Dice={positive_dice(selected):.4f} "
          f"FP={selected['all']['n_negative_false_positives']} misses={selected['all']['n_complete_misses']}")


if __name__ == "__main__":
    main()
