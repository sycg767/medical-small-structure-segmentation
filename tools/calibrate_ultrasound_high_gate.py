"""Calibrate a high-confidence veto using existing ultrasound validation predictions."""

import argparse
import csv
import json
from pathlib import Path

from shared.aggregate import summarize
from shared.dataset import sha256
from tools.run_medsam_ultrasound import write_json
from tools.train_ultrasound_prompt_v2 import REFERENCE
from tools.validate_medsam_learned_prompts import positive_dice
from tools.validate_ultrasound_prompt_v2 import gate_scores, use_consensus

CONFIDENT = 0.95
SECONDARY = ("mean_consensus", "stability", "ensemble_heat", "heat", "verifier")


def run(directory):
    stage = directory / "consistency_validation"
    parent_summary = json.loads((stage / "summary.json").read_bytes())
    parent_meta = json.loads((stage / "run_meta.json").read_bytes())
    if parent_summary["split"] != "val" or parent_meta["status"] != "VAL_COMPLETE":
        raise ValueError("A completed validation comparison is required")
    p = directory / "consistency_proposals.json"
    selection_provenance = json.loads((stage / "validation_config.json").read_bytes())
    if (selection_provenance["consistency_proposals_sha256"] != sha256(p)
            or parent_meta["validation_config_sha256"] != sha256(stage / "validation_config.json")):
        raise ValueError("Validation proposal provenance changed")
    proposals = json.loads(p.read_bytes())
    use_consensus(proposals)
    ids = set(proposals)
    if len(ids) != parent_meta["validation_samples"]:
        raise ValueError("Incomplete validation proposals")
    selection = parent_summary["selected_policy"]
    location = selection["location"]
    archive = {sid: json.loads((REFERENCE / "records" / f"{sid}.json").read_bytes()) for sid in ids}
    scores = dict(gate_scores(proposals, location, consistency=True))[selection["score"]]
    parent = {}
    for sid in ids:
        if scores[sid] < selection["threshold"]:
            parent[sid] = archive[sid]["empty"]
            continue
        box = proposals[sid]["variants"][location]["box"]
        if list(box) == archive[sid]["variants"]["tight"]["boxes"][0]:
            parent[sid] = archive[sid]["variants"]["tight"]["metrics"]
        else:
            record = json.loads((stage / "measurements" / location / f"{sid}.json").read_bytes())
            if record["box"] != list(box) or record["prediction_sha256"] != sha256(stage / "predictions" / f"{sid}.png"):
                raise ValueError("Cached MedSAM prediction changed")
            parent[sid] = record["metrics"]
    replay = summarize(list(parent.values()), expected_sample_ids=ids)
    if any(replay[name] != parent_summary["optimized"][name] for name in ("all", "gt_positive")):
        raise ValueError("Parent comparison failed exact replay")
    reference_summary = parent_summary["reference"]
    old_gate = json.loads((REFERENCE / "heat_gate_calibration/summary.json").read_bytes())["selected"]["gate"]
    reference_rows = {sid: archive[sid]["variants"]["tight"]["metrics"]
                      if proposals[sid]["reference_score"] >= old_gate else archive[sid]["empty"] for sid in ids}
    high = {sid for sid in ids if proposals[sid]["reference_score"] >= CONFIDENT}
    high_fp = {sid for sid in high if reference_rows[sid]["empty_case"] == "pred_only"}
    high_positive = {sid for sid in high if parent[sid]["empty_case"] == "both_nonempty"}
    trials = []
    for secondary in SECONDARY:
        feature = {sid: item["variants"][location][secondary] for sid, item in proposals.items()}
        cutoffs = sorted(set([0.0, *sorted(feature[sid] for sid in high_positive)[:8]]))
        for cutoff in cutoffs:
            kept = {sid: archive[sid]["empty"] if sid in high and feature[sid] < cutoff else parent[sid] for sid in ids}
            summary = summarize(list(kept.values()), expected_sample_ids=ids)
            trial = dict(secondary=secondary, threshold=cutoff, positive_dice=positive_dice(summary),
                         complete_misses=summary["all"]["n_complete_misses"],
                         negative_fp=summary["all"]["n_negative_false_positives"],
                         high_confidence_fp=sum(kept[sid]["pred_positive"] for sid in high_fp))
            trials.append((trial, summary, kept))
    eligible = [row for row in trials if row[0]["positive_dice"] >= positive_dice(reference_summary)
                and row[0]["complete_misses"] <= reference_summary["all"]["n_complete_misses"]
                and row[0]["negative_fp"] <= reference_summary["all"]["n_negative_false_positives"]]
    if not eligible:
        raise ValueError("No high-confidence validation gate matched the reference")
    winner, result, final_rows = min(eligible, key=lambda row: (
        row[0]["high_confidence_fp"], row[0]["negative_fp"], row[0]["complete_misses"], -row[0]["positive_dice"]))
    out = directory / "focused_validation"
    out.mkdir(exist_ok=False)
    config = dict(split="val", location=location, parent_gate=selection, high_reference_heat=CONFIDENT,
                  veto_feature=winner["secondary"], veto_threshold=winner["threshold"],
                  parent_summary_sha256=sha256(stage / "summary.json"), source_sha256=sha256(__file__),
                  positive_guardrails=dict(min_dice=positive_dice(reference_summary),
                    max_complete_misses=reference_summary["all"]["n_complete_misses"]))
    write_json(out / "config.json", config)
    write_json(out / "summary.json", dict(task_id="ultrasound", split="val", spec_version=parent_summary["spec_version"],
        dataset_version=parent_summary["dataset_version"], splits_sha256=parent_summary["splits_sha256"],
        reference=reference_summary, initial_consistency=parent_summary["optimized"], optimized=result,
        localization=parent_summary["localization"], positive_dice_box_only=parent_summary["positive_dice_box_only"],
        selected_location=location, selected_veto=winner, trials=[row[0] for row in trials],
        high_confidence_reference_fp=dict(reference_heat_cutoff=CONFIDENT, before=len(high_fp),
                                         after=winner["high_confidence_fp"])))
    with (out / "per_sample.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["variant", *next(iter(parent.values())).keys()])
        writer.writeheader()
        for sid in sorted(ids):
            writer.writerow(dict(variant="reference", **reference_rows[sid]))
            writer.writerow(dict(variant="focused", **final_rows[sid]))
    write_json(out / "run_meta.json", dict(status="VAL_COMPLETE", config_sha256=sha256(out / "config.json"),
        n_images=len(ids), parent_config_sha256=parent_meta["validation_config_sha256"],
        training_weights=parent_meta["training_weights"], new_medsam_predictions=0))
    print(json.dumps(winner), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory.resolve(strict=True))
