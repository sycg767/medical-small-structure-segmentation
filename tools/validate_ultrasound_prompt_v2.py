"""Compare ultrasound prompt variants on the complete frozen validation split."""

import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from PIL import Image

from models.medsam.adapter import load_model
from models.medsam.learned_prompts import BoxLocalizer, input_pixels, propose
from models.medsam.ultrasound_prompt_v2 import BoxVerifier, normalized_boxes, present_score, proposal_crops
from shared.aggregate import summarize
from shared.contracts import Prompt, SPEC_VERSION
from shared.dataset import read_manifest, release_pins, sha256
from shared.metrics import evaluate
from shared.paths import ROOT, data_root, task_root
from tools.calibrate_medsam_heat_gate import score_validation
from tools.run_medsam_ultrasound import write_json
from tools.train_ultrasound_prompt_v2 import DEVICE, REFERENCE, TASK
from tools.validate_medsam_learned_prompts import positive_dice, read_verified

POLICIES = ("reference_box", "v2_box", "verified_choice")
SCORE_NAMES = ("verifier", "heat", "combined")
BASE_CONFIG = ROOT / "configs/medsam_ultrasound_auto_v1.json"


def geometry(box, target):
    yy, xx = np.nonzero(target)
    if not len(yy):
        return None
    l, t, r, b = box
    x0, x1, y0, y1 = xx.min(), xx.max() + 1, yy.min(), yy.max() + 1
    overlap = max(0, min(r, x1) - max(l, x0)) * max(0, min(b, y1) - max(t, y0))
    union = (r - l) * (b - t) + (x1 - x0) * (y1 - y0) - overlap
    return dict(coverage=float(target[t:b, l:r].sum() / len(yy)), box_iou=float(overlap / union))


def verify_models(directory, cfg, meta):
    if (meta["status"] != "TRAIN_COMPLETE" or meta["config_sha256"] != sha256(directory / "config.json")
            or cfg["train_split"] != "train" or cfg["selection_split"] != "val"
            or any(sha256(directory / name) != digest for name, digest in meta["weights"].items())
            or any(sha256(ROOT / name) != digest for name, digest in cfg["source_sha256"].items())):
        raise ValueError("Validation requires verified training-only checkpoints")
    reference_path = REFERENCE / "localizer.pth"
    if sha256(reference_path) != cfg["initial_localizer_sha256"]:
        raise ValueError("Initial localizer checkpoint changed")
    ref = BoxLocalizer().eval()
    ref.load_state_dict(torch.load(reference_path, map_location="cpu", weights_only=True)["state_dict"])
    updated = BoxLocalizer().to(DEVICE).eval()
    updated.load_state_dict(torch.load(directory / "localizer_v2.pth", map_location="cpu", weights_only=True))
    verifier = BoxVerifier().to(DEVICE).eval()
    verifier.load_state_dict(torch.load(directory / "verifier_v2.pth", map_location="cpu", weights_only=True))
    return ref, updated, verifier


def collect_proposals(dataset, rows, hashes, ref, updated, verifier, fallback, archived):
    reference_scores = score_validation(dataset, rows, hashes, ref)
    ref.to(DEVICE)
    output = {}
    with ThreadPoolExecutor(max_workers=6) as pool, torch.inference_mode():
        for offset in range(0, len(rows), 24):
            batch = rows[offset:offset + 24]
            samples = list(pool.map(lambda row: read_verified(dataset, row, hashes), batch))
            x = torch.from_numpy(np.stack([input_pixels(image) for image, _ in samples]))[:, None].to(DEVICE).float() / 255
            heat_old = ref(x)[0].sigmoid()
            heat_new = updated(x)[0].sigmoid()
            shapes = [image.shape[:2] for image, _ in samples]
            scores_new = present_score(heat_new).tolist()
            boxes_for_sample = []
            normalized = []
            parents = []
            for i, (shape, row, old_heat, new_heat) in enumerate(zip(
                    shapes, batch, heat_old[:, 0].cpu().numpy(), heat_new[:, 0].cpu().numpy())):
                reboxed = propose(new_heat, shape, padding=0.04, max_boxes=2, fallback_size=fallback).boxes
                alternatives = propose(old_heat, shape, padding=0.04, max_boxes=2, fallback_size=fallback).boxes
                old_box, = (tuple(b) for b in archived[row["sample_id"]]["variants"]["tight"]["boxes"])
                candidates = list(dict.fromkeys((old_box, *reboxed, *alternatives)))
                boxes_for_sample.append((candidates, old_box, reboxed[0]))
                normalized.extend(normalized_boxes(candidates, shape))
                parents.extend([i] * len(candidates))
            norm = torch.tensor(normalized, dtype=torch.float32, device=DEVICE)
            verification = verifier(proposal_crops(x[parents], norm), norm).sigmoid().tolist()
            index = 0
            for i, (row, (_, gt), (candidates, old_box, new_box)) in enumerate(zip(batch, samples, boxes_for_sample)):
                count = len(candidates)
                values = verification[index:index + count]
                index += count
                ref_score = float(reference_scores[offset + i])
                heat_confidence = scores_new[i]
                best = max(range(count), key=lambda j: values[j])
                variants = {}
                for name, box in zip(POLICIES, (old_box, new_box, candidates[best])):
                    prob = values[candidates.index(box)]
                    variants[name] = dict(box=box, verifier=prob, heat=heat_confidence,
                                          combined=float(np.sqrt(prob * heat_confidence)), geometry=geometry(box, gt))
                output[row["sample_id"]] = dict(reference_score=ref_score, variants=variants)
            if offset + len(batch) == len(rows) or (offset // 24) % 10 == 9:
                print(f"Candidate screening {offset + len(batch)}/{len(rows)}", flush=True)
    return output


def localization_summary(proposals, rows, policies=POLICIES):
    study = {}
    for policy in policies:
        patients = defaultdict(list)
        cover = []
        for row in rows:
            item = proposals[row["sample_id"]]["variants"][policy]["geometry"]
            if item is not None:
                patients[row["patient_id"]].append(item["box_iou"])
                cover.append(item["coverage"])
        study[policy] = dict(box_iou_patient_macro=mean(map(mean, patients.values())),
                             median_gt_coverage=float(np.median(cover)),
                             coverage_below_50pct=sum(value < 0.5 for value in cover),
                             coverage_below_90pct=sum(value < 0.9 for value in cover))
    return study


def box_overlap(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union


def use_consensus(proposals):
    """Keep nearly aligned v1 boxes and replace materially different boxes."""
    for item in proposals.values():
        variants = item["variants"]
        original = variants["reference_box"]
        stable = variants["mean_box"]
        variants["consensus_switch"] = stable if box_overlap(original["box"], stable["box"]) < 0.80 else original


def measure_boxes(directory, dataset, rows, hashes, proposals, location, archived, pending, measured):
    root = directory / "measurements" / location
    root.mkdir(parents=True, exist_ok=True)
    masks = directory / "predictions"
    masks.mkdir(exist_ok=True)
    model = None
    for n, row in enumerate(rows, 1):
        sid = row["sample_id"]
        if sid not in pending:
            continue
        box = proposals[sid]["variants"][location]["box"]
        if list(box) == archived[sid]["variants"]["tight"]["boxes"][0]:
            measured[sid] = archived[sid]["variants"]["tight"]["metrics"]
            continue
        path = root / f"{sid}.json"
        if path.exists():
            saved = json.loads(path.read_bytes())
            if saved["box"] != list(box) or saved["prediction_sha256"] != sha256(masks / f"{sid}.png"):
                raise ValueError("Cached prediction is incompatible with this comparison")
            measured[sid] = saved["metrics"]
            continue
        if model is None:
            model = load_model(task_id=TASK, device=DEVICE, config_path=BASE_CONFIG)
        image, gt = read_verified(dataset, row, hashes)
        prompt = Prompt((tuple(box),), "auto")
        mask = model.predict(image, prompt=prompt)
        metrics = dict(sample_id=sid, patient_id=row["patient_id"], status="ok", **evaluate(mask, gt))
        destination = masks / f"{sid}.png"
        temporary = destination.with_suffix(".tmp")
        Image.fromarray(mask * 255).save(temporary, format="PNG")
        temporary.replace(destination)
        write_json(path, dict(box=box, prediction_sha256=sha256(destination), metrics=metrics))
        measured[sid] = metrics
        if len(measured) % 50 == 0:
            print(f"MedSAM {location} {len(measured)} evaluated or reused", flush=True)


def gate_scores(proposals, policy, consistency):
    for name in SCORE_NAMES:
        yield name, {sid: item["variants"][policy][name] for sid, item in proposals.items()}
    if consistency:
        yield "reference_heat", {sid: item["reference_score"] for sid, item in proposals.items()}
        for feature in ("heat", "verifier", "mean_consensus", "stability", "ensemble_heat"):
            for weight in (0.025, 0.05, 0.10, 0.20, 0.35, 0.50):
                yield f"reference_plus_{feature}_{weight}", {
                    sid: (1 - weight) * item["reference_score"] + weight * item["variants"][policy][feature]
                    for sid, item in proposals.items()}


def select_gate(proposals, archived, reference, positive_measured, pos_ids, neg_ids, location, consistency):
    trials = []
    high = {sid for sid in neg_ids if proposals[sid]["reference_score"] >= 0.95}
    for policy, measured in (("reference_box", {sid: archived[sid]["variants"]["tight"]["metrics"] for sid in pos_ids}),
                             (location, positive_measured)):
        for score_name, score in gate_scores(proposals, policy, consistency):
            # A threshold beyond the eighth smallest positive cannot satisfy the seven-miss reference cap.
            thresholds = sorted(set([0.0, *sorted(score[sid] for sid in pos_ids)[:reference["all"]["n_complete_misses"] + 1]]))
            for cut in thresholds:
                positive = [measured[sid] if score[sid] >= cut else archived[sid]["empty"] for sid in pos_ids]
                result = summarize(positive, expected_sample_ids=pos_ids)
                trials.append(dict(location=policy, score=score_name, threshold=cut,
                                   positive_dice=positive_dice(result), complete_misses=result["all"]["n_complete_misses"],
                                   negatives_routed=sum(score[sid] >= cut for sid in neg_ids),
                                   high_reference_routed=sum(score[sid] >= cut for sid in high)))
    matched = [row for row in trials if row["complete_misses"] <= reference["all"]["n_complete_misses"]]
    exact = [row for row in matched if row["positive_dice"] >= positive_dice(reference)]
    if not exact:
        raise ValueError("No validation operating point met the positive guardrails")
    def preference(row):
        return row["negatives_routed"], row["high_reference_routed"], -row["positive_dice"]
    if not consistency:
        return trials, min(exact, key=preference)
    two_stage = [row for row in matched if row["location"] == location
                 and row["positive_dice"] >= positive_dice(reference) - 0.005
                 and row["negatives_routed"] < reference["all"]["n_negative_false_positives"]]
    strict_two_stage = [row for row in two_stage if row["positive_dice"] >= positive_dice(reference)]
    selected = min(strict_two_stage or two_stage or exact, key=preference)
    return trials, selected


def validate(training, *, consistency=False):
    directory = training / "consistency_validation" if consistency else training
    directory.mkdir(exist_ok=True)
    cfg_path = training / "config.json"
    cfg = json.loads(cfg_path.read_bytes())
    meta = json.loads((training / "train_meta.json").read_bytes())
    source = {name: sha256(ROOT / name) for name in ("tools/validate_ultrasound_prompt_v2.py",
                "models/medsam/adapter.py", "shared/metrics.py", "shared/aggregate.py")}
    val_cfg = dict(split="val", base_config_sha256=sha256(BASE_CONFIG),
                   weights=meta["weights"], source_sha256=source, training_config_sha256=sha256(cfg_path))
    if consistency:
        provenance = json.loads((training / "consistency_provenance.json").read_bytes())
        if (provenance["split"] != "val"
                or provenance["input_proposals_sha256"] != sha256(training / "validation_proposals.json")
                or provenance["screen_source_sha256"] != sha256(ROOT / "tools/screen_ultrasound_prompt_consistency.py")):
            raise ValueError("Consistency proposal provenance changed")
        val_cfg.update(consistency_proposals_sha256=sha256(training / "consistency_proposals.json"),
                       consistency_screen_sha256=provenance["screen_source_sha256"], switch_box_iou=0.80)
    protocol = directory / "validation_config.json"
    if protocol.is_file() and json.loads(protocol.read_bytes()) != val_cfg:
        raise ValueError("Cannot resume with modified validation provenance")
    write_json(protocol, val_cfg)
    torch.set_num_threads(4)
    dataset = task_root(data_root(), TASK)
    rows, hashes, release = read_manifest(dataset, TASK, pins=release_pins(TASK))
    if release["hashes"] != cfg["release_hashes"]:
        raise ValueError("Frozen release changed")
    rows = [row for row in rows if row["split"] == "val"]
    ids = {row["sample_id"] for row in rows}
    archived = {sid: json.loads((REFERENCE / "records" / f"{sid}.json").read_bytes()) for sid in ids}
    pos_ids = {row["sample_id"] for row in rows if row["has_foreground"] == "1"}
    neg_ids = ids - pos_ids
    calibration = json.loads((REFERENCE / "heat_gate_calibration/summary.json").read_bytes())
    if (calibration["split"] != "val" or calibration["splits_sha256"] != release["hashes"]["splits.csv"]
            or calibration["parent_config_sha256"] != sha256(REFERENCE / "config.json")):
        raise ValueError("Existing reference validation provenance changed")
    reference = calibration["selected"]
    ref, updated, verifier = verify_models(training, cfg, meta)
    proposal_file = directory / "validation_proposals.json"
    if consistency:
        proposals = json.loads((training / "consistency_proposals.json").read_bytes())
        use_consensus(proposals)
        best_location = "consensus_switch"
        localization = localization_summary(proposals, rows, (*POLICIES, "mean_box", "median_box",
                                                             "ensemble_box", best_location))
    elif proposal_file.exists():
        proposals = json.loads(proposal_file.read_bytes())
    else:
        proposals = collect_proposals(dataset, rows, hashes, ref, updated, verifier, cfg["fallback_size"], archived)
        write_json(proposal_file, proposals)
    del ref, updated, verifier
    torch.cuda.empty_cache()
    if set(proposals) != ids:
        raise ValueError("Proposal set differs from the frozen validation split")
    if not consistency:
        localization = localization_summary(proposals, rows)
        best_location = min(("v2_box", "verified_choice"), key=lambda name: (
            localization[name]["coverage_below_50pct"], -localization[name]["box_iou_patient_macro"]))
    print("Validation localization", json.dumps(localization), flush=True)
    reference_rows = {sid: archived[sid]["variants"]["tight"]["metrics"]
                      if proposals[sid]["reference_score"] >= reference["gate"] else archived[sid]["empty"] for sid in ids}
    reference_replay = summarize(list(reference_rows.values()), expected_sample_ids=ids)
    if any(reference_replay[k] != reference[k] for k in ("all", "gt_positive")):
        raise ValueError("Existing validation reference failed exact replay")

    measured = {}
    print(f"Measuring {best_location} on {len(pos_ids)} validation positives", flush=True)
    measure_boxes(directory, dataset, rows, hashes, proposals, best_location, archived, pos_ids, measured)
    box_only = {name: positive_dice(summarize(box_rows, expected_sample_ids=pos_ids)) for name, box_rows in
                (("reference_box", [archived[sid]["variants"]["tight"]["metrics"] for sid in pos_ids]),
                 (best_location, list(measured.values())))}
    trials, selected = select_gate(proposals, archived, reference, measured, pos_ids, neg_ids, best_location, consistency)
    write_json(directory / "gate_trials.json", dict(selected=selected, trials=trials))
    policy, score_name, cutoff = selected["location"], selected["score"], selected["threshold"]
    scores = dict(gate_scores(proposals, policy, consistency))[score_name]
    accepted = {sid for sid, value in scores.items() if value >= cutoff}
    if policy == "reference_box":
        measured = {sid: archived[sid]["variants"]["tight"]["metrics"] for sid in pos_ids}
    print(f"Validating selected gate; {len(neg_ids & accepted)} negative frames are sent to MedSAM", flush=True)
    measure_boxes(directory, dataset, rows, hashes, proposals, policy, archived, neg_ids & accepted, measured)
    optimized_rows = {sid: measured[sid] if sid in accepted else archived[sid]["empty"] for sid in ids}
    optimized = summarize(list(optimized_rows.values()), expected_sample_ids=ids)
    high_reference = {sid for sid in neg_ids if proposals[sid]["reference_score"] >= 0.95
                      and reference_rows[sid]["pred_positive"]}
    high_remaining = sum(optimized_rows[sid]["pred_positive"] for sid in high_reference)
    result = dict(task_id=TASK, split="val", prompt_mode="auto", spec_version=SPEC_VERSION,
                  dataset_version=release["dataset_version"], splits_sha256=release["hashes"]["splits.csv"],
                  reference=reference_replay, optimized=optimized, localization=localization,
                  selected_policy=selected, positive_dice_box_only=box_only,
                  high_confidence_reference_fp=dict(reference_heat_cutoff=0.95, before=len(high_reference),
                                                    after=high_remaining))
    write_json(directory / "summary.json", result)
    with (directory / "per_sample.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["variant", *next(iter(optimized_rows.values())).keys()])
        writer.writeheader()
        for row in rows:
            sid = row["sample_id"]
            writer.writerow(dict(variant="reference", **reference_rows[sid]))
            writer.writerow(dict(variant="optimized", **optimized_rows[sid]))
    write_json(directory / "run_meta.json", dict(status="VAL_COMPLETE", validation_config_sha256=sha256(protocol),
        validation_samples=len(ids), reference_calibration_sha256=sha256(REFERENCE / "heat_gate_calibration/summary.json"),
        base_checkpoint_sha256=json.loads(BASE_CONFIG.read_bytes())["checkpoint_sha256"],
        new_gpu_predictions=sum(1 for _ in (directory / "predictions").glob("*.png")), training_weights=meta["weights"]))
    for name, arm in (("reference", reference_replay), ("optimized", optimized)):
        print(name, "pos_dice", positive_dice(arm), "negative_FP", arm["all"]["n_negative_false_positives"],
              "complete_misses", arm["all"]["n_complete_misses"], flush=True)
    print("Selected", json.dumps(selected), "high confidence FP", len(high_reference), "->", high_remaining, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--consistency", action="store_true")
    args = parser.parse_args()
    validate(args.directory.resolve(strict=True), consistency=args.consistency)
