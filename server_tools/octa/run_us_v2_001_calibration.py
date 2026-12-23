#!/usr/bin/env python3
"""Stage 1: EXP-US-V2-001-CALIBRATION (Validation-Only Diagnosis & Threshold Calibration).

Loads the frozen Epoch 8 best checkpoint from EXP-UNIFIED-ULTRASOUND (NO retraining):
1. Generates & saves original-resolution (420x580) validation probability maps (837 images).
2. Verifies exact reproduction of Val All Dice (~0.7513765) and Val Positive Dice (~0.5086356) at thr=0.50.
3. Scans 18 single thresholds (0.05..0.90) + 35 dual thresholds (T_presence x T_seg, top 0.5% mean).
4. Runs 9-point miss-detection diagnostic analysis on validation split.
5. Saves all lightweight JSON/CSV diagnostics atomically via FailoverRunStore.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

CODE_DIR = Path("/root/cv-work-sam-octa/code")
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from device_utils import print_accelerator_summary
from failover_io import FailoverRunStore, probe_oss_writable, sha256_file
from train_exp_faz_001 import compute_code_digest, write_csv_atomic
from train_exp_faz_003_medsam_joint import (
    build_joint_medsam,
    joint_medsam_forward_logits,
    load_trainable_state,
)
from train_unified_joint_lora import load_rgb_and_mask, read_split_rows
from us_v2_common import (
    EXPECTED_MEDSAM_SHA256,
    EXPECTED_PREV_EP8_SHA256,
    EXPECTED_SPLITS_SHA256,
    REF_VAL_ALL_DICE,
    REF_VAL_POS_DICE,
    evaluate_canonical,
    evaluate_prob_dict_fast,
    image_presence_score,
    scan_validation_thresholds,
    select_best_candidate,
)

EXP_ID = "EXP-US-V2-001-CALIBRATION"


def _top_frac_mean(prob: np.ndarray, frac: float) -> float:
    return image_presence_score(prob, top_frac=frac)


def run_validation_diagnosis(
    probs_map: dict[str, np.ndarray],
    gt_map: dict[str, np.ndarray],
    val_rows: list[dict[str, str]],
) -> dict[str, Any]:
    """9-point miss-detection diagnosis on validation set ONLY."""
    groups: dict[str, list[dict[str, Any]]] = {
        "pos_correct": [],
        "pos_empty": [],
        "neg_correct": [],
        "neg_fp": [],
    }
    area_ratios_pos = []
    per_patient_diag: dict[str, dict[str, Any]] = {}
    pos_empty_sids = []

    for r in val_rows:
        sid = r["sample_id"]
        pid = r["patient_id"]
        prob = probs_map[sid]
        gt = gt_map[sid]
        pred50 = (prob > 0.50).astype(np.uint8)
        m50 = evaluate_canonical(pred50, gt, compute_hd95=False)

        info = {
            "sample_id": sid,
            "patient_id": pid,
            "max_prob": float(prob.max()),
            "top01_mean": _top_frac_mean(prob, 0.001),
            "top05_mean": _top_frac_mean(prob, 0.005),
            "top10_mean": _top_frac_mean(prob, 0.010),
            "pred_area_50": int(m50["pred_area"]),
            "gt_area": int(m50["gt_area"]),
            "dice_50": float(m50["dice"]),
        }
        if m50["gt_positive"]:
            if m50["pred_positive"]:
                groups["pos_correct"].append(info)
            else:
                groups["pos_empty"].append(info)
                pos_empty_sids.append(sid)
            area_ratios_pos.append(m50["pred_area"] / max(m50["gt_area"], 1))
        else:
            if m50["pred_positive"]:
                groups["neg_fp"].append(info)
            else:
                groups["neg_correct"].append(info)

        pd = per_patient_diag.setdefault(pid, {"patient_id": pid, "n_pos": 0, "n_pos_empty": 0, "n_neg": 0, "n_neg_fp": 0})
        if m50["gt_positive"]:
            pd["n_pos"] += 1
            if not m50["pred_positive"]:
                pd["n_pos_empty"] += 1
        else:
            pd["n_neg"] += 1
            if m50["pred_positive"]:
                pd["n_neg_fp"] += 1

    def _agg_group(lst: list[dict[str, Any]]) -> dict[str, Any]:
        if not lst:
            return {"count": 0}
        out = {"count": len(lst)}
        for k in ("max_prob", "top01_mean", "top05_mean", "top10_mean"):
            vals = np.array([x[k] for x in lst], dtype=np.float64)
            out[k] = {
                "mean": round(float(vals.mean()), 5),
                "median": round(float(np.median(vals)), 5),
                "p10": round(float(np.percentile(vals, 10)), 5),
                "p90": round(float(np.percentile(vals, 90)), 5),
            }
        return out

    # Check low-threshold recovery on the pos_empty images (at thr=0.10, 0.15, 0.20, 0.25, 0.30)
    low_thr_recovery = {}
    for thr in (0.10, 0.15, 0.20, 0.25, 0.30):
        recovered = 0
        rec_dices = []
        for sid in pos_empty_sids:
            pred = (probs_map[sid] > thr).astype(np.uint8)
            m = evaluate_canonical(pred, gt_map[sid], compute_hd95=False)
            if m["tp"] > 0:
                recovered += 1
            rec_dices.append(m["dice"])
        low_thr_recovery[f"thr_{thr:.2f}"] = {
            "n_pos_empty_at_050": len(pos_empty_sids),
            "n_recovered_with_tp_gt_0": recovered,
            "recovery_rate": round(recovered / len(pos_empty_sids), 4) if pos_empty_sids else 0.0,
            "mean_dice_on_missed": round(float(np.mean(rec_dices)), 4) if rec_dices else 0.0,
        }

    pat_list = sorted(per_patient_diag.values(), key=lambda x: int(x["patient_id"]) if x["patient_id"].isdigit() else 999)
    for p in pat_list:
        p["pos_miss_rate"] = round(p["n_pos_empty"] / p["n_pos"], 4) if p["n_pos"] > 0 else 0.0
        p["neg_fp_rate"] = round(p["n_neg_fp"] / p["n_neg"], 4) if p["n_neg"] > 0 else 0.0

    return {
        "group_prob_stats": {k: _agg_group(v) for k, v in groups.items()},
        "pos_pred_gt_area_ratio_at_050": {
            "mean": round(float(np.mean(area_ratios_pos)), 4),
            "median": round(float(np.median(area_ratios_pos)), 4),
        },
        "per_patient_miss_distribution": pat_list,
        "almost_all_empty_patients": [p["patient_id"] for p in pat_list if p["n_pos"] > 0 and p["pos_miss_rate"] >= 0.80],
        "low_threshold_recovery_on_missed_positives": low_thr_recovery,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-root", type=Path, default=Path("/root/cv-work-sam-octa/datasets/ultrasound"))
    p.add_argument("--weights", type=Path, default=Path("/root/cv-work-sam-octa/inputs/medsam_vit_b.pth"))
    p.add_argument("--prev-ckpt", type=Path, default=Path("/root/cv-work-sam-octa/failover/UNIFIED_JOINT_LORA/EXP-UNIFIED-ULTRASOUND/checkpoints/best_val_dice.pth"))
    p.add_argument("--sam-octa-code", type=Path, default=Path("/root/cv-work-sam-octa/code/SAM-OCTA-extend"))
    p.add_argument("--failover-parent", type=Path, default=Path("/root/cv-work-sam-octa/failover/ULTRASOUND_OPT_V2"))
    p.add_argument("--oss-mirror-parent", type=Path, default=Path("/workspace/research/cv-work-sam-octa/outputs/ULTRASOUND_OPT_V2"))
    args = p.parse_args()

    from segment_anything.utils.transforms import ResizeLongestSide
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== {EXP_ID}: Validation Diagnosis & Threshold Calibration ===", flush=True)
    print_accelerator_summary("0")

    # Verify frozen hashes
    splits_sha = sha256_file(args.dataset_root / "splits.csv")
    weights_sha = sha256_file(args.weights)
    prev_ckpt_sha = sha256_file(args.prev_ckpt)
    assert splits_sha == EXPECTED_SPLITS_SHA256, f"splits SHA mismatch: {splits_sha}"
    assert weights_sha == EXPECTED_MEDSAM_SHA256, f"weights SHA mismatch: {weights_sha}"
    assert prev_ckpt_sha == EXPECTED_PREV_EP8_SHA256, f"prev_ckpt SHA mismatch: {prev_ckpt_sha}"

    live_oss = probe_oss_writable(args.oss_mirror_parent / EXP_ID)
    store = FailoverRunStore(args.failover_parent, args.oss_mirror_parent, EXP_ID, torch.cuda.get_device_name(0))

    sam, n_train, n_frozen = build_joint_medsam(args.weights, args.sam_octa_code, device)
    ckpt = load_trainable_state(sam, args.prev_ckpt, device)
    sam.eval()
    sam_transform = ResizeLongestSide(1024)

    val_rows = read_split_rows(args.dataset_root, "val")
    assert len(val_rows) == 837, f"Expected 837 val images, got {len(val_rows)}"

    prob_dir = store.local_root / "val_probability_maps"
    prob_dir.mkdir(parents=True, exist_ok=True)

    probs_map: dict[str, np.ndarray] = {}
    gt_map: dict[str, np.ndarray] = {}
    infer_times = []
    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    with torch.inference_mode():
        for idx, r in enumerate(val_rows, 1):
            sid = r["sample_id"]
            img, gt = load_rgb_and_mask(args.dataset_root, r)
            gt_map[sid] = gt
            npy_path = prob_dir / f"{sid}.npy"
            if npy_path.is_file():
                p_arr = np.load(npy_path).astype(np.float32)
            else:
                img_t = torch.from_numpy(np.transpose(img, (2, 0, 1)).copy()).unsqueeze(0)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _, probs = joint_medsam_forward_logits(sam, sam_transform, img_t, device)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                infer_times.append((time.perf_counter() - t0) * 1000.0)
                p_arr = probs[0, 0].detach().cpu().numpy().astype(np.float32)
                np.save(npy_path, p_arr.astype(np.float16))
            probs_map[sid] = p_arr
            if idx % 200 == 0 or idx == len(val_rows):
                print(f"[001 VAL INFER] {idx}/{len(val_rows)}", flush=True)

    infer_peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    # 1. Exact reproduction check at thr=0.50
    _, ref_sum = evaluate_prob_dict_fast(probs_map, gt_map, val_rows, t_seg=0.50, t_presence=None, compute_hd95=True, include_bootstrap=True)
    repro_all = ref_sum["all"]["metrics"]["dice"]["patient_macro"]
    repro_pos = ref_sum["gt_positive"]["metrics"]["dice"]["patient_macro"]
    print(f"[001 REPRO CHECK thr=0.50] all_dice={repro_all:.6f} (ref={REF_VAL_ALL_DICE:.6f}) "
          f"| pos_dice={repro_pos:.6f} (ref={REF_VAL_POS_DICE:.6f})", flush=True)

    # 2. Scan 18 single + 35 dual thresholds on validation
    scan = scan_validation_thresholds(probs_map, gt_map, val_rows, compute_hd95_for_single=True)
    for c in scan["single"] + scan["dual"]:
        c["exp_id"] = EXP_ID
        c["epoch"] = int(ckpt.get("epoch", 8))

    # Select best single, best dual, and best overall under pre-registered constraint
    sel_single = select_best_candidate(scan["single"], d_all_ref=repro_all, max_drop=0.015)
    sel_dual = select_best_candidate(scan["dual"], d_all_ref=repro_all, max_drop=0.015)
    sel_overall = select_best_candidate(scan["single"] + scan["dual"], d_all_ref=repro_all, max_drop=0.015)

    # 3. 9-point diagnosis
    diag = run_validation_diagnosis(probs_map, gt_map, val_rows)

    # Save CSVs for single and dual sweeps
    single_flat = [{k: v for k, v in r.items() if k != "per_patient"} for r in scan["single"]]
    write_csv_atomic(store, "val_single_threshold_sweep.csv", single_flat, list(single_flat[0].keys()))
    write_csv_atomic(store, "val_dual_threshold_sweep.csv", scan["dual"], list(scan["dual"][0].keys()))

    config = {
        "exp_id": EXP_ID,
        "source_checkpoint": str(args.prev_ckpt),
        "source_checkpoint_sha256": prev_ckpt_sha,
        "source_epoch": int(ckpt.get("epoch", 8)),
        "base_weights_sha256": weights_sha,
        "splits_sha256": splits_sha,
        "n_val_images": len(val_rows),
        "code_sha256": compute_code_digest([Path(__file__), CODE_DIR / "us_v2_common.py"]),
    }
    store.save_bytes("config.json", (json.dumps(config, indent=2) + "\n").encode("utf-8"))

    summary = {
        "exp_id": EXP_ID,
        "status": "VAL_COMPLETE",
        "reproduction_thr050": {
            "val_all_dice": repro_all,
            "val_pos_dice": repro_pos,
            "ref_val_all_dice": REF_VAL_ALL_DICE,
            "ref_val_pos_dice": REF_VAL_POS_DICE,
            "abs_diff_all": abs(repro_all - REF_VAL_ALL_DICE),
            "abs_diff_pos": abs(repro_pos - REF_VAL_POS_DICE),
            "full_summary_thr050": ref_sum,
        },
        "selection_single": sel_single,
        "selection_dual": sel_dual,
        "selection_overall": sel_overall,
        "diagnosis": diag,
        "infer_peak_memory_gib": round(infer_peak_gib, 3),
        "mean_infer_ms": round(float(np.mean(infer_times)), 2) if infer_times else None,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    store.save_bytes("val_summary.json", (json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    store.save_bytes("run_meta.json", (json.dumps({
        "exp_id": EXP_ID,
        "oss_writable": live_oss["writable"],
        "persistence_status": "LOCAL_COMPLETE_OSS_MIRROR_PENDING" if not live_oss["writable"] else "COMPLETED",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2) + "\n").encode("utf-8"))

    best_c = sel_overall["selected"]
    print(f"DONE {EXP_ID}: best_scheme={best_c['scheme']} T_pres={best_c['t_presence']} T_seg={best_c['t_seg']} "
          f"| val_all={best_c['all_dice']:.4f} val_pos={best_c['pos_dice']:.4f} "
          f"| pos_miss={best_c['pos_empty_rate']:.4f} neg_fp={best_c['neg_fp_rate']:.4f} "
          f"| satisfies={sel_overall['satisfies_constraint']}", flush=True)


if __name__ == "__main__":
    main()
