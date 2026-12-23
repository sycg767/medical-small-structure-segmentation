#!/usr/bin/env python3
"""Stage 1 Prompt-Protocol Baselines for Original Official MedSAM ViT-B:
  - EXP-FAZ-005-MEDSAM-AUTOBOX: Automatic Bounding Box (Method A train-stat center box &
    Method B OCTA(ILM_OPL) adaptive locator; val-selected at thr=0.80; zero test-GT access).
  - EXP-FAZ-006-MEDSAM-ORACLE: Oracle Tight Bounding Box from GT_FAZ (0% primary + 5%/10% aux;
    strictly tagged prompt_mode='oracle', uses_test_gt_for_prompt=True).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from device_utils import print_accelerator_summary
from eval_exp_faz_004_medsam_baseline import (
    EXPECTED_NATIVE_PARAMS,
    evaluate_prob_dict,
    load_native_medsam,
)
from failover_io import FailoverRunStore, atomic_write_file, probe_oss_writable
from train_exp_faz_001 import (
    OFFICIAL_SPLITS,
    compute_code_digest,
    load_case_gt_faz,
    load_case_image_3ch,
    save_failure_overlay,
    write_csv_atomic,
)
from train_exp_faz_002_medsam import medsam_preprocess_1024, verify_medsam_assets

IMG_SIZE = 304


def tight_box_xyxy(mask_bin: np.ndarray) -> tuple[float, float, float, float]:
    """Tight xyxy box with exclusive right/bottom boundary [x1, y1, x2, y2]."""
    ys, xs = np.where(mask_bin > 0)
    if len(xs) == 0:
        raise ValueError("Empty GT mask encountered when computing tight box")
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def expand_and_clip_box(box: tuple[float, float, float, float], margin_frac: float) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    dx, dy = w * margin_frac, h * margin_frac
    return (
        float(max(0.0, x1 - dx)),
        float(max(0.0, y1 - dy)),
        float(min(float(IMG_SIZE), x2 + dx)),
        float(min(float(IMG_SIZE), y2 + dy)),
    )


def box_iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def box_faz_coverage(box: tuple[float, float, float, float], gt_bin: np.ndarray) -> float:
    x1, y1, x2, y2 = int(np.floor(box[0])), int(np.floor(box[1])), int(np.ceil(box[2])), int(np.ceil(box[3]))
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(IMG_SIZE, x2), min(IMG_SIZE, y2)
    total = int(gt_bin.sum())
    if total == 0:
        return 1.0
    inside = int(gt_bin[y1:y2, x1:x2].sum())
    return float(inside / total)


@torch.inference_mode()
def infer_medsam_box_image_only(
    sam: Any,
    img_3ch_u8: np.ndarray,
    box_orig_xyxy: tuple[float, float, float, float],
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """Pure image + box inference for native MedSAM ViT-B (exact EXP-FAZ-002/004 preprocessing)."""
    img_t = torch.from_numpy(img_3ch_u8).unsqueeze(0)
    scale = 1024.0 / float(IMG_SIZE)
    box_1024 = [c * scale for c in box_orig_xyxy]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    x_norm = medsam_preprocess_1024(img_t, device)
    image_features = sam.image_encoder(x_norm)
    boxes = torch.tensor([[box_1024]], device=device, dtype=torch.float32)
    sparse_emb, dense_emb = sam.prompt_encoder(points=None, boxes=boxes, masks=None)
    low_res_masks, _ = sam.mask_decoder(
        image_embeddings=image_features,
        image_pe=sam.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_emb,
        dense_prompt_embeddings=dense_emb,
        multimask_output=False,
    )
    probs = F.interpolate(torch.sigmoid(low_res_masks), size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    arr = probs[0, 0].detach().cpu().numpy().astype(np.float32)
    assert arr.shape == (IMG_SIZE, IMG_SIZE) and np.isfinite(arr).all()
    return arr, elapsed_ms


def compute_train_box_stats(dataset_root: Path) -> dict[str, Any]:
    """Compute FAZ bounding-box prior statistics strictly from the 140 training cases."""
    cxs, cys, ws, hs, areas = [], [], [], [], []
    for cid in OFFICIAL_SPLITS["train"]:
        gt = load_case_gt_faz(dataset_root, cid)
        x1, y1, x2, y2 = tight_box_xyxy(gt)
        w, h = x2 - x1, y2 - y1
        cxs.append(0.5 * (x1 + x2))
        cys.append(0.5 * (y1 + y2))
        ws.append(w)
        hs.append(h)
        areas.append(float(gt.sum()))
    return {
        "n_train": len(cxs),
        "cx_median": float(np.median(cxs)),
        "cy_median": float(np.median(cys)),
        "w_quantiles": {f"P{q}": float(np.percentile(ws, q)) for q in (50, 75, 90, 95)},
        "h_quantiles": {f"P{q}": float(np.percentile(hs, q)) for q in (50, 75, 90, 95)},
        "area_min": float(np.min(areas)),
        "area_median": float(np.median(areas)),
        "area_max": float(np.max(areas)),
    }


def make_fixed_stat_box(stats: dict[str, Any], q_name: str, margin: float) -> tuple[float, float, float, float]:
    cx, cy = stats["cx_median"], stats["cy_median"]
    w, h = stats["w_quantiles"][q_name], stats["h_quantiles"][q_name]
    base = (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)
    return expand_and_clip_box(base, margin)


def locate_adaptive_box_from_image(
    img_3ch_u8: np.ndarray,
    stats: dict[str, Any],
    dark_quantile: float,
    margin: float,
    fallback_box: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float, float], bool]:
    """Method B: Pure image-only OCTA(ILM_OPL) adaptive FAZ box locator.

    Returns (box_xyxy, used_fallback). Never reads any GT.
    """
    ilm = img_3ch_u8[1].astype(np.float32)  # Channel 2 = OCTA(ILM_OPL)
    ilm_norm = (ilm - ilm.min()) / max(float(ilm.max() - ilm.min()), 1e-6)
    blurred = cv2.GaussianBlur(ilm_norm, (7, 7), 1.5)

    cx0, cy0 = stats["cx_median"], stats["cy_median"]
    roi_r = int(0.35 * IMG_SIZE)
    yy, xx = np.ogrid[:IMG_SIZE, :IMG_SIZE]
    central_mask = ((xx - cx0) ** 2 + (yy - cy0) ** 2) <= (roi_r ** 2)

    thr = float(np.quantile(blurred[central_mask], dark_quantile))
    dark = ((blurred <= thr) & central_mask).astype(np.uint8)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, k5)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, k5)

    num_lbl, labels, cc_stats, centroids = cv2.connectedComponentsWithStats(dark, connectivity=8)
    min_a = 0.4 * stats["area_min"]
    max_a = 1.6 * stats["area_max"]

    best_score = float("inf")
    best_box = None
    for idx in range(1, num_lbl):
        area = float(cc_stats[idx, cv2.CC_STAT_AREA])
        if not (min_a <= area <= max_a):
            continue
        x = float(cc_stats[idx, cv2.CC_STAT_LEFT])
        y = float(cc_stats[idx, cv2.CC_STAT_TOP])
        w = float(cc_stats[idx, cv2.CC_STAT_WIDTH])
        h = float(cc_stats[idx, cv2.CC_STAT_HEIGHT])
        aspect = max(w / max(h, 1.0), h / max(w, 1.0))
        if aspect > 2.5:
            continue
        dist = float(np.hypot(centroids[idx][0] - cx0, centroids[idx][1] - cy0))
        fill = area / max(w * h, 1.0)
        score = dist - 15.0 * fill
        if score < best_score:
            best_score = score
            best_box = (x, y, x + w, y + h)

    if best_box is None:
        return fallback_box, True
    return expand_and_clip_box(best_box, margin), False


def run_exp_005_autobox(
    sam: Any, dataset_root: Path, asset_info: dict[str, Any], acc_info: list[dict[str, Any]],
    failover_parent: Path, oss_mirror_parent: Path, device: torch.device,
) -> dict[str, Any]:
    exp_id = "EXP-FAZ-005-MEDSAM-AUTOBOX"
    print(f"\n=== {exp_id}: Original MedSAM with Automatic Bounding Box ===", flush=True)
    live_oss = probe_oss_writable(oss_mirror_parent / exp_id)
    store = FailoverRunStore(failover_parent, oss_mirror_parent, exp_id, torch.cuda.get_device_name(0))

    train_stats = compute_train_box_stats(dataset_root)
    val_cids = OFFICIAL_SPLITS["val"]
    val_imgs = {cid: load_case_image_3ch(dataset_root, cid) for cid in val_cids}

    # Pre-declared candidates: 12 Method A (fixed stat box) + 6 Method B (adaptive image locator)
    candidates: list[dict[str, Any]] = []
    best_fixed_candidate = None
    best_fixed_score = (-1.0, -1.0)

    for q_name in ("P50", "P75", "P90", "P95"):
        for margin in (0.0, 0.10, 0.20):
            box = make_fixed_stat_box(train_stats, q_name, margin)
            probs = {cid: infer_medsam_box_image_only(sam, val_imgs[cid], box, device)[0] for cid in val_cids}
            _, s = evaluate_prob_dict(probs, dataset_root, val_cids, 0.80)
            rec = {
                "name": f"A_fixed_{q_name}_m{int(margin*100)}",
                "method": "A_fixed_stat_box",
                "is_simple_fixed": True,
                "params": {"quantile": q_name, "margin": margin, "fixed_box_xyxy": list(box)},
                "val_dice_080": float(s["dice"]["mean"]),
                "val_iou_080": float(s["iou"]["mean"]),
                "val_hd95_080": s["hd95"]["mean"],
                "val_fallback_count": 0,
            }
            candidates.append(rec)
            sc = (rec["val_dice_080"], rec["val_iou_080"])
            if sc > best_fixed_score:
                best_fixed_score = sc
                best_fixed_candidate = rec

    fallback_box = tuple(best_fixed_candidate["params"]["fixed_box_xyxy"])
    for dq in (0.08, 0.12, 0.16):
        for margin in (0.10, 0.20):
            probs = {}
            fb_cnt = 0
            for cid in val_cids:
                box, used_fb = locate_adaptive_box_from_image(val_imgs[cid], train_stats, dq, margin, fallback_box)
                fb_cnt += int(used_fb)
                probs[cid] = infer_medsam_box_image_only(sam, val_imgs[cid], box, device)[0]
            _, s = evaluate_prob_dict(probs, dataset_root, val_cids, 0.80)
            candidates.append({
                "name": f"B_adaptive_q{int(dq*100):02d}_m{int(margin*100)}",
                "method": "B_adaptive_octa_ilm_opl",
                "is_simple_fixed": False,
                "params": {"dark_quantile": dq, "margin": margin, "fallback_box_xyxy": list(fallback_box)},
                "val_dice_080": float(s["dice"]["mean"]),
                "val_iou_080": float(s["iou"]["mean"]),
                "val_hd95_080": s["hd95"]["mean"],
                "val_fallback_count": fb_cnt,
            })

    # Select strictly by: val_dice_080 desc -> val_iou_080 desc -> prefer simpler fixed box
    candidates_sorted = sorted(
        candidates,
        key=lambda c: (c["val_dice_080"], c["val_iou_080"], int(c["is_simple_fixed"])),
        reverse=True,
    )
    winner = candidates_sorted[0]
    print(f"[005 VAL_WINNER] {winner['name']} | val_dice={winner['val_dice_080']:.4f} val_iou={winner['val_iou_080']:.4f}", flush=True)

    store.save_bytes("val_candidates.json", (json.dumps({"train_stats": train_stats, "winner": winner, "candidates": candidates_sorted}, indent=2) + "\n").encode("utf-8"))
    write_csv_atomic(
        store, "val_candidates.csv",
        [{k: c[k] for k in ("name", "method", "val_dice_080", "val_iou_080", "val_hd95_080", "val_fallback_count")} for c in candidates_sorted],
        ["name", "method", "val_dice_080", "val_iou_080", "val_hd95_080", "val_fallback_count"],
    )

    # Freeze and run ONCE on all 50 test cases (zero test-GT access during box & mask generation)
    test_cids = OFFICIAL_SPLITS["test"]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    probs_test: dict[str, np.ndarray] = {}
    times_ms: list[float] = []
    pred_boxes: dict[str, tuple[float, float, float, float]] = {}
    fallback_count = 0
    for cid in test_cids:
        img_3ch = load_case_image_3ch(dataset_root, cid)
        if winner["method"] == "A_fixed_stat_box":
            box = tuple(winner["params"]["fixed_box_xyxy"])
            used_fb = False
        else:
            box, used_fb = locate_adaptive_box_from_image(
                img_3ch, train_stats, winner["params"]["dark_quantile"], winner["params"]["margin"], fallback_box
            )
        fallback_count += int(used_fb)
        pred_boxes[cid] = box
        arr, ms = infer_medsam_box_image_only(sam, img_3ch, box, device)
        probs_test[cid] = arr
        times_ms.append(ms)

    infer_peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)

    # Save probability maps strictly on server
    pm_dir = store.local_root / "probability_maps"
    pm_dir.mkdir(parents=True, exist_ok=True)
    for cid, arr in probs_test.items():
        tmp = pm_dir / f"{cid}.npy.partial"
        with tmp.open("wb") as f:
            np.save(f, arr); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, pm_dir / f"{cid}.npy")

    # Post-hoc evaluation against test GT (after predictions & boxes are frozen)
    box_ious, faz_covs = [], []
    for cid in test_cids:
        gt = load_case_gt_faz(dataset_root, cid)
        gt_box = tight_box_xyxy(gt)
        box_ious.append(box_iou_xyxy(pred_boxes[cid], gt_box))
        faz_covs.append(box_faz_coverage(pred_boxes[cid], gt))
    loc_fail_count = sum(1 for biou in box_ious if biou < 0.10)

    rows_080, sum_080 = evaluate_prob_dict(probs_test, dataset_root, test_cids, 0.80)
    rows_050, sum_050 = evaluate_prob_dict(probs_test, dataset_root, test_cids, 0.50)

    # Attach box quality columns to per_sample.csv
    for r, biou, fcov in zip(rows_080, box_ious, faz_covs):
        r["box_iou"] = round(biou, 6)
        r["faz_box_coverage"] = round(fcov, 6)

    fields = [
        "case_id", "patient_id", "threshold", "dice", "iou", "precision", "recall", "hd95", "hd95_unit",
        "tp", "fp", "fn", "tn", "gt_positive", "pred_positive", "empty_case", "box_iou", "faz_box_coverage",
    ]
    write_csv_atomic(store, "per_sample.csv", rows_080, fields)
    write_csv_atomic(store, "per_patient.csv", rows_080, fields)
    write_csv_atomic(store, "per_sample_thr050.csv", rows_050, fields[:-2])

    for tag, thr, rlist in [("thr080", 0.80, rows_080), ("thr050", 0.50, rows_050)]:
        pdir = store.local_root / "predictions" / tag
        pdir.mkdir(parents=True, exist_ok=True)
        for cid in test_cids:
            ok, enc = cv2.imencode(".png", (probs_test[cid] > thr).astype(np.uint8) * 255)
            if ok:
                atomic_write_file(pdir / f"{cid}.png", enc.tobytes())
        fdir = store.local_root / "failure_cases" / tag
        fdir.mkdir(parents=True, exist_ok=True)
        for witem in sorted(rlist, key=lambda r: float(r["dice"]))[:5]:
            cid = witem["case_id"]
            save_failure_overlay(dataset_root, cid, (probs_test[cid] > thr).astype(np.uint8),
                                 load_case_gt_faz(dataset_root, cid), float(witem["dice"]), fdir / f"{cid}_overlay.png")

    config = {
        "exp_id": exp_id,
        "exp_name": "Original MedSAM with Automatic Bounding Box",
        "prompt_mode": "auto_box",
        "uses_test_gt_for_prompt": False,
        "uses_train_gt_stats_for_locator": True,
        "model_weights_frozen": True,
        "trainable_params": 0,
        "total_params": EXPECTED_NATIVE_PARAMS,
        "selected_locator": winner,
        "train_box_stats": train_stats,
        "assets": asset_info,
        "code_sha256": compute_code_digest([Path(__file__)]),
    }
    store.save_bytes("config.json", (json.dumps(config, indent=2) + "\n").encode("utf-8"))

    summary = {
        "exp_id": exp_id,
        "prompt_mode": "auto_box",
        "uses_test_gt_for_prompt": False,
        "selected_locator": winner,
        "box_quality_test_50": {
            "box_iou_mean": round(float(np.mean(box_ious)), 6),
            "box_iou_std": round(float(np.std(box_ious, ddof=1)), 6),
            "faz_coverage_mean": round(float(np.mean(faz_covs)), 6),
            "faz_coverage_std": round(float(np.std(faz_covs, ddof=1)), 6),
            "localization_fail_count_iou_lt_010": loc_fail_count,
            "fallback_count": fallback_count,
        },
        "metrics_case_level": sum_080,
        "metrics_thr_0.50_aux": sum_050,
        "inference_time_ms": {
            "mean": round(float(np.mean(times_ms)), 2),
            "std": round(float(np.std(times_ms, ddof=1)), 2),
            "median": round(float(np.median(times_ms)), 2),
        },
        "infer_peak_memory_gib": infer_peak_gib,
        "trainable_params": 0,
        "total_params": EXPECTED_NATIVE_PARAMS,
        "dataset_sha256sums_sha256": asset_info["dataset_sha256sums_sha256"],
        "base_weights_sha256": asset_info["weights_sha256"],
    }
    store.save_bytes("summary.json", (json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    mpath, fman = store.finalize_manifest()
    store.save_bytes("run_meta.json", (json.dumps({
        "exp_id": exp_id, "hostname": socket.gethostname(), "pid": os.getpid(),
        "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "accelerator": acc_info, "live_oss_probe": live_oss,
        "oss_failover_status": fman["oss_failover_status"], "failover_manifest_path": str(mpath), "status": "COMPLETED",
    }, indent=2) + "\n").encode("utf-8"))
    store.finalize_manifest()

    print(
        f"[005 DONE] Auto-Box ({winner['name']}): box_iou={summary['box_quality_test_50']['box_iou_mean']:.4f}, "
        f"cov={summary['box_quality_test_50']['faz_coverage_mean']:.4f}, fb={fallback_count} | "
        f"thr=0.80 Dice={sum_080['dice']['mean']:.4f} IoU={sum_080['iou']['mean']:.4f} HD95={sum_080['hd95']['mean']} | "
        f"thr=0.50 Dice={sum_050['dice']['mean']:.4f}",
        flush=True,
    )
    return summary


def run_exp_006_oracle(
    sam: Any, dataset_root: Path, asset_info: dict[str, Any], acc_info: list[dict[str, Any]],
    failover_parent: Path, oss_mirror_parent: Path, device: torch.device,
) -> dict[str, Any]:
    exp_id = "EXP-FAZ-006-MEDSAM-ORACLE"
    print(f"\n=== {exp_id}: Original MedSAM with Oracle Bounding Box ===", flush=True)
    live_oss = probe_oss_writable(oss_mirror_parent / exp_id)
    store = FailoverRunStore(failover_parent, oss_mirror_parent, exp_id, torch.cuda.get_device_name(0))
    test_cids = OFFICIAL_SPLITS["test"]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    margin_results: dict[str, Any] = {}
    primary_rows_080 = None
    primary_sum_080 = None
    primary_sum_050 = None
    primary_times: list[float] = []

    for margin_pct in (0, 5, 10):
        margin = margin_pct / 100.0
        tag = f"margin_{margin_pct:02d}pct"
        probs_m: dict[str, np.ndarray] = {}
        times_m: list[float] = []
        for cid in test_cids:
            img_3ch = load_case_image_3ch(dataset_root, cid)
            gt = load_case_gt_faz(dataset_root, cid)
            box = expand_and_clip_box(tight_box_xyxy(gt), margin)
            arr, ms = infer_medsam_box_image_only(sam, img_3ch, box, device)
            probs_m[cid] = arr
            times_m.append(ms)

        pm_dir = store.local_root / "probability_maps" / tag
        pm_dir.mkdir(parents=True, exist_ok=True)
        for cid, arr in probs_m.items():
            tmp = pm_dir / f"{cid}.npy.partial"
            with tmp.open("wb") as f:
                np.save(f, arr); f.flush(); os.fsync(f.fileno())
            os.replace(tmp, pm_dir / f"{cid}.npy")

        r080, s080 = evaluate_prob_dict(probs_m, dataset_root, test_cids, 0.80)
        r050, s050 = evaluate_prob_dict(probs_m, dataset_root, test_cids, 0.50)
        margin_results[tag] = {
            "margin_pct": margin_pct,
            "thr_0.80": s080,
            "thr_0.50": s050,
            "inference_time_ms": {
                "mean": round(float(np.mean(times_m)), 2),
                "std": round(float(np.std(times_m, ddof=1)), 2),
                "median": round(float(np.median(times_m)), 2),
            },
        }
        if margin_pct == 0:
            primary_rows_080, primary_sum_080, primary_sum_050, primary_times = r080, s080, s050, times_m
            csv_fields = [
                "case_id", "patient_id", "threshold", "dice", "iou", "precision", "recall", "hd95", "hd95_unit",
                "tp", "fp", "fn", "tn", "gt_positive", "pred_positive", "empty_case",
            ]
            write_csv_atomic(store, "per_sample.csv", r080, csv_fields)
            write_csv_atomic(store, "per_patient.csv", r080, csv_fields)
            write_csv_atomic(store, "per_sample_thr050.csv", r050, csv_fields)
            pdir = store.local_root / "predictions" / "tight_080"
            pdir.mkdir(parents=True, exist_ok=True)
            for cid in test_cids:
                ok, enc = cv2.imencode(".png", (probs_m[cid] > 0.80).astype(np.uint8) * 255)
                if ok:
                    atomic_write_file(pdir / f"{cid}.png", enc.tobytes())
            fdir = store.local_root / "failure_cases" / "tight_080"
            fdir.mkdir(parents=True, exist_ok=True)
            for witem in sorted(r080, key=lambda r: float(r["dice"]))[:5]:
                cid = witem["case_id"]
                save_failure_overlay(dataset_root, cid, (probs_m[cid] > 0.80).astype(np.uint8),
                                     load_case_gt_faz(dataset_root, cid), float(witem["dice"]), fdir / f"{cid}_overlay.png")

        print(
            f"[006 {tag}] thr=0.80 Dice={s080['dice']['mean']:.4f} IoU={s080['iou']['mean']:.4f} HD95={s080['hd95']['mean']} | "
            f"thr=0.50 Dice={s050['dice']['mean']:.4f} IoU={s050['iou']['mean']:.4f}",
            flush=True,
        )

    infer_peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
    config = {
        "exp_id": exp_id,
        "exp_name": "Original MedSAM with Oracle Bounding Box",
        "prompt_mode": "oracle",
        "uses_test_gt_for_prompt": True,
        "primary_margin_pct": 0,
        "aux_margins_pct": [5, 10],
        "trainable_params": 0,
        "total_params": EXPECTED_NATIVE_PARAMS,
        "assets": asset_info,
        "code_sha256": compute_code_digest([Path(__file__)]),
    }
    store.save_bytes("config.json", (json.dumps(config, indent=2) + "\n").encode("utf-8"))

    summary = {
        "exp_id": exp_id,
        "prompt_mode": "oracle",
        "uses_test_gt_for_prompt": True,
        "metrics_case_level": primary_sum_080,
        "metrics_thr_0.50_aux": primary_sum_050,
        "margins": margin_results,
        "inference_time_ms": {
            "mean": round(float(np.mean(primary_times)), 2),
            "std": round(float(np.std(primary_times, ddof=1)), 2),
            "median": round(float(np.median(primary_times)), 2),
        },
        "infer_peak_memory_gib": infer_peak_gib,
        "trainable_params": 0,
        "total_params": EXPECTED_NATIVE_PARAMS,
        "dataset_sha256sums_sha256": asset_info["dataset_sha256sums_sha256"],
        "base_weights_sha256": asset_info["weights_sha256"],
    }
    store.save_bytes("summary.json", (json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    mpath, fman = store.finalize_manifest()
    store.save_bytes("run_meta.json", (json.dumps({
        "exp_id": exp_id, "hostname": socket.gethostname(), "pid": os.getpid(),
        "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "accelerator": acc_info, "live_oss_probe": live_oss,
        "oss_failover_status": fman["oss_failover_status"], "failover_manifest_path": str(mpath), "status": "COMPLETED",
    }, indent=2) + "\n").encode("utf-8"))
    store.finalize_manifest()
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Run EXP-FAZ-005 (Auto-Box) and EXP-FAZ-006 (Oracle Box).")
    p.add_argument("--dataset-root", type=Path, default=Path("/root/cv-work-sam-octa/datasets/OCTA-500/OCTA_3M"))
    p.add_argument("--weights", type=Path, default=Path("/root/cv-work-sam-octa/inputs/medsam_vit_b.pth"))
    p.add_argument("--sam-octa-code", type=Path, default=Path("/root/cv-work-sam-octa/code/SAM-OCTA-extend"))
    p.add_argument("--failover-parent", type=Path, default=Path("/root/cv-work-sam-octa/failover/FAZ_3M"))
    p.add_argument("--oss-mirror-parent", type=Path, default=Path("/workspace/research/cv-work-sam-octa/outputs/FAZ_3M"))
    p.add_argument("--only", choices=["005", "006", "both"], default="both")
    p.add_argument("--preflight-only", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    assert torch.cuda.is_available()
    acc_info = print_accelerator_summary("0")
    asset_info = verify_medsam_assets(args.dataset_root, args.weights)
    sam = load_native_medsam(args.weights, args.sam_octa_code, device)

    if args.preflight_only:
        stats = compute_train_box_stats(args.dataset_root)
        fbox = make_fixed_stat_box(stats, "P90", 0.10)
        img = load_case_image_3ch(args.dataset_root, "10441")
        abox, used_fb = locate_adaptive_box_from_image(img, stats, 0.12, 0.10, fbox)
        p1, ms1 = infer_medsam_box_image_only(sam, img, fbox, device)
        p2, ms2 = infer_medsam_box_image_only(sam, img, abox, device)
        print(f"[PREFLIGHT 005/006 PASS] fixed_box={fbox} ({ms1:.1f}ms), adaptive_box={abox} (fb={used_fb}, {ms2:.1f}ms)", flush=True)
        return

    if args.only in ("005", "both"):
        run_exp_005_autobox(sam, args.dataset_root, asset_info, acc_info, args.failover_parent, args.oss_mirror_parent, device)
    if args.only in ("006", "both"):
        run_exp_006_oracle(sam, args.dataset_root, asset_info, acc_info, args.failover_parent, args.oss_mirror_parent, device)


if __name__ == "__main__":
    main()
