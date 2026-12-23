#!/usr/bin/env python3
"""Shared utilities for Ultrasound Joint-LoRA MedSAM Miss-Detection Optimization (ULTRASOUND_OPT_V2).

Contains:
- Losses: soft Dice, BCE+Dice, Negative Reweighting (0.25x / 0.5x), Recall-Oriented Tversky (alpha=0.3, beta=0.7).
- Controlled 60:40 Positive/Negative patient-balanced stratified sampler with full coverage tracking.
- Canonical v1.3 metrics + image-level & pixel-level specificity + 7-patient breakdown + 2000x Bootstrap.
- Single-threshold (18 values) & Dual-threshold (7x5 grid, top-0.5% image presence score) calibration.
- Pre-registered constrained validation model selection rule.
"""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure

SINGLE_THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 19)]  # 0.05 .. 0.90
DUAL_T_PRESENCE = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75]
DUAL_T_SEG = [0.15, 0.25, 0.35, 0.45, 0.50]

EXPECTED_SPLITS_SHA256 = "c3c5f051950cb0f7c4460a3497f6314b7c38d1cb158675cefabb78b25da25298"
EXPECTED_MEDSAM_SHA256 = "34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74"
EXPECTED_PREV_EP8_SHA256 = "f7cd5cc922ad5e8d94b07d51dc8fa7d64f50448077de5c7f38610231baac6d78"
REF_VAL_ALL_DICE = 0.7513765154546858
REF_VAL_POS_DICE = 0.5086356


def soft_dice_loss(probs: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    inter = (probs * target).sum()
    denom = probs.sum() + target.sum()
    return 1.0 - (2.0 * inter + smooth) / (denom + smooth)


def soft_tversky_loss(
    probs: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 0.3,
    beta: float = 0.7,
    smooth: float = 1.0,
) -> torch.Tensor:
    """Recall-oriented soft Tversky loss: alpha penalizes FP, beta penalizes FN."""
    tp = (probs * target).sum()
    fp = (probs * (1.0 - target)).sum()
    fn = ((1.0 - probs) * target).sum()
    ti = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    return 1.0 - ti


def compute_us_v2_loss(
    mode: str,
    logits: torch.Tensor,
    probs: torch.Tensor,
    target: torch.Tensor,
    is_positive: bool,
    smooth: float = 1.0,
) -> torch.Tensor:
    """Compute exact pre-registered loss for modes: neg_weight, balanced, tversky, combined."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    base_joint = 0.5 * bce + 0.5 * soft_dice_loss(probs, target, smooth=smooth)
    if mode == "balanced":
        return base_joint
    if mode == "neg_weight":
        return base_joint if is_positive else 0.25 * base_joint
    if mode == "tversky":
        if is_positive:
            return 0.5 * bce + 0.5 * soft_tversky_loss(probs, target, alpha=0.3, beta=0.7, smooth=smooth)
        return base_joint
    if mode == "combined":
        if is_positive:
            return 0.5 * bce + 0.5 * soft_tversky_loss(probs, target, alpha=0.3, beta=0.7, smooth=smooth)
        return 0.5 * base_joint
    raise ValueError(f"Unknown loss mode: {mode}")


def build_stratified_epoch_indices(
    rows: list[dict[str, str]],
    epoch: int,
    seed: int = 42,
    pos_ratio: float = 0.60,
    total_samples: int | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Controlled 60:40 Pos/Neg patient-balanced stratified resampling for one epoch.

    - Uses all training samples as candidate pool.
    - Fixed epoch budget (default len(rows) = 3908).
    - Guarantees every positive and negative sample is covered systematically across epochs
      while balancing across patients so no single patient dominates.
    """
    n_total = total_samples if total_samples is not None else len(rows)
    n_pos_target = int(round(n_total * pos_ratio))
    n_neg_target = n_total - n_pos_target

    pos_by_pat: dict[str, list[int]] = defaultdict(list)
    neg_by_pat: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        if r.get("has_foreground") == "1":
            pos_by_pat[r["patient_id"]].append(idx)
        else:
            neg_by_pat[r["patient_id"]].append(idx)

    rng = np.random.default_rng(seed + 1009 * epoch)

    def _draw_balanced(by_pat: dict[str, list[int]], target_k: int) -> list[int]:
        all_pool = [i for lst in by_pat.values() for i in lst]
        n_pool = len(all_pool)
        if target_k >= n_pool:
            # First include every sample in pool once (guarantees 100% coverage in every epoch!)
            chosen = list(all_pool)
            rem = target_k - n_pool
            # Fill remainder with patient-balanced weights (inverse patient size) so no patient dominates
            pats = sorted(by_pat.keys())
            per_pat_pool = {p: list(by_pat[p]) for p in pats}
            for p in pats:
                rng.shuffle(per_pat_pool[p])
            pat_order = list(pats)
            rng.shuffle(pat_order)
            ptr = {p: 0 for p in pats}
            for step in range(rem):
                p = pat_order[step % len(pat_order)]
                lst = per_pat_pool[p]
                chosen.append(lst[ptr[p] % len(lst)])
                ptr[p] += 1
            return chosen
        else:
            # Subsample without replacement, stratified across patients, cycling by epoch offset
            pats = sorted(by_pat.keys())
            chosen = []
            # Allocate quota proportionally with mild smoothing toward uniform patient balance
            counts = np.array([len(by_pat[p]) for p in pats], dtype=np.float64)
            # Blend 50% proportional + 50% uniform so every patient contributes fairly without exceeding its pool
            raw_w = 0.5 * (counts / counts.sum()) + 0.5 * (1.0 / len(pats))
            quotas = np.floor(raw_w * target_k).astype(int)
            quotas = np.minimum(quotas, counts.astype(int))
            rem = target_k - int(quotas.sum())
            order = rng.permutation(len(pats))
            for idx_p in order:
                if rem <= 0:
                    break
                cap = int(counts[idx_p]) - int(quotas[idx_p])
                if cap > 0:
                    add = min(cap, 1)
                    quotas[idx_p] += add
                    rem -= add
            # If still remaining, fill sequentially
            while rem > 0:
                for idx_p in range(len(pats)):
                    if rem <= 0:
                        break
                    if quotas[idx_p] < counts[idx_p]:
                        quotas[idx_p] += 1
                        rem -= 1
            for p, q in zip(pats, quotas):
                lst = list(by_pat[p])
                # Deterministic epoch-shifted rotation so across epochs all samples get covered
                rng_p = np.random.default_rng(seed + hash(p) % 100000)
                perm = rng_p.permutation(len(lst))
                rotated = [lst[i] for i in perm]
                offset = ((epoch - 1) * int(q)) % len(rotated)
                for j in range(int(q)):
                    chosen.append(rotated[(offset + j) % len(rotated)])
            return chosen

    pos_indices = _draw_balanced(pos_by_pat, n_pos_target)
    neg_indices = _draw_balanced(neg_by_pat, n_neg_target)
    combined = pos_indices + neg_indices
    rng.shuffle(combined)

    cnt = Counter(combined)
    pat_counts = Counter(rows[i]["patient_id"] for i in combined)
    stats = {
        "epoch": epoch,
        "total_drawn": len(combined),
        "n_pos_drawn": len(pos_indices),
        "n_neg_drawn": len(neg_indices),
        "actual_pos_ratio": round(len(pos_indices) / len(combined), 6),
        "unique_samples": len(cnt),
        "unique_coverage_ratio": round(len(cnt) / len(rows), 6),
        "max_repeat_count": max(cnt.values()),
        "n_patients_covered": len(pat_counts),
        "max_patient_share": round(max(pat_counts.values()) / len(combined), 6),
    }
    return combined, stats


def image_presence_score(prob: np.ndarray, top_frac: float = 0.005) -> float:
    """Mean of top `top_frac` (default 0.5%) foreground probability pixels."""
    flat = prob.ravel()
    k = max(1, int(math.ceil(flat.size * top_frac)))
    if k >= flat.size:
        return float(flat.mean())
    top_vals = np.partition(flat, flat.size - k)[-k:]
    return float(top_vals.mean())


def prob_to_mask(prob: np.ndarray, t_seg: float, t_presence: float | None = None, top_frac: float = 0.005) -> np.ndarray:
    if t_presence is not None:
        if image_presence_score(prob, top_frac=top_frac) < t_presence:
            return np.zeros(prob.shape, dtype=np.uint8)
    return (prob > t_seg).astype(np.uint8)


def _hd95(p: np.ndarray, g: np.ndarray) -> float:
    st = generate_binary_structure(2, 1)
    p_e = p & ~binary_erosion(p, structure=st, border_value=0)
    g_e = g & ~binary_erosion(g, structure=st, border_value=0)
    d_pg = distance_transform_edt(~g_e)[p_e]
    d_gp = distance_transform_edt(~p_e)[g_e]
    return float(max(np.percentile(d_pg, 95, method="linear"), np.percentile(d_gp, 95, method="linear")))


def evaluate_canonical(pred: np.ndarray, gt: np.ndarray, compute_hd95: bool = True) -> dict[str, Any]:
    p, g = pred.astype(bool), gt.astype(bool)
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & ~g))
    fn = int(np.count_nonzero(~p & g))
    tn = int(p.size - tp - fp - fn)
    gp, pp = tp + fn > 0, tp + fp > 0
    both = gp and pp
    case = "both_nonempty" if both else "gt_only" if gp else "pred_only" if pp else "both_empty"
    pix_spec = (tn / (tn + fp)) if (tn + fp) > 0 else None
    return {
        "dice": 2 * tp / (2 * tp + fp + fn) if (gp or pp) else 1.0,
        "iou": tp / (tp + fp + fn) if (gp or pp) else 1.0,
        "precision": tp / (tp + fp) if pp else None,
        "recall": tp / (tp + fn) if gp else None,
        "hd95": (_hd95(p, g) if (both and compute_hd95) else None),
        "hd95_unit": "px",
        "pixel_specificity": pix_spec,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "gt_positive": gp, "pred_positive": pp, "empty_case": case,
        "pred_area": int(tp + fp), "gt_area": int(tp + fn),
    }


def summarize_full(rows: list[dict[str, Any]], seed: int = 42, n_boot: int = 2000, include_bootstrap: bool = True) -> dict[str, Any]:
    """Complete v1.3 summary including All, GT-Positive, GT-Negative, image & pixel specificity, and per-patient breakdown."""
    def _group(sub: list[dict[str, Any]]) -> dict[str, Any]:
        counts = Counter(r["empty_case"] for r in sub)
        patients = sorted({r["patient_id"] for r in sub})
        out: dict[str, Any] = {
            "n_images": len(sub),
            "n_patients": len(patients),
            "n_gt_positive_images": sum(1 for r in sub if r["gt_positive"]),
            "n_gt_negative_images": sum(1 for r in sub if not r["gt_positive"]),
            "n_complete_misses": counts["gt_only"],
            "n_negative_false_positives": counts["pred_only"],
            "n_true_negatives_image": counts["both_empty"],
            "n_zero_overlap_positive": sum(1 for r in sub if r["gt_positive"] and r["tp"] == 0),
            "empty_cases": {k: counts[k] for k in ("both_empty", "gt_only", "pred_only", "both_nonempty")},
            "metrics": {},
        }
        rng = np.random.default_rng(seed)
        for key in ("dice", "iou", "precision", "recall", "hd95", "pixel_specificity"):
            by_p = defaultdict(list)
            vals = []
            for r in sub:
                v = r.get(key)
                if v is not None:
                    by_p[r["patient_id"]].append(float(v))
                    vals.append(float(v))
            if by_p:
                p_means = np.array([float(np.mean(by_p[p])) for p in sorted(by_p)], dtype=np.float64)
                n_p = len(p_means)
                lo = hi = None
                if include_bootstrap:
                    boot = np.array([p_means[rng.integers(0, n_p, size=n_p)].mean() for _ in range(n_boot)], dtype=np.float64)
                    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
                out["metrics"][key] = {
                    "patient_macro": float(p_means.mean()),
                    "patient_std": float(p_means.std(ddof=1)) if n_p > 1 else 0.0,
                    "ci95_lo": lo,
                    "ci95_hi": hi,
                    "image_macro": float(np.mean(vals)),
                    "n_valid_images": len(vals),
                    "n_valid_patients": n_p,
                    "valid_image_fraction": len(vals) / len(sub) if sub else None,
                }
            else:
                out["metrics"][key] = {
                    "patient_macro": None, "patient_std": None, "ci95_lo": None, "ci95_hi": None,
                    "image_macro": None, "n_valid_images": 0, "n_valid_patients": 0, "valid_image_fraction": 0.0,
                }
        return out

    all_s = _group(rows)
    pos_rows = [r for r in rows if r["gt_positive"]]
    neg_rows = [r for r in rows if not r["gt_positive"]]
    pos_s = _group(pos_rows)
    neg_s = _group(neg_rows)

    n_pos = len(pos_rows)
    n_neg = len(neg_rows)
    pos_empty = sum(1 for r in pos_rows if not r["pred_positive"])
    pos_zero_ov = sum(1 for r in pos_rows if r["tp"] == 0)
    neg_fp = sum(1 for r in neg_rows if r["pred_positive"])
    neg_tn = sum(1 for r in neg_rows if not r["pred_positive"])

    rates = {
        "pos_empty_count": pos_empty,
        "pos_total": n_pos,
        "pos_empty_rate": (pos_empty / n_pos) if n_pos > 0 else None,
        "pos_zero_overlap_count": pos_zero_ov,
        "pos_zero_overlap_rate": (pos_zero_ov / n_pos) if n_pos > 0 else None,
        "neg_tn_count": neg_tn,
        "neg_fp_count": neg_fp,
        "neg_total": n_neg,
        "neg_fp_rate": (neg_fp / n_neg) if n_neg > 0 else None,
        "image_level_specificity": (neg_tn / n_neg) if n_neg > 0 else None,
        "pixel_level_specificity_all": all_s["metrics"]["pixel_specificity"]["patient_macro"],
        "pixel_level_specificity_neg": neg_s["metrics"]["pixel_specificity"]["patient_macro"],
    }

    # Per-patient breakdown
    by_pat = defaultdict(list)
    for r in rows:
        by_pat[r["patient_id"]].append(r)
    per_patient = []
    for pid in sorted(by_pat.keys(), key=lambda x: (int(x) if x.isdigit() else 999999, x)):
        grp = by_pat[pid]
        p_pos = [r for r in grp if r["gt_positive"]]
        p_neg = [r for r in grp if not r["gt_positive"]]
        per_patient.append({
            "patient_id": pid,
            "n_images": len(grp),
            "n_positive": len(p_pos),
            "n_negative": len(p_neg),
            "all_dice": float(np.mean([r["dice"] for r in grp])),
            "pos_dice": float(np.mean([r["dice"] for r in p_pos])) if p_pos else None,
            "recall": float(np.mean([r["recall"] for r in p_pos if r["recall"] is not None])) if p_pos else None,
            "pos_misses": sum(1 for r in p_pos if not r["pred_positive"]),
            "neg_false_positives": sum(1 for r in p_neg if r["pred_positive"]),
        })

    return {
        "hd95_unit": "px",
        "all": all_s,
        "gt_positive": pos_s,
        "gt_negative": neg_s,
        "rates": rates,
        "per_patient": per_patient,
    }


def evaluate_prob_dict_fast(
    probs_map: dict[str, np.ndarray],
    gt_map: dict[str, np.ndarray],
    rows_meta: list[dict[str, str]],
    t_seg: float,
    t_presence: float | None = None,
    compute_hd95: bool = False,
    include_bootstrap: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    recs = []
    for r in rows_meta:
        sid = r["sample_id"]
        pred = prob_to_mask(probs_map[sid], t_seg=t_seg, t_presence=t_presence)
        m = evaluate_canonical(pred, gt_map[sid], compute_hd95=compute_hd95)
        recs.append({"sample_id": sid, "patient_id": r["patient_id"], "status": "ok", **m})
    return recs, summarize_full(recs, seed=42, n_boot=2000, include_bootstrap=include_bootstrap)


def scan_validation_thresholds(
    probs_map: dict[str, np.ndarray],
    gt_map: dict[str, np.ndarray],
    rows_meta: list[dict[str, str]],
    compute_hd95_for_single: bool = False,
) -> dict[str, Any]:
    """Scan 18 single thresholds + 35 dual thresholds on validation probability maps."""
    # Precompute image presence scores once
    scores = {r["sample_id"]: image_presence_score(probs_map[r["sample_id"]], 0.005) for r in rows_meta}

    single_results = []
    for thr in SINGLE_THRESHOLDS:
        _, s = evaluate_prob_dict_fast(
            probs_map, gt_map, rows_meta, t_seg=thr, t_presence=None,
            compute_hd95=compute_hd95_for_single, include_bootstrap=False,
        )
        single_results.append({
            "scheme": "single",
            "t_presence": None,
            "t_seg": thr,
            "all_dice": s["all"]["metrics"]["dice"]["patient_macro"],
            "pos_dice": s["gt_positive"]["metrics"]["dice"]["patient_macro"],
            "all_iou": s["all"]["metrics"]["iou"]["patient_macro"],
            "pos_iou": s["gt_positive"]["metrics"]["iou"]["patient_macro"],
            "precision": s["all"]["metrics"]["precision"]["patient_macro"],
            "recall": s["all"]["metrics"]["recall"]["patient_macro"],
            "hd95": s["all"]["metrics"]["hd95"]["patient_macro"],
            "pos_empty_rate": s["rates"]["pos_empty_rate"],
            "pos_zero_overlap_rate": s["rates"]["pos_zero_overlap_rate"],
            "neg_fp_rate": s["rates"]["neg_fp_rate"],
            "per_patient": s["per_patient"],
        })

    dual_results = []
    # Pre-threshold masks for each T_seg to make 7x5 grid super fast
    masks_by_tseg = {ts: {r["sample_id"]: (probs_map[r["sample_id"]] > ts).astype(np.uint8) for r in rows_meta} for ts in DUAL_T_SEG}
    zero_cache = {r["sample_id"]: np.zeros_like(gt_map[r["sample_id"]], dtype=np.uint8) for r in rows_meta}
    for tp in DUAL_T_PRESENCE:
        for ts in DUAL_T_SEG:
            recs = []
            for r in rows_meta:
                sid = r["sample_id"]
                pred = zero_cache[sid] if scores[sid] < tp else masks_by_tseg[ts][sid]
                m = evaluate_canonical(pred, gt_map[sid], compute_hd95=False)
                recs.append({"sample_id": sid, "patient_id": r["patient_id"], "status": "ok", **m})
            s = summarize_full(recs, include_bootstrap=False)
            dual_results.append({
                "scheme": "dual",
                "t_presence": tp,
                "t_seg": ts,
                "all_dice": s["all"]["metrics"]["dice"]["patient_macro"],
                "pos_dice": s["gt_positive"]["metrics"]["dice"]["patient_macro"],
                "all_iou": s["all"]["metrics"]["iou"]["patient_macro"],
                "pos_iou": s["gt_positive"]["metrics"]["iou"]["patient_macro"],
                "precision": s["all"]["metrics"]["precision"]["patient_macro"],
                "recall": s["all"]["metrics"]["recall"]["patient_macro"],
                "hd95": None,
                "pos_empty_rate": s["rates"]["pos_empty_rate"],
                "pos_zero_overlap_rate": s["rates"]["pos_zero_overlap_rate"],
                "neg_fp_rate": s["rates"]["neg_fp_rate"],
            })

    return {"single": single_results, "dual": dual_results}


def select_best_candidate(
    candidates: list[dict[str, Any]],
    d_all_ref: float,
    max_drop: float = 0.015,
) -> dict[str, Any]:
    """Pre-registered constrained multi-objective validation selection rule (Section 9.2).

    Constraint: D_all >= D_all_ref - 0.015.
    Priority:
      1. Max val Positive Dice
      2. Max val All Dice
      3. Min Positive Empty Rate
      4. Min Negative FP Rate
      5. Earlier epoch
      6. Simpler threshold scheme (single before dual) & closer to 0.50
    If no candidate satisfies the constraint, marks `satisfies_constraint=False` and returns
    the candidate with highest val All Dice (without relaxing the constraint).
    """
    min_all = d_all_ref - max_drop
    feasible = [c for c in candidates if c["all_dice"] >= min_all]

    def _rank_key(c: dict[str, Any]):
        is_dual = 1 if c.get("scheme") == "dual" else 0
        dist_050 = abs(float(c.get("t_seg", 0.50)) - 0.50)
        return (
            round(float(c["pos_dice"]), 6),
            round(float(c["all_dice"]), 6),
            -round(float(c["pos_empty_rate"]), 6),
            -round(float(c["neg_fp_rate"]), 6),
            -int(c.get("epoch", 0)),
            -is_dual,
            -round(dist_050, 4),
        )

    if feasible:
        best = max(feasible, key=_rank_key)
        return {
            "satisfies_constraint": True,
            "constraint_min_all_dice": min_all,
            "n_total_candidates": len(candidates),
            "n_feasible_candidates": len(feasible),
            "selected": best,
        }
    fallback = max(candidates, key=lambda c: (round(float(c["all_dice"]), 6), round(float(c["pos_dice"]), 6), -int(c.get("epoch", 0))))
    return {
        "satisfies_constraint": False,
        "constraint_min_all_dice": min_all,
        "n_total_candidates": len(candidates),
        "n_feasible_candidates": 0,
        "selected": fallback,
    }
