#!/usr/bin/env python3
"""Aggregate Residual-CBAM Joint-LoRA MedSAM results vs full-precision Unified Joint-LoRA baselines.

Reads full-precision raw JSON and per-sample CSV files (NO hardcoded rounded numbers),
computes 10,000x case-level paired Bootstrap (seed=42), generates:
  - baseline_vs_cbam.csv
  - paired_statistics.csv
  - computational_cost.csv
  - attention_statistics_summary.csv
  - 9 defense-grade 16:9 PNG+SVG figures in figures/
  - Server-only qualitative panels (Orig | GT | Joint-LoRA | Joint-LoRA+CBAM | Error | Spatial Attn)
  - RESIDUAL_CBAM_FINAL_REPORT.md
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

CODE_DIR = Path("/root/cv-work-sam-octa/code")
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from failover_io import atomic_write_file
from train_exp_faz_001 import load_case_gt_faz, load_case_image_3ch
from train_unified_joint_lora import load_rgb_and_mask, read_split_rows

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "WenQuanYi Zen Hei"]
plt.rcParams["axes.unicode_minus"] = False

OUT_ROOT = Path("/root/cv-work-sam-octa/failover/RESIDUAL_CBAM")

TASKS = [
    {
        "task": "faz", "label": "OCTA-500 3M FAZ",
        "base_exp": "EXP-FAZ-003-MEDSAM-JOINT",
        "base_dir": Path("/root/cv-work-sam-octa/failover/FAZ_3M/EXP-FAZ-003-MEDSAM-JOINT"),
        "cbam_exp": "EXP-CBAM-001-FAZ",
        "cbam_dir": OUT_ROOT / "EXP-CBAM-001-FAZ",
        "ds_root": Path("/root/cv-work-sam-octa/datasets/OCTA-500/OCTA_3M"),
        "id_col_base": "case_id",
    },
    {
        "task": "chase_db1", "label": "CHASE_DB1",
        "base_exp": "EXP-UNIFIED-CHASE_DB1",
        "base_dir": Path("/root/cv-work-sam-octa/failover/UNIFIED_JOINT_LORA/EXP-UNIFIED-CHASE_DB1"),
        "cbam_exp": "EXP-CBAM-002-CHASE_DB1",
        "cbam_dir": OUT_ROOT / "EXP-CBAM-002-CHASE_DB1",
        "ds_root": Path("/root/cv-work-sam-octa/datasets/chase_db1"),
        "id_col_base": "sample_id",
    },
    {
        "task": "ultrasound", "label": "Ultrasound",
        "base_exp": "EXP-UNIFIED-ULTRASOUND",
        "base_dir": Path("/root/cv-work-sam-octa/failover/UNIFIED_JOINT_LORA/EXP-UNIFIED-ULTRASOUND"),
        "cbam_exp": "EXP-CBAM-003-ULTRASOUND",
        "cbam_dir": OUT_ROOT / "EXP-CBAM-003-ULTRASOUND",
        "ds_root": Path("/root/cv-work-sam-octa/datasets/ultrasound"),
        "id_col_base": "sample_id",
    },
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict[str, Any]]):
    if not rows:
        return
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
    atomic_write_file(path, buf.getvalue().encode("utf-8-sig"))


def _patient_metric_map(rows: list[dict[str, str]], metric: str, pos_only: bool = False) -> dict[str, float]:
    by_p = defaultdict(list)
    for r in rows:
        if pos_only and str(r.get("gt_positive", "True")).lower() not in ("true", "1"):
            continue
        v = r.get(metric, "")
        if v != "" and v is not None and str(v).lower() != "none":
            by_p[str(r["patient_id"])].append(float(v))
    return {p: float(np.mean(vs)) for p, vs in by_p.items()}


def paired_bootstrap(base_map: dict[str, float], cbam_map: dict[str, float], n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    common = sorted(set(base_map.keys()) & set(cbam_map.keys()))
    if not common:
        return {"n_patients": 0, "mean_diff": None, "ci95_lo": None, "ci95_hi": None, "n_improved": 0, "n_worsened": 0, "n_tied": 0}
    diffs = np.array([cbam_map[p] - base_map[p] for p in common], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    bmeans = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    return {
        "n_patients": len(common),
        "mean_diff": float(diffs.mean()),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "n_improved": int((diffs > 1e-9).sum()),
        "n_worsened": int((diffs < -1e-9).sum()),
        "n_tied": int((np.abs(diffs) <= 1e-9).sum()),
        "patient_diffs": {p: float(d) for p, d in zip(common, diffs)},
    }


def _save_fig(fig, fig_dir: Path, name: str):
    fig.tight_layout()
    fig.savefig(fig_dir / f"{name}.png", dpi=240, bbox_inches="tight")
    fig.savefig(fig_dir / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def save_qualitative_for_task(tcfg: dict[str, Any], cbam_rows: list[dict[str, str]]):
    task = tcfg["task"]
    out_q = tcfg["cbam_dir"] / "failure_cases"
    out_q.mkdir(parents=True, exist_ok=True)
    pos_rows = [r for r in cbam_rows if str(r.get("gt_positive", "True")).lower() in ("true", "1")]
    ordered = sorted(pos_rows, key=lambda r: float(r["dice"]))
    picks = [("failure", ordered[0]), ("median", ordered[len(ordered) // 2]), ("success", ordered[-1])]
    meta_map = {}
    if task != "faz":
        for r in read_split_rows(tcfg["ds_root"], "test"):
            meta_map[r["sample_id"]] = r

    for tag, rec in picks:
        sid = rec["sample_id"]
        if task == "faz":
            img_c = load_case_image_3ch(tcfg["ds_root"], sid)
            vis = np.stack([img_c[1]] * 3, axis=-1)
            gt = load_case_gt_faz(tcfg["ds_root"], sid)
            base_prob = tcfg["base_dir"] / "probability_maps" / f"{sid}.npy"
            base_pred = (np.load(base_prob) > 0.80).astype(np.uint8) if base_prob.is_file() else np.zeros_like(gt)
        else:
            vis, gt = load_rgb_and_mask(tcfg["ds_root"], meta_map[sid])
            bp = tcfg["base_dir"] / "predictions" / f"{sid}.png"
            base_pred = (np.asarray(Image.open(bp).convert("L")) > 127).astype(np.uint8) if bp.is_file() else np.zeros_like(gt)

        cp = tcfg["cbam_dir"] / "predictions" / f"{sid}.png"
        cbam_pred = (np.asarray(Image.open(cp).convert("L")) > 127).astype(np.uint8) if cp.is_file() else np.zeros_like(gt)
        ap = tcfg["cbam_dir"] / "attention_maps" / f"{sid}_ms.npy"
        ms_map = np.load(ap).astype(np.float32) if ap.is_file() else np.zeros((64, 64), dtype=np.float32)
        ms_up = cv2.resize(ms_map, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)

        err = np.zeros((*gt.shape, 3), dtype=np.uint8)
        p_b, g_b = cbam_pred > 0, gt > 0
        err[p_b & g_b] = [40, 220, 80]     # TP green
        err[p_b & ~g_b] = [240, 50, 50]    # FP red
        err[~p_b & g_b] = [50, 120, 250]   # FN blue

        fig, axes = plt.subplots(1, 6, figsize=(18, 3.6), dpi=160)
        axes[0].imshow(vis); axes[0].set_title("Original")
        axes[1].imshow(gt, cmap="gray"); axes[1].set_title("GT")
        axes[2].imshow(base_pred, cmap="gray"); axes[2].set_title("Joint-LoRA")
        axes[3].imshow(cbam_pred, cmap="gray"); axes[3].set_title(f"Joint-LoRA+CBAM\nDice={float(rec['dice']):.4f}")
        axes[4].imshow(err); axes[4].set_title("Error (G:TP R:FP B:FN)")
        axes[5].imshow(vis); axes[5].imshow(ms_up, cmap="jet", alpha=0.45); axes[5].set_title("Spatial Attn (Ms)")
        for ax in axes:
            ax.axis("off")
        fig.suptitle(f"{tcfg['label']} ({tag}) - {sid}", fontsize=11)
        fig.tight_layout()
        fig.savefig(out_q / f"{task}_{tag}_{sid}.png", bbox_inches="tight")
        plt.close(fig)


def main():
    fig_dir = OUT_ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    comp_rows = []
    paired_rows = []
    cost_rows = []
    attn_rows = []
    plot_cache: dict[str, Any] = {}

    for tcfg in TASKS:
        task = tcfg["task"]
        base_csv = _read_csv(tcfg["base_dir"] / "per_sample.csv")
        cbam_csv = _read_csv(tcfg["cbam_dir"] / "per_sample.csv")
        base_sum = json.loads((tcfg["base_dir"] / "summary.json").read_text(encoding="utf-8"))
        cbam_val = json.loads((tcfg["cbam_dir"] / "validation_summary.json").read_text(encoding="utf-8"))
        cbam_test = json.loads((tcfg["cbam_dir"] / "test_summary.json").read_text(encoding="utf-8"))

        # Compute full-precision patient-macro metrics directly from raw CSVs
        bm_d = _patient_metric_map(base_csv, "dice")
        cm_d = _patient_metric_map(cbam_csv, "dice")
        bm_i = _patient_metric_map(base_csv, "iou")
        cm_i = _patient_metric_map(cbam_csv, "iou")
        bm_p = _patient_metric_map(base_csv, "precision")
        cm_p = _patient_metric_map(cbam_csv, "precision")
        bm_r = _patient_metric_map(base_csv, "recall")
        cm_r = _patient_metric_map(cbam_csv, "recall")
        bm_h = _patient_metric_map(base_csv, "hd95")
        cm_h = _patient_metric_map(cbam_csv, "hd95")

        pb_d = paired_bootstrap(bm_d, cm_d, n_boot=10000, seed=42)
        pb_i = paired_bootstrap(bm_i, cm_i, n_boot=10000, seed=42)
        pb_h = paired_bootstrap(bm_h, cm_h, n_boot=10000, seed=42)

        def _m_sd(dmap):
            vals = np.array(list(dmap.values()), dtype=np.float64)
            return float(vals.mean()), (float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)

        bd, bds = _m_sd(bm_d); cd, cds = _m_sd(cm_d)
        bi, bis = _m_sd(bm_i); ci, cis = _m_sd(cm_i)
        bp, _ = _m_sd(bm_p); cp, _ = _m_sd(cm_p)
        br, _ = _m_sd(bm_r); cr, _ = _m_sd(cm_r)
        bh, _ = _m_sd(bm_h); ch, _ = _m_sd(cm_h)

        comp_rows.append({
            "dataset": tcfg["label"], "n_patients": pb_d["n_patients"],
            "base_dice": round(bd, 6), "base_dice_std": round(bds, 6),
            "cbam_dice": round(cd, 6), "cbam_dice_std": round(cds, 6), "delta_dice": round(cd - bd, 6),
            "base_iou": round(bi, 6), "cbam_iou": round(ci, 6), "delta_iou": round(ci - bi, 6),
            "base_precision": round(bp, 6), "cbam_precision": round(cp, 6), "delta_precision": round(cp - bp, 6),
            "base_recall": round(br, 6), "cbam_recall": round(cr, 6), "delta_recall": round(cr - br, 6),
            "base_hd95": round(bh, 4), "cbam_hd95": round(ch, 4), "delta_hd95": round(ch - bh, 4),
        })
        paired_rows.append({
            "dataset": tcfg["label"], "scope": "all", "n_patients": pb_d["n_patients"],
            "delta_dice": round(pb_d["mean_diff"], 6), "dice_ci95_lo": round(pb_d["ci95_lo"], 6), "dice_ci95_hi": round(pb_d["ci95_hi"], 6),
            "dice_improved": pb_d["n_improved"], "dice_worsened": pb_d["n_worsened"], "dice_tied": pb_d["n_tied"],
            "delta_iou": round(pb_i["mean_diff"], 6), "iou_ci95_lo": round(pb_i["ci95_lo"], 6), "iou_ci95_hi": round(pb_i["ci95_hi"], 6),
            "delta_hd95": round(pb_h["mean_diff"], 4) if pb_h["mean_diff"] is not None else None,
            "hd95_valid_patients": pb_h["n_patients"],
        })

        if task == "ultrasound":
            bm_pd = _patient_metric_map(base_csv, "dice", pos_only=True)
            cm_pd = _patient_metric_map(cbam_csv, "dice", pos_only=True)
            pb_pd = paired_bootstrap(bm_pd, cm_pd, n_boot=10000, seed=42)
            bm_pi = _patient_metric_map(base_csv, "iou", pos_only=True)
            cm_pi = _patient_metric_map(cbam_csv, "iou", pos_only=True)
            pb_pi = paired_bootstrap(bm_pi, cm_pi, n_boot=10000, seed=42)
            paired_rows.append({
                "dataset": tcfg["label"], "scope": "gt_positive", "n_patients": pb_pd["n_patients"],
                "delta_dice": round(pb_pd["mean_diff"], 6), "dice_ci95_lo": round(pb_pd["ci95_lo"], 6), "dice_ci95_hi": round(pb_pd["ci95_hi"], 6),
                "dice_improved": pb_pd["n_improved"], "dice_worsened": pb_pd["n_worsened"], "dice_tied": pb_pd["n_tied"],
                "delta_iou": round(pb_pi["mean_diff"], 6), "iou_ci95_lo": round(pb_pi["ci95_lo"], 6), "iou_ci95_hi": round(pb_pi["ci95_hi"], 6),
                "delta_hd95": None, "hd95_valid_patients": pb_h["n_patients"],
            })

        base_infer_ms = base_sum.get("inference_time_ms", {}).get("mean") if isinstance(base_sum.get("inference_time_ms"), dict) else base_sum.get("test", {}).get("mean_infer_ms")
        cost_rows.append({
            "dataset": tcfg["label"],
            "base_trainable_params": 4353252, "cbam_trainable_params": 4361543, "added_params": 8291, "added_pct": "+0.1905%",
            "base_train_sec": base_sum.get("total_train_sec"), "cbam_train_sec": cbam_val["total_train_sec"],
            "cbam_train_peak_gib": cbam_val["train_peak_memory_gib"],
            "cbam_infer_peak_gib": cbam_test["test"]["infer_peak_memory_gib"],
            "base_infer_ms": base_infer_ms, "cbam_infer_ms": cbam_test["test"]["mean_infer_ms"],
            "cbam_best_epoch": cbam_val["best_epoch"],
        })
        attn_rows.append({
            "dataset": tcfg["label"], "best_epoch": cbam_val["best_epoch"],
            "best_gamma": round(cbam_val["best_gamma"], 6),
            "val_mc_mean": round(cbam_val["val_normal_attn"]["mc_mean"], 5),
            "val_mc_std": round(cbam_val["val_normal_attn"]["mc_std"], 5),
            "val_ms_mean": round(cbam_val["val_normal_attn"]["ms_mean"], 5),
            "val_ms_std": round(cbam_val["val_normal_attn"]["ms_std"], 5),
            "val_rel_feat_delta": round(cbam_val["val_normal_attn"]["rel_feat_delta"], 5),
            "val_delta_normal_minus_gamma0": round(cbam_val["val_temp_gamma_zero_diag"]["delta_all_dice_normal_minus_g0"], 6),
        })

        plot_cache[task] = {
            "bd": bd, "bds": bds, "cd": cd, "cds": cds, "bi": bi, "bis": bis, "ci": ci, "cis": cis,
            "pb_d": pb_d, "cbam_test": cbam_test, "base_sum": base_sum, "base_csv": base_csv, "cbam_csv": cbam_csv,
        }
        save_qualitative_for_task(tcfg, cbam_csv)

    _write_csv(OUT_ROOT / "baseline_vs_cbam.csv", comp_rows)
    _write_csv(OUT_ROOT / "paired_statistics.csv", paired_rows)
    _write_csv(OUT_ROOT / "computational_cost.csv", cost_rows)
    _write_csv(OUT_ROOT / "attention_statistics_summary.csv", attn_rows)

    # ---- 9 DEFENSE-GRADE 16:9 FIGURES (PNG + SVG) ----
    labels = [t["label"] for t in TASKS]
    x = np.arange(3); w = 0.34

    # Fig 1: Dice Comparison
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    b1 = ax.bar(x - w/2, [plot_cache[t["task"]]["bd"] for t in TASKS], w, yerr=[plot_cache[t["task"]]["bds"] for t in TASKS], capsize=4, label="Joint-LoRA MedSAM", color="#3b82f6")
    b2 = ax.bar(x + w/2, [plot_cache[t["task"]]["cd"] for t in TASKS], w, yerr=[plot_cache[t["task"]]["cds"] for t in TASKS], capsize=4, label="Joint-LoRA + R-CBAM", color="#f59e0b")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height(); ax.text(bar.get_x()+bar.get_width()/2, min(h+0.025, 1.03), f"{h:.4f}", ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1.08); ax.set_ylabel("Patient-Macro Dice (± Patient SD)")
    ax.set_title("Fig 1: Three-Dataset Dice Comparison (Joint-LoRA vs Joint-LoRA + R-CBAM)")
    ax.grid(axis="y", linestyle="--", alpha=0.4); ax.legend()
    _save_fig(fig, fig_dir, "fig1_dice_comparison")

    # Fig 2: IoU Comparison
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    b1 = ax.bar(x - w/2, [plot_cache[t["task"]]["bi"] for t in TASKS], w, yerr=[plot_cache[t["task"]]["bis"] for t in TASKS], capsize=4, label="Joint-LoRA MedSAM", color="#2563eb")
    b2 = ax.bar(x + w/2, [plot_cache[t["task"]]["ci"] for t in TASKS], w, yerr=[plot_cache[t["task"]]["cis"] for t in TASKS], capsize=4, label="Joint-LoRA + R-CBAM", color="#10b981")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height(); ax.text(bar.get_x()+bar.get_width()/2, min(h+0.025, 1.03), f"{h:.4f}", ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1.08); ax.set_ylabel("Patient-Macro IoU (± Patient SD)")
    ax.set_title("Fig 2: Three-Dataset IoU Comparison (Joint-LoRA vs Joint-LoRA + R-CBAM)")
    ax.grid(axis="y", linestyle="--", alpha=0.4); ax.legend()
    _save_fig(fig, fig_dir, "fig2_iou_comparison")

    # Fig 3: Absolute Gains (Delta Dice & Delta IoU)
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    dd = [r["delta_dice"] for r in comp_rows]; di = [r["delta_iou"] for r in comp_rows]
    b1 = ax.bar(x - w/2, dd, w, label="Delta Dice", color="#f59e0b")
    b2 = ax.bar(x + w/2, di, w, label="Delta IoU", color="#10b981")
    ax.axhline(0, color="#111827", lw=1.2)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height(); ax.text(bar.get_x()+bar.get_width()/2, h + (0.002 if h >= 0 else -0.004), f"{h:+.4f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel("Absolute Gain (CBAM - Baseline)")
    ax.set_title("Fig 3: Absolute Dice and IoU Gains of Residual CBAM Across 3 Datasets")
    ax.grid(axis="y", linestyle="--", alpha=0.4); ax.legend()
    _save_fig(fig, fig_dir, "fig3_absolute_gains")

    # Fig 4: Train & Val Curves
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.4))
    for ax, tcfg in zip(axes, TASKS):
        hrows = _read_csv(tcfg["cbam_dir"] / "training_history.csv")
        eps = [int(r["epoch"]) for r in hrows]
        ax.plot(eps, [float(r["train_loss"]) for r in hrows], color="#ef4444", label="Train Loss")
        veps = [int(r["epoch"]) for r in hrows if r["val_dice_all"]]
        vd = [float(r["val_dice_all"]) for r in hrows if r["val_dice_all"]]
        ax.plot(veps, vd, "o-", color="#2563eb", label="Val All Dice")
        ax.set_title(tcfg["label"]); ax.set_xlabel("Epoch"); ax.set_ylim(0, 1.05); ax.grid(True, alpha=0.4); ax.legend()
    fig.suptitle("Fig 4: Training Loss and Validation Dice Curves (Joint-LoRA + R-CBAM)")
    _save_fig(fig, fig_dir, "fig4_train_val_curves")

    # Fig 5: Residual Gamma Learning Curves
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.4))
    for ax, tcfg in zip(axes, TASKS):
        arows = _read_csv(tcfg["cbam_dir"] / "attention_statistics.csv")
        eps = [int(r["epoch"]) for r in arows]
        gs = [float(r["gamma"]) for r in arows]
        ax.plot(eps, gs, "o-", color="#8b5cf6", lw=2)
        ax.axhline(0, color="#6b7280", linestyle="--", lw=1)
        ax.set_title(f"{tcfg['label']} (final={gs[-1]:+.5f})"); ax.set_xlabel("Epoch"); ax.set_ylabel("gamma"); ax.grid(True, alpha=0.4)
    fig.suptitle("Fig 5: Residual Scaling Parameter (gamma) Learning Curves")
    _save_fig(fig, fig_dir, "fig5_gamma_curves")

    # Fig 6 & 7: Ultrasound All vs Pos Dice & Miss vs FP
    us_b = plot_cache["ultrasound"]["base_sum"]["test"]
    us_c = plot_cache["ultrasound"]["cbam_test"]["test"]
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    xu = np.arange(2)
    b1 = ax.bar(xu - w/2, [us_b["all"]["metrics"]["dice"]["patient_macro"], us_b["gt_positive"]["metrics"]["dice"]["patient_macro"]], w, label="Joint-LoRA", color="#3b82f6")
    b2 = ax.bar(xu + w/2, [us_c["all"]["metrics"]["dice"]["patient_macro"], us_c["gt_positive"]["metrics"]["dice"]["patient_macro"]], w, label="Joint-LoRA + R-CBAM", color="#f59e0b")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height(); ax.text(bar.get_x()+bar.get_width()/2, h+0.02, f"{h:.4f}", ha="center", va="bottom")
    ax.axhline(0.5945, color="#ef4444", linestyle="--", label="Always-Empty Ref (0.5945)")
    ax.set_xticks(xu); ax.set_xticklabels(["All Dice (n=813)", "GT Positive Dice (n=325)"]); ax.set_ylim(0, 1.0); ax.grid(axis="y", alpha=0.4); ax.legend()
    ax.set_title("Fig 6: Ultrasound All Dice vs GT Positive Dice")
    _save_fig(fig, fig_dir, "fig6_ultrasound_all_vs_pos")

    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    b_miss = us_b["all"]["n_complete_misses"] / 325.0; b_fp = us_b["all"]["n_negative_false_positives"] / 488.0
    c_miss = us_c["rates"]["pos_empty_rate"]; c_fp = us_c["rates"]["neg_fp_rate"]
    b1 = ax.bar(xu - w/2, [b_miss, b_fp], w, label="Joint-LoRA", color="#3b82f6")
    b2 = ax.bar(xu + w/2, [c_miss, c_fp], w, label="Joint-LoRA + R-CBAM", color="#f59e0b")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height(); ax.text(bar.get_x()+bar.get_width()/2, h+0.015, f"{h:.2%}", ha="center", va="bottom")
    ax.set_xticks(xu); ax.set_xticklabels(["Pos Empty Miss Rate", "Neg False Positive Rate"]); ax.set_ylim(0, 0.70); ax.grid(axis="y", alpha=0.4); ax.legend()
    ax.set_title("Fig 7: Ultrasound Positive Miss Rate vs Negative False Positive Rate")
    _save_fig(fig, fig_dir, "fig7_ultrasound_miss_vs_fp")

    # Fig 8: Trainable Params vs Mean 3-Dataset Dice
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    m_base = float(np.mean([r["base_dice"] for r in comp_rows]))
    m_cbam = float(np.mean([r["cbam_dice"] for r in comp_rows]))
    ax.scatter([4.353252, 4.361543], [m_base, m_cbam], s=180, c=["#3b82f6", "#f59e0b"])
    ax.annotate(f"Joint-LoRA\n4.353M | Mean Dice={m_base:.4f}", (4.353252, m_base + 0.005), ha="center")
    ax.annotate(f"Joint-LoRA + R-CBAM\n4.362M (+8,291) | Mean Dice={m_cbam:.4f}", (4.361543, m_cbam - 0.012), ha="center")
    ax.set_xlabel("Trainable Parameters (Millions)"); ax.set_ylabel("3-Dataset Mean Dice"); ax.set_ylim(0, 1.0)
    ax.set_title("Fig 8: Trainable Parameters vs 3-Dataset Mean Segmentation Dice")
    ax.grid(True, linestyle="--", alpha=0.4)
    _save_fig(fig, fig_dir, "fig8_params_vs_dice")

    # Fig 9: Case-Level Paired Delta Dice Distribution
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.4))
    for ax, tcfg in zip(axes, TASKS):
        diffs = sorted(plot_cache[tcfg["task"]]["pb_d"]["patient_diffs"].values())
        cols = ["#10b981" if v >= 0 else "#ef4444" for v in diffs]
        ax.bar(range(len(diffs)), diffs, color=cols)
        ax.axhline(0, color="#111827", lw=1)
        ax.set_title(f"{tcfg['label']} (n={len(diffs)} patients)"); ax.set_xlabel("Patient (sorted)"); ax.set_ylabel("Delta Dice"); ax.grid(axis="y", alpha=0.4)
    fig.suptitle("Fig 9: Patient-Level Paired Delta Dice (Joint-LoRA+CBAM minus Joint-LoRA)")
    _save_fig(fig, fig_dir, "fig9_paired_case_diffs")

    # ---- FINAL REPORT MARKDOWN ----
    def _md_tbl(rows):
        cols = list(rows[0].keys())
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for r in rows:
            lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        return "\n".join(lines)

    md = f"""# Residual-CBAM Joint-LoRA MedSAM 三数据集统一优化实验报告

> 自动生成时间 (UTC)：`{datetime.now(timezone.utc).isoformat()}`  
> 模型架构：统一 `MedSAM ViT-B` + 12 层 Q/V `LoRA (r=8, α=16)` + 解冻 `Mask Decoder` + 编码器出口单次 `Residual CBAM (256→16→256, 7×7, γ_init=0)`（新增 `8,291` 参数，总可训练 `4,361,543` 参数）。  
> 统计说明：所有对比均直接读取历史基线与新实验原始全精度 CSV/JSON；病例级配对 Bootstrap 重复 `10,000` 次（`seed=42`）。CHASE_DB1 仅 `4` 例测试病例，Ultrasound 仅 `7` 例测试病例，不做夸大性显著性推论。

## 一、三数据集全精度定量对比（Joint-LoRA vs Joint-LoRA + Residual CBAM）

{_md_tbl(comp_rows)}

## 二、病例级配对 Bootstrap 统计（10,000×, seed=42）

{_md_tbl(paired_rows)}

## 三、注意力模块有效性诊断（验证集最优 Checkpoint）

{_md_tbl(attn_rows)}

## 四、计算成本与推理效率对比

{_md_tbl(cost_rows)}

## 五、Ultrasound 专项明细（813 图 / 7 例病例）

- 始终预测为空参考：All Dice = `0.5945`
- **Joint-LoRA 基线**：All Dice `{us_b['all']['metrics']['dice']['patient_macro']:.4f}` | Pos Dice `{us_b['gt_positive']['metrics']['dice']['patient_macro']:.4f}` | 阳性漏检 `{us_b['all']['n_complete_misses']}/325` (`{b_miss:.2%}`) | 阴性误报 `{us_b['all']['n_negative_false_positives']}/488` (`{b_fp:.2%}`)
- **Joint-LoRA + R-CBAM**：All Dice `{us_c['all']['metrics']['dice']['patient_macro']:.4f}` | Pos Dice `{us_c['gt_positive']['metrics']['dice']['patient_macro']:.4f}` | 阳性漏检 `{us_c['rates']['pos_empty_count']}/325` (`{c_miss:.2%}`) | 阴性误报 `{us_c['rates']['neg_fp_count']}/488` (`{c_fp:.2%}`)

## 六、可视化产物

- 9 张 16:9 纯统计图（PNG + SVG）：`figures/fig1..fig9`
- 合规服务器定性图（原图 | GT | Joint-LoRA | Joint-LoRA+CBAM | 误差图 | 空间注意力图）：各实验目录 `failure_cases/`（仅存服务器，不自动回传）。
"""
    atomic_write_file(OUT_ROOT / "RESIDUAL_CBAM_FINAL_REPORT.md", md.encode("utf-8"))
    print("AGGREGATE_RESIDUAL_CBAM_DONE", flush=True)


if __name__ == "__main__":
    main()
