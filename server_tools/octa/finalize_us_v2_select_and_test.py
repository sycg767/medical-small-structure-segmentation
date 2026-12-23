#!/usr/bin/env python3
"""Stages 6 & 7: Pre-Registered Model Selection Freeze, Formal 813-Image Test Evaluation,
8 Defense-Grade 16:9 Charts (PNG+SVG), and ULTRASOUND_OPT_V2_FINAL_REPORT.md.

Strictly refuses to open the test set unless all 5 validation stages (001..005) have completed.
Freezes `frozen_model_selection.json` atomically with SHA256 BEFORE running any test inference.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

CODE_DIR = Path("/root/cv-work-sam-octa/code")
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from failover_io import atomic_write_file, sha256_file
from train_exp_faz_001 import compute_code_digest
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
    evaluate_prob_dict_fast,
    select_best_candidate,
)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "WenQuanYi Zen Hei"]
plt.rcParams["axes.unicode_minus"] = False

TRAIN_EXPS = [
    "EXP-US-V2-002-NEGATIVE-WEIGHT",
    "EXP-US-V2-003-BALANCED-SAMPLING",
    "EXP-US-V2-004-TVERSKY",
    "EXP-US-V2-005-COMBINED",
]

# Verified historical baselines on the exact same frozen 813-image test split (read-only reference)
HIST_BASELINES = {
    "C-EXP-011": {
        "label": "C-EXP-011 (学习定位器)",
        "all_dice": 0.5836, "pos_dice": 0.6808, "all_iou": 0.5425, "pos_iou": 0.5881,
        "precision": 0.4021, "recall": 0.6866, "hd95": 30.24,
        "pos_empty_rate": 21 / 325, "neg_fp_rate": 262 / 488,
    },
    "C-EXP-017": {
        "label": "C-EXP-017 (旧联合微调)",
        "all_dice": 0.5868, "pos_dice": 0.6880, "all_iou": 0.5473, "pos_iou": 0.5988,
        "precision": 0.4052, "recall": 0.6928, "hd95": 30.09,
        "pos_empty_rate": 21 / 325, "neg_fp_rate": 262 / 488,
    },
    "EXP-UNIFIED-ULTRASOUND": {
        "label": "UNIFIED-US (旧统一零提示)",
        "all_dice": 0.7038, "pos_dice": 0.3972, "all_iou": 0.6746, "pos_iou": 0.3366,
        "precision": 0.4897, "recall": 0.3744, "hd95": 33.29,
        "pos_empty_rate": 129 / 325, "neg_fp_rate": 73 / 488,
    },
}


@torch.inference_mode()
def infer_test_probs(sam, sam_transform, dataset_root: Path, test_rows: list[dict[str, str]], device: torch.device):
    sam.eval()
    probs_map: dict[str, np.ndarray] = {}
    gt_map: dict[str, np.ndarray] = {}
    times_ms = []
    torch.cuda.reset_peak_memory_stats(device)
    for idx, r in enumerate(test_rows, 1):
        sid = r["sample_id"]
        img, gt = load_rgb_and_mask(dataset_root, r)
        gt_map[sid] = gt
        img_t = torch.from_numpy(np.transpose(img, (2, 0, 1)).copy()).unsqueeze(0)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _, probs = joint_medsam_forward_logits(sam, sam_transform, img_t, device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        probs_map[sid] = probs[0, 0].detach().cpu().numpy().astype(np.float32)
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    return probs_map, gt_map, float(np.mean(times_ms)), round(peak_gib, 3)


def _save_fig(fig, fig_dir: Path, name: str):
    fig.tight_layout()
    fig.savefig(fig_dir / f"{name}.png", dpi=240, bbox_inches="tight")
    fig.savefig(fig_dir / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def generate_8_figures(out_root: Path, test_results: dict[str, Any], val_001: dict[str, Any]):
    fig_dir = out_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    order = [
        ("C-EXP-011", HIST_BASELINES["C-EXP-011"]),
        ("C-EXP-017", HIST_BASELINES["C-EXP-017"]),
        ("EXP-UNIFIED-ULTRASOUND", HIST_BASELINES["EXP-UNIFIED-ULTRASOUND"]),
    ]
    short_names = {
        "EXP-US-V2-001-CALIBRATION": "001-Calib",
        "EXP-US-V2-002-NEGATIVE-WEIGHT": "002-NegWt",
        "EXP-US-V2-003-BALANCED-SAMPLING": "003-Bal60/40",
        "EXP-US-V2-004-TVERSKY": "004-Tversky",
        "EXP-US-V2-005-COMBINED": "005-Combined",
    }
    for eid in ["EXP-US-V2-001-CALIBRATION"] + TRAIN_EXPS:
        res = test_results[eid]["calibrated"]
        order.append((short_names[eid], {
            "all_dice": res["all"]["metrics"]["dice"]["patient_macro"],
            "all_dice_sd": res["all"]["metrics"]["dice"]["patient_std"],
            "pos_dice": res["gt_positive"]["metrics"]["dice"]["patient_macro"],
            "pos_dice_sd": res["gt_positive"]["metrics"]["dice"]["patient_std"],
            "all_iou": res["all"]["metrics"]["iou"]["patient_macro"],
            "pos_iou": res["gt_positive"]["metrics"]["iou"]["patient_macro"],
            "precision": res["all"]["metrics"]["precision"]["patient_macro"] or 0.0,
            "recall": res["all"]["metrics"]["recall"]["patient_macro"] or 0.0,
            "pos_empty_rate": res["rates"]["pos_empty_rate"],
            "neg_fp_rate": res["rates"]["neg_fp_rate"],
        }))

    labels = [x[0] for x in order]
    x = np.arange(len(labels))
    w = 0.36

    # Fig 1: All Dice vs Positive Dice
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    ad = [x[1]["all_dice"] for x in order]
    pd = [x[1]["pos_dice"] for x in order]
    b1 = ax.bar(x - w/2, ad, w, label="All Dice (n=813)", color="#3b82f6")
    b2 = ax.bar(x + w/2, pd, w, label="Positive Dice (n=325)", color="#f59e0b")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.axhline(0.70, color="#1d4ed8", linestyle="--", alpha=0.5, label="Target All Dice = 0.70")
    ax.axhline(0.65, color="#b45309", linestyle=":", alpha=0.5, label="Target Pos Dice = 0.65")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Patient-Macro Dice")
    ax.set_title("Fig 1: Ultrasound Opt V2 - All Dice vs Positive Dice Comparison")
    ax.grid(axis="y", linestyle="--", alpha=0.4); ax.legend()
    _save_fig(fig, fig_dir, "fig1_all_vs_pos_dice")

    # Fig 2: All IoU vs Positive IoU
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    ai = [x[1]["all_iou"] for x in order]
    pi = [x[1]["pos_iou"] for x in order]
    b1 = ax.bar(x - w/2, ai, w, label="All IoU (n=813)", color="#2563eb")
    b2 = ax.bar(x + w/2, pi, w, label="Positive IoU (n=325)", color="#10b981")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Patient-Macro IoU")
    ax.set_title("Fig 2: Ultrasound Opt V2 - All IoU vs Positive IoU Comparison")
    ax.grid(axis="y", linestyle="--", alpha=0.4); ax.legend()
    _save_fig(fig, fig_dir, "fig2_all_vs_pos_iou")

    # Fig 3: Pos Miss Rate vs Neg FP Rate
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    pm = [x[1]["pos_empty_rate"] for x in order]
    nf = [x[1]["neg_fp_rate"] for x in order]
    b1 = ax.bar(x - w/2, pm, w, label="Pos Empty Miss Rate (lower is better)", color="#ef4444")
    b2 = ax.bar(x + w/2, nf, w, label="Neg False Positive Rate (lower is better)", color="#8b5cf6")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.015, f"{h:.2%}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Error Rate")
    ax.set_title("Fig 3: Positive Empty Miss Rate vs Negative False Positive Rate")
    ax.grid(axis="y", linestyle="--", alpha=0.4); ax.legend()
    _save_fig(fig, fig_dir, "fig3_miss_vs_fp_rate")

    # Fig 4: All Dice vs Positive Dice Dual-Objective Scatter
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    for name, d in order:
        ax.scatter(d["all_dice"], d["pos_dice"], s=110)
        ax.annotate(name, (d["all_dice"] + 0.004, d["pos_dice"] + 0.008), fontsize=9)
    ax.axvline(0.70, color="#1d4ed8", linestyle="--", alpha=0.5)
    ax.axhline(0.65, color="#b45309", linestyle="--", alpha=0.5)
    ax.set_xlim(0.50, 0.85); ax.set_ylim(0.30, 0.85)
    ax.set_xlabel("All Dice (n=813)"); ax.set_ylabel("Positive Dice (n=325)")
    ax.set_title("Fig 4: Dual-Objective Tradeoff (All Dice vs Positive Dice)")
    ax.grid(True, linestyle="--", alpha=0.4)
    _save_fig(fig, fig_dir, "fig4_dual_objective_scatter")

    # Fig 5: Validation Threshold Sensitivity Curve (from 001)
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    with (out_root / "EXP-US-V2-001-CALIBRATION/val_single_threshold_sweep.csv").open(encoding="utf-8") as f:
        srows = list(csv.DictReader(f))
    thrs = [float(r["t_seg"]) for r in srows]
    ax.plot(thrs, [float(r["all_dice"]) for r in srows], "o-", label="Val All Dice", color="#2563eb", lw=2)
    ax.plot(thrs, [float(r["pos_dice"]) for r in srows], "s-", label="Val Positive Dice", color="#f59e0b", lw=2)
    ax.plot(thrs, [float(r["pos_empty_rate"]) for r in srows], "^--", label="Val Pos Miss Rate", color="#ef4444", lw=1.6)
    ax.plot(thrs, [float(r["neg_fp_rate"]) for r in srows], "v--", label="Val Neg FP Rate", color="#8b5cf6", lw=1.6)
    ax.set_ylim(0, 1.05); ax.set_xlabel("Threshold (T_seg)"); ax.set_ylabel("Metric / Rate")
    ax.set_title("Fig 5: EXP-US-V2-001 Validation Threshold Sensitivity Curve (n=837)")
    ax.grid(True, linestyle="--", alpha=0.4); ax.legend()
    _save_fig(fig, fig_dir, "fig5_val_threshold_sensitivity")

    # Fig 6: Training Loss & Validation Curves across 002..005
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 6.4))
    cols = ["#3b82f6", "#10b981", "#f59e0b", "#ef4444"]
    for eid, col in zip(TRAIN_EXPS, cols):
        hp = out_root / eid / "training_history.csv"
        if not hp.is_file():
            continue
        with hp.open(encoding="utf-8") as f:
            hrows = list(csv.DictReader(f))
        eps = [int(r["epoch"]) for r in hrows]
        ax1.plot(eps, [float(r["train_loss_all"]) for r in hrows], "o-", color=col, label=short_names[eid])
        veps = [int(r["epoch"]) for r in hrows if r["val_pos_dice_050"]]
        vpos = [float(r["val_pos_dice_050"]) for r in hrows if r["val_pos_dice_050"]]
        ax2.plot(veps, vpos, "s-", color=col, label=short_names[eid])
    ax1.set_title("Train Loss (All)"); ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.grid(True, alpha=0.4); ax1.legend()
    ax2.set_title("Val Positive Dice (thr=0.50)"); ax2.set_xlabel("Epoch"); ax2.set_ylabel("Positive Dice"); ax2.set_ylim(0, 1.0); ax2.grid(True, alpha=0.4); ax2.legend()
    fig.suptitle("Fig 6: Training Loss and Validation Positive Dice Curves (002-005)")
    _save_fig(fig, fig_dir, "fig6_train_val_curves")

    # Fig 7: 7-Patient Positive Dice Heatmap
    fig, ax = plt.subplots(figsize=(12.8, 6.4))
    v2_ids = ["EXP-US-V2-001-CALIBRATION"] + TRAIN_EXPS
    pats = [p["patient_id"] for p in test_results[v2_ids[0]]["calibrated"]["per_patient"]]
    mat = np.zeros((len(v2_ids), len(pats)), dtype=np.float64)
    for i, eid in enumerate(v2_ids):
        pmap = {p["patient_id"]: (p["pos_dice"] if p["pos_dice"] is not None else 0.0) for p in test_results[eid]["calibrated"]["per_patient"]}
        for j, pid in enumerate(pats):
            mat[i, j] = pmap[pid]
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    for i in range(len(v2_ids)):
        for j in range(len(pats)):
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", color="black" if mat[i, j] < 0.6 else "white", fontsize=9)
    ax.set_xticks(range(len(pats))); ax.set_xticklabels([f"Patient {p}" for p in pats])
    ax.set_yticks(range(len(v2_ids))); ax.set_yticklabels([short_names[e] for e in v2_ids])
    fig.colorbar(im, ax=ax, label="Positive Dice")
    ax.set_title("Fig 7: Per-Patient Positive Dice Heatmap Across 7 Frozen Test Patients")
    _save_fig(fig, fig_dir, "fig7_patient_pos_dice_heatmap")

    # Fig 8: Precision-Recall Tradeoff
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    for name, d in order:
        ax.scatter(d["recall"], d["precision"], s=110)
        ax.annotate(name, (d["recall"] + 0.008, d["precision"] + 0.008), fontsize=9)
    ax.set_xlim(0.25, 0.85); ax.set_ylim(0.30, 0.90)
    ax.set_xlabel("Recall (GT Positive)"); ax.set_ylabel("Precision (All)")
    ax.set_title("Fig 8: Precision-Recall Tradeoff Across Ultrasound Experiments")
    ax.grid(True, linestyle="--", alpha=0.4)
    _save_fig(fig, fig_dir, "fig8_precision_recall_tradeoff")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", type=Path, default=Path("/root/cv-work-sam-octa/failover/ULTRASOUND_OPT_V2"))
    p.add_argument("--dataset-root", type=Path, default=Path("/root/cv-work-sam-octa/datasets/ultrasound"))
    p.add_argument("--weights", type=Path, default=Path("/root/cv-work-sam-octa/inputs/medsam_vit_b.pth"))
    p.add_argument("--prev-ckpt", type=Path, default=Path("/root/cv-work-sam-octa/failover/UNIFIED_JOINT_LORA/EXP-UNIFIED-ULTRASOUND/checkpoints/best_val_dice.pth"))
    p.add_argument("--sam-octa-code", type=Path, default=Path("/root/cv-work-sam-octa/code/SAM-OCTA-extend"))
    args = p.parse_args()

    # Stage 6 Gate: Verify ALL 5 stages completed cleanly BEFORE touching test set
    v1_path = args.out_root / "EXP-US-V2-001-CALIBRATION/val_summary.json"
    missing = [str(v1_path)] if not v1_path.is_file() else []
    for eid in TRAIN_EXPS:
        vp = args.out_root / eid / "val_complete_summary.json"
        if not vp.is_file():
            missing.append(str(vp))
    if missing:
        raise RuntimeError(f"STAGE 6 GATE BLOCKED: Incomplete validation stages: {missing}. Refusing to open test set!")

    val_001 = json.loads(v1_path.read_text(encoding="utf-8"))
    d_all_ref = float(val_001["reproduction_thr050"]["val_all_dice"])
    d_pos_ref = float(val_001["reproduction_thr050"]["val_pos_dice"])

    per_exp_frozen: dict[str, Any] = {}
    overall_pool = []

    # 001 candidates
    c001 = dict(val_001["selection_overall"]["selected"])
    c001["ckpt_path"] = str(args.prev_ckpt)
    c001["ckpt_sha256"] = EXPECTED_PREV_EP8_SHA256
    per_exp_frozen["EXP-US-V2-001-CALIBRATION"] = {
        "fixed_050": {
            "exp_id": "EXP-US-V2-001-CALIBRATION", "epoch": 8, "scheme": "single", "t_presence": None, "t_seg": 0.50,
            "ckpt_path": str(args.prev_ckpt), "ckpt_sha256": EXPECTED_PREV_EP8_SHA256,
            "all_dice": d_all_ref, "pos_dice": d_pos_ref,
        },
        "calibrated": c001,
        "satisfies_constraint": val_001["selection_overall"]["satisfies_constraint"],
    }
    overall_pool.append(c001)

    for eid in TRAIN_EXPS:
        vc = json.loads((args.out_root / eid / "val_complete_summary.json").read_text(encoding="utf-8"))
        cf = dict(vc["selection_fixed_050"]["selected"])
        cf["ckpt_path"] = str(args.out_root / eid / cf["ckpt_relpath"])
        cc = dict(vc["selection_calibrated"]["selected"])
        cc["ckpt_path"] = str(args.out_root / eid / cc["ckpt_relpath"])
        per_exp_frozen[eid] = {
            "fixed_050": cf,
            "calibrated": cc,
            "satisfies_constraint_fixed": vc["selection_fixed_050"]["satisfies_constraint"],
            "satisfies_constraint_cal": vc["selection_calibrated"]["satisfies_constraint"],
            "total_train_sec": vc["total_train_sec"],
            "train_peak_memory_gib": vc["train_peak_memory_gib"],
        }
        overall_pool.append(cc)

    overall_sel = select_best_candidate(overall_pool, d_all_ref=d_all_ref, max_drop=0.015)

    frozen_obj = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_rule": "D_all >= D_all_ref - 0.015; priority: max val Pos Dice -> max val All Dice -> min Pos Empty -> min Neg FP -> earlier epoch -> simpler threshold",
        "d_all_ref": d_all_ref,
        "d_pos_ref": d_pos_ref,
        "splits_sha256": EXPECTED_SPLITS_SHA256,
        "base_weights_sha256": EXPECTED_MEDSAM_SHA256,
        "code_sha256": compute_code_digest([Path(__file__), CODE_DIR / "us_v2_common.py"]),
        "overall_recommended": overall_sel,
        "per_experiment": per_exp_frozen,
    }
    frozen_rec = atomic_write_file(
        args.out_root / "frozen_model_selection.json",
        (json.dumps(frozen_obj, indent=2) + "\n").encode("utf-8"),
    )
    print(f"[STAGE 6 FROZEN] sha256={frozen_rec['sha256']} | recommended={overall_sel['selected']['exp_id']} "
          f"ep={overall_sel['selected']['epoch']} scheme={overall_sel['selected']['scheme']} "
          f"Tp={overall_sel['selected']['t_presence']} Ts={overall_sel['selected']['t_seg']}", flush=True)

    # Stage 7: Formal Test on all 813 frozen test images
    from segment_anything.utils.transforms import ResizeLongestSide
    device = torch.device("cuda:0")
    sam, n_train, n_frozen = build_joint_medsam(args.weights, args.sam_octa_code, device)
    sam_transform = ResizeLongestSide(1024)
    test_rows = read_split_rows(args.dataset_root, "test")
    assert len(test_rows) == 813

    # Cache probability maps by checkpoint SHA256 so each unique checkpoint is inferred ONCE
    prob_cache: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray], float, float]] = {}

    def _get_test_probs(ckpt_path: str, ckpt_sha: str):
        if ckpt_sha not in prob_cache:
            assert sha256_file(Path(ckpt_path)) == ckpt_sha, f"Checkpoint SHA mismatch: {ckpt_path}"
            load_trainable_state(sam, Path(ckpt_path), device)
            prob_cache[ckpt_sha] = infer_test_probs(sam, sam_transform, args.dataset_root, test_rows, device)
        return prob_cache[ckpt_sha]

    test_results: dict[str, Any] = {}
    for eid in ["EXP-US-V2-001-CALIBRATION"] + TRAIN_EXPS:
        spec = per_exp_frozen[eid]
        # Fixed 0.50
        f_cfg = spec["fixed_050"]
        pm_f, gm_f, ms_f, mem_f = _get_test_probs(f_cfg["ckpt_path"], f_cfg["ckpt_sha256"])
        _, sum_f = evaluate_prob_dict_fast(pm_f, gm_f, test_rows, t_seg=0.50, t_presence=None, compute_hd95=True, include_bootstrap=True)
        sum_f["mean_infer_ms"] = round(ms_f, 2)
        sum_f["infer_peak_memory_gib"] = mem_f

        # Calibrated
        c_cfg = spec["calibrated"]
        pm_c, gm_c, ms_c, mem_c = _get_test_probs(c_cfg["ckpt_path"], c_cfg["ckpt_sha256"])
        recs_c, sum_c = evaluate_prob_dict_fast(
            pm_c, gm_c, test_rows, t_seg=float(c_cfg["t_seg"]),
            t_presence=(float(c_cfg["t_presence"]) if c_cfg["t_presence"] is not None else None),
            compute_hd95=True, include_bootstrap=True,
        )
        sum_c["mean_infer_ms"] = round(ms_c, 2)
        sum_c["infer_peak_memory_gib"] = mem_c

        test_results[eid] = {"fixed_050": sum_f, "calibrated": sum_c, "selection": spec}
        atomic_write_file(args.out_root / eid / "test_summary.json", (json.dumps(test_results[eid], indent=2) + "\n").encode("utf-8"))
        print(f"[STAGE 7 TEST {eid}] fixed50(all={sum_f['all']['metrics']['dice']['patient_macro']:.4f}, pos={sum_f['gt_positive']['metrics']['dice']['patient_macro']:.4f}) "
              f"| cal(all={sum_c['all']['metrics']['dice']['patient_macro']:.4f}, pos={sum_c['gt_positive']['metrics']['dice']['patient_macro']:.4f}, "
              f"miss={sum_c['rates']['pos_empty_count']}/325, fp={sum_c['rates']['neg_fp_count']}/488)", flush=True)

    # Generate 8 defense-grade charts
    generate_8_figures(args.out_root, test_results, val_001)

    # Write final Markdown report
    def _row_md(name, d_all, d_pos, i_all, i_pos, rec, pmiss, nfp):
        return f"| {name} | `{d_all:.4f}` | `{d_pos:.4f}` | `{i_all:.4f}` | `{i_pos:.4f}` | `{rec:.4f}` | `{pmiss:.2%}` | `{nfp:.2%}` |"

    main_rows = [
        _row_md("C-EXP-011 (学习定位器)", 0.5836, 0.6808, 0.5425, 0.5881, 0.6866, 21/325, 262/488),
        _row_md("C-EXP-017 (旧联合微调)", 0.5868, 0.6880, 0.5473, 0.5988, 0.6928, 21/325, 262/488),
        _row_md("EXP-UNIFIED-ULTRASOUND (旧统一)", 0.7038, 0.3972, 0.6746, 0.3366, 0.3744, 129/325, 73/488),
    ]
    fixed_rows = []
    cal_rows = []
    for eid in ["EXP-US-V2-001-CALIBRATION"] + TRAIN_EXPS:
        sf = test_results[eid]["fixed_050"]
        sc = test_results[eid]["calibrated"]
        c_cfg = per_exp_frozen[eid]["calibrated"]
        tag = f"{eid} (ep={c_cfg['epoch']}, {c_cfg['scheme']} Tp={c_cfg['t_presence']} Ts={c_cfg['t_seg']})"
        main_rows.append(_row_md(tag, sc["all"]["metrics"]["dice"]["patient_macro"], sc["gt_positive"]["metrics"]["dice"]["patient_macro"],
                                 sc["all"]["metrics"]["iou"]["patient_macro"], sc["gt_positive"]["metrics"]["iou"]["patient_macro"],
                                 sc["all"]["metrics"]["recall"]["patient_macro"] or 0.0, sc["rates"]["pos_empty_rate"], sc["rates"]["neg_fp_rate"]))
        fixed_rows.append(_row_md(f"{eid} (thr=0.50)", sf["all"]["metrics"]["dice"]["patient_macro"], sf["gt_positive"]["metrics"]["dice"]["patient_macro"],
                                  sf["all"]["metrics"]["iou"]["patient_macro"], sf["gt_positive"]["metrics"]["iou"]["patient_macro"],
                                  sf["all"]["metrics"]["recall"]["patient_macro"] or 0.0, sf["rates"]["pos_empty_rate"], sf["rates"]["neg_fp_rate"]))
        cal_rows.append(main_rows[-1])

    rec_eid = overall_sel["selected"]["exp_id"]
    rec_pat_lines = ["| Patient ID | Total | Pos | Neg | All Dice | Pos Dice | Recall | Pos Misses | Neg FPs |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for pr in test_results[rec_eid]["calibrated"]["per_patient"]:
        rec_pat_lines.append(
            f"| {pr['patient_id']} | {pr['n_images']} | {pr['n_positive']} | {pr['n_negative']} | "
            f"`{pr['all_dice']:.4f}` | `{pr['pos_dice']:.4f}` | `{pr['recall']:.4f}` | {pr['pos_misses']} | {pr['neg_false_positives']} |"
        )

    md = f"""# Ultrasound Joint-LoRA MedSAM 漏检优化专项实验报告 (ULTRASOUND_OPT_V2)

> 自动生成时间 (UTC)：`{datetime.now(timezone.utc).isoformat()}`  
> 研究边界披露：本轮为基于既有测试集表现的后续探索性优化研究；全部阈值选择与模型选择均严格在 837 张验证集完成并写入 `frozen_model_selection.json`（SHA256 `{frozen_rec['sha256']}`）后，才对 813 张冻结测试集执行一次性评价。

## 一、主对比表（完整测试集 813 张 / 7 例病例，病例等权宏平均）

| 方法 | All Dice | Pos Dice | All IoU | Pos IoU | Recall | 阳性漏检率 | 阴性误报率 |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(main_rows)}

## 二、固定阈值 `0.50` 对比表（分离训练策略贡献，无阈值校准）

| 方法 | All Dice | Pos Dice | All IoU | Pos IoU | Recall | 阳性漏检率 | 阴性误报率 |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(fixed_rows)}

## 三、推荐模型 7 例测试病例明细（`{rec_eid}`）

{chr(10).join(rec_pat_lines)}

## 四、验证集选模冻结依据

- 参考基准（Epoch 8 复现）：Val All Dice = `{d_all_ref:.6f}`，Val Pos Dice = `{d_pos_ref:.6f}`
- 预注册约束：`Val All Dice >= {d_all_ref - 0.015:.6f}`（允许最大降幅 `0.015`）
- 最终冻结推荐：`{rec_eid}`（Epoch `{overall_sel['selected']['epoch']}`，方案 `{overall_sel['selected']['scheme']}`，`T_presence={overall_sel['selected']['t_presence']}`，`T_seg={overall_sel['selected']['t_seg']}`，满足约束=`{overall_sel['satisfies_constraint']}`）

## 五、统计图表产物

已生成 8 张 16:9 高清 PNG + SVG 图表至 `figures/fig1..fig8`。
"""
    atomic_write_file(args.out_root / "ULTRASOUND_OPT_V2_FINAL_REPORT.md", md.encode("utf-8"))
    print("STAGE_6_7_FINAL_REPORT_DONE", flush=True)


if __name__ == "__main__":
    main()
