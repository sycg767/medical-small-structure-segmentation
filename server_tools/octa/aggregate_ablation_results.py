#!/usr/bin/env python3
"""Automatic Final Aggregator for OCTA-500 3M FAZ Prompt & Strict Ablation Study.

Generates:
  - ablation_paired_statistics.csv (009 vs 007, 009 vs 008, 003 vs 009; Bootstrap 95% CI + Wilcoxon-Holm)
  - 5 pure-statistical 16:9 PNG + SVG figures in ablation_figures/
  - MEDSAM_FAZ_ABLATION_FINAL_REPORT.md (Tables 1-5, negative-result transparency, limitations, defense conclusions)
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from eval_exp_faz_004_medsam_baseline import apply_holm_correction, save_fig_both


def read_json(p: Path) -> dict[str, Any] | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def read_csv_rows(p: Path) -> list[dict[str, str]]:
    if not p.is_file():
        return []
    with p.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmt(v: Any, digits: int = 4) -> str:
    if v is None or v == "":
        return "null"
    return f"{float(v):.{digits}f}"


def paired_ablation_stats(
    name_a: str, rows_a: list[dict[str, str]], name_b: str, rows_b: list[dict[str, str]], seed: int = 42, n_boot: int = 2000
) -> dict[str, Any]:
    assert [r["case_id"] for r in rows_a] == [r["case_id"] for r in rows_b]
    da = np.array([float(r["dice"]) for r in rows_a])
    db = np.array([float(r["dice"]) for r in rows_b])
    ia = np.array([float(r["iou"]) for r in rows_a])
    ib = np.array([float(r["iou"]) for r in rows_b])
    dd, di = da - db, ia - ib

    # HD95 paired on jointly valid cases
    hd_pairs = [
        (float(ra["hd95"]), float(rb["hd95"]))
        for ra, rb in zip(rows_a, rows_b)
        if ra.get("hd95") not in (None, "") and rb.get("hd95") not in (None, "")
    ]
    hd_diff = np.array([a - b for a, b in hd_pairs]) if hd_pairs else np.array([])

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(dd), size=(n_boot, len(dd)))
    d_lo, d_hi = np.percentile(dd[idx].mean(axis=1), [2.5, 97.5])
    i_lo, i_hi = np.percentile(di[idx].mean(axis=1), [2.5, 97.5])
    if len(hd_diff) > 0:
        hidx = rng.integers(0, len(hd_diff), size=(n_boot, len(hd_diff)))
        h_lo, h_hi = np.percentile(hd_diff[hidx].mean(axis=1), [2.5, 97.5])
        h_mean = round(float(hd_diff.mean()), 4)
    else:
        h_mean, h_lo, h_hi = None, None, None

    try:
        p_d = float(wilcoxon(dd, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        p_d = None
    try:
        p_i = float(wilcoxon(di, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        p_i = None

    return {
        "comparison": f"{name_a} vs {name_b}",
        "n_cases": len(dd),
        "dice_mean_diff": round(float(dd.mean()), 6),
        "dice_ci95_lo": round(float(d_lo), 6),
        "dice_ci95_hi": round(float(d_hi), 6),
        "iou_mean_diff": round(float(di.mean()), 6),
        "iou_ci95_lo": round(float(i_lo), 6),
        "iou_ci95_hi": round(float(i_hi), 6),
        "hd95_mean_diff": h_mean,
        "hd95_ci95_lo": round(float(h_lo), 4) if h_lo is not None else None,
        "hd95_ci95_hi": round(float(h_hi), 4) if h_hi is not None else None,
        "hd95_valid_pairs": len(hd_pairs),
        "dice_n_improved": int(np.sum(dd > 1e-12)),
        "dice_n_worsened": int(np.sum(dd < -1e-12)),
        "dice_n_tied": int(np.sum(np.abs(dd) <= 1e-12)),
        "wilcoxon_p_dice_raw": p_d,
        "wilcoxon_p_iou_raw": p_i,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate OCTA-500 FAZ prompt & strict ablation results.")
    p.add_argument("--exp-root", type=Path, default=Path("/root/cv-work-sam-octa/failover/FAZ_3M"))
    args = p.parse_args()
    root = args.exp_root

    s001 = read_json(root / "EXP-FAZ-001" / "summary.json")
    s003 = read_json(root / "EXP-FAZ-003-MEDSAM-JOINT" / "summary.json")
    s004 = read_json(root / "EXP-FAZ-004-MEDSAM-BASELINE" / "summary.json")
    s005 = read_json(root / "EXP-FAZ-005-MEDSAM-AUTOBOX" / "summary.json")
    s006 = read_json(root / "EXP-FAZ-006-MEDSAM-ORACLE" / "summary.json")
    s007 = read_json(root / "EXP-FAZ-007-DECODER-ONLY" / "summary.json")
    s008 = read_json(root / "EXP-FAZ-008-LORA-R8" / "summary.json")
    s009 = read_json(root / "EXP-FAZ-009-JOINT-DICE" / "summary.json")

    r003 = read_csv_rows(root / "EXP-FAZ-003-MEDSAM-JOINT" / "per_sample.csv")
    r007 = read_csv_rows(root / "EXP-FAZ-007-DECODER-ONLY" / "per_sample.csv")
    r008 = read_csv_rows(root / "EXP-FAZ-008-LORA-R8" / "per_sample.csv")
    r009 = read_csv_rows(root / "EXP-FAZ-009-JOINT-DICE" / "per_sample.csv")

    paired_list = []
    if r009 and r007:
        paired_list.append(paired_ablation_stats("EXP-009 (Joint-Dice)", r009, "EXP-007 (Decoder-Only)", r007))
    if r009 and r008:
        paired_list.append(paired_ablation_stats("EXP-009 (Joint-Dice)", r009, "EXP-008 (LoRA-r8)", r008))
    if r003 and r009:
        paired_list.append(paired_ablation_stats("EXP-003 (Joint-BCE+Dice)", r003, "EXP-009 (Joint-Dice)", r009))
    apply_holm_correction(paired_list, "wilcoxon_p_dice_raw", "wilcoxon_p_dice_holm")
    apply_holm_correction(paired_list, "wilcoxon_p_iou_raw", "wilcoxon_p_iou_holm")

    if paired_list:
        csv_p = root / "ablation_paired_statistics.csv"
        with csv_p.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(paired_list[0].keys()))
            w.writeheader()
            w.writerows(paired_list)

    # --- Generate 5 Pure-Statistical Figures ---
    fig_dir = root / "ablation_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11.5, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 1: Prompt protocol comparison (004A, 004B, 005, 006)
    if s004 and s005 and s006:
        m_list = [
            ("004A\nZero-Prompt", s004["EXP-FAZ-004A_zero_prompt"]["thr_0.80_primary"]),
            ("004B\nFull-Box", s004["EXP-FAZ-004B_full_box"]["thr_0.80"]),
            ("005\nAuto-Box", s005["metrics_case_level"]),
            ("006\nOracle-Box*", s006["metrics_case_level"]),
        ]
        fig, ax = plt.subplots(figsize=(12.8, 7.2))
        x = np.arange(len(m_list))
        w = 0.34
        d_m = [m[1]["dice"]["mean"] for m in m_list]
        d_s = [m[1]["dice"]["std"] for m in m_list]
        i_m = [m[1]["iou"]["mean"] for m in m_list]
        i_s = [m[1]["iou"]["std"] for m in m_list]
        b1 = ax.bar(x - w/2, d_m, w, yerr=d_s, capsize=5, label="Dice", color="#2E86AB", edgecolor="black", linewidth=0.7)
        b2 = ax.bar(x + w/2, i_m, w, yerr=i_s, capsize=5, label="IoU", color="#E07A5F", edgecolor="black", linewidth=0.7)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.4f}", xy=(bar.get_x()+bar.get_width()/2, h), xytext=(0, 5),
                            textcoords="offset points", ha="center", va="bottom", fontweight="bold", fontsize=10)
        ax.set_xticks(x); ax.set_xticklabels([m[0] for m in m_list])
        ax.set_ylim(0, 1.12); ax.set_ylabel("Score (Test n=50, Threshold=0.80)")
        ax.set_title("Original MedSAM ViT-B Across Prompt Protocols (*Oracle Uses Test GT Box)")
        ax.legend(loc="upper left"); ax.grid(axis="y", alpha=0.25)
        save_fig_both(fig, fig_dir / "fig1_prompt_comparison")

    # Fig 2: Strict Ablation Dice & IoU (004A, 007, 008, 009, 003)
    if s004 and s007 and s008 and s009 and s003:
        ab_list = [
            ("004A\nOriginal\n(Ref)", s004["EXP-FAZ-004A_zero_prompt"]["thr_0.80_primary"]),
            ("007\nDecoder-Only\n(Dice)", s007["metrics_case_level"]),
            ("008\nLoRA r=8\n(Dice)", s008["metrics_case_level"]),
            ("009\nJoint LoRA\n(Dice)", s009["metrics_case_level"]),
            ("003\nJoint LoRA\n(BCE+Dice)", s003["metrics_case_level"]),
        ]
        fig, ax = plt.subplots(figsize=(12.8, 7.2))
        x = np.arange(len(ab_list)); w = 0.34
        b1 = ax.bar(x - w/2, [a[1]["dice"]["mean"] for a in ab_list], w, yerr=[a[1]["dice"]["std"] for a in ab_list], capsize=5, label="Dice", color="#2E86AB", edgecolor="black", linewidth=0.7)
        b2 = ax.bar(x + w/2, [a[1]["iou"]["mean"] for a in ab_list], w, yerr=[a[1]["iou"]["std"] for a in ab_list], capsize=5, label="IoU", color="#E07A5F", edgecolor="black", linewidth=0.7)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.4f}", xy=(bar.get_x()+bar.get_width()/2, h), xytext=(0, 5),
                            textcoords="offset points", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
        ax.axhline(0.90, color="#2A9D8F", linestyle="--", label="Target Dice (0.90)")
        ax.set_xticks(x); ax.set_xticklabels([a[0] for a in ab_list])
        ax.set_ylim(0, 1.10); ax.set_ylabel("Score (Test n=50, Zero-Prompt, Threshold=0.80)")
        ax.set_title("Controlled Ablation Study on MedSAM ViT-B (80 Epochs, Seed=42)")
        ax.legend(loc="lower right"); ax.grid(axis="y", alpha=0.25)
        save_fig_both(fig, fig_dir / "fig2_ablation_dice_iou")

        # Fig 3: Trainable Params vs Test Dice Scatter
        fig, ax = plt.subplots(figsize=(12.8, 7.2))
        pts = [
            ("008 LoRA-r8", s008["trainable_params"], s008["metrics_case_level"]["dice"]["mean"], "#2E86AB"),
            ("007 Decoder-Only", s007["trainable_params"], s007["metrics_case_level"]["dice"]["mean"], "#F4A261"),
            ("009 Joint-Dice", s009["trainable_params"], s009["metrics_case_level"]["dice"]["mean"], "#2A9D8F"),
            ("003 Joint-BCE+Dice", s003["trainable_params"], s003["metrics_case_level"]["dice"]["mean"], "#E76F51"),
        ]
        if s001:
            pts.append(("001 SAM-ViT-H (Ref)", s001["trainable_params"], s001["metrics_case_level"]["dice"]["mean"], "#6C5CE7"))
        for lbl, tp, dm, col in pts:
            ax.scatter(tp, dm, s=180, color=col, edgecolor="black", zorder=3)
            ax.annotate(f"{lbl}\n({tp/1e6:.2f}M, {dm:.4f})", xy=(tp, dm), xytext=(8, 6), textcoords="offset points", fontsize=10)
        ax.set_xscale("log")
        ax.set_xlabel("Trainable Parameters (Log Scale)")
        ax.set_ylabel("Test Mean Dice (n=50, Threshold=0.80)")
        ax.set_title("Parameter Efficiency: Trainable Parameters vs. Zero-Prompt Test Dice")
        ax.grid(alpha=0.3)
        save_fig_both(fig, fig_dir / "fig3_params_vs_dice")

        # Fig 4: Training & Validation Curves (007, 008, 009, 003)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.0))
        curve_specs = [
            ("007 Decoder-Only", root / "EXP-FAZ-007-DECODER-ONLY" / "training_history.csv", "#F4A261"),
            ("008 LoRA r=8", root / "EXP-FAZ-008-LORA-R8" / "training_history.csv", "#2E86AB"),
            ("009 Joint-Dice", root / "EXP-FAZ-009-JOINT-DICE" / "training_history.csv", "#2A9D8F"),
            ("003 Joint-BCE+Dice", root / "EXP-FAZ-003-MEDSAM-JOINT" / "training_history.csv", "#E76F51"),
        ]
        for lbl, hp, col in curve_specs:
            rows = read_csv_rows(hp)
            if not rows:
                continue
            ax1.plot([int(r["epoch"]) for r in rows], [float(r["train_loss_mean"]) for r in rows], label=lbl, color=col, linewidth=1.8)
            ve = [int(r["epoch"]) for r in rows if r.get("val_dice_080")]
            vd = [float(r["val_dice_080"]) for r in rows if r.get("val_dice_080")]
            ax2.plot(ve, vd, marker="o", markersize=4, label=lbl, color=col, linewidth=1.8)
        ax1.set_title("Training Loss"); ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.legend(); ax1.grid(alpha=0.25)
        ax2.set_title("Validation Dice (n=10, thr=0.80)"); ax2.set_xlabel("Epoch"); ax2.set_ylabel("Val Dice"); ax2.legend(loc="lower right"); ax2.grid(alpha=0.25)
        fig.suptitle("80-Epoch Controlled Ablation Training & Validation Curves", fontsize=14)
        fig.tight_layout()
        save_fig_both(fig, fig_dir / "fig4_ablation_train_val_curves")

    # Fig 5: Paired Improvement Distributions (009-007, 009-008, 003-009)
    if r003 and r007 and r008 and r009:
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4))
        pairs_plot = [
            ("009 - 007 (Effect of LoRA)", r009, r007),
            ("009 - 008 (Effect of Decoder)", r009, r008),
            ("003 - 009 (Effect of BCE Loss)", r003, r009),
        ]
        for ax, (title, ra, rb) in zip(axes, pairs_plot):
            d = np.sort(np.array([float(a["dice"]) - float(b["dice"]) for a, b in zip(ra, rb)]))
            cols = ["#2A9D8F" if v > 0 else ("#E76F51" if v < 0 else "#95A5A6") for v in d]
            ax.bar(np.arange(len(d)), d, color=cols, width=0.85)
            ax.axhline(0.0, color="black", linewidth=0.9)
            ax.axhline(float(d.mean()), color="#264653", linestyle="--", label=f"Mean={d.mean():+.4f}")
            ax.set_title(title, fontsize=11.5); ax.set_xlabel("Sorted Test Cases"); ax.set_ylabel("Paired Δ Dice")
            ax.legend(loc="upper left", fontsize=10); ax.grid(axis="y", alpha=0.25)
        fig.suptitle("Per-Case Paired Dice Improvements Across Controlled Ablation Factors (n=50, thr=0.80)", fontsize=14)
        fig.tight_layout()
        save_fig_both(fig, fig_dir / "fig5_paired_improvements")

    # --- Write MEDSAM_FAZ_ABLATION_FINAL_REPORT.md ---
    def row_m(exp: str, summary: dict[str, Any] | None) -> tuple[str, str, str, str, str]:
        if not summary:
            return ("N/A",) * 5
        m = summary.get("metrics_case_level", summary)
        return (
            f"{fmt(m['dice']['mean'])} ± {fmt(m['dice']['std'])}",
            f"{fmt(m['iou']['mean'])} ± {fmt(m['iou']['std'])}",
            fmt(m["precision"]["mean"]),
            fmt(m["recall"]["mean"]),
            f"{fmt(m['hd95']['mean'], 2)} ({m['hd95']['valid_n']}/50)",
        )

    m004a = row_m("004A", s004["EXP-FAZ-004A_zero_prompt"]["thr_0.80_primary"] if s004 else None)
    m004b = row_m("004B", s004["EXP-FAZ-004B_full_box"]["thr_0.80"] if s004 else None)
    m005 = row_m("005", s005)
    m006 = row_m("006", s006)
    m007 = row_m("007", s007)
    m008 = row_m("008", s008)
    m009 = row_m("009", s009)
    m003 = row_m("003", s003)
    m001 = row_m("001", s001)

    md_lines = [
        "# OCTA-500 3M FAZ 提示协议对照与严格控制变量消融实验报告",
        "",
        f"> 自动生成时间 (UTC)：`{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`  ",
        "> 评价协议：项目统一评价契约 v1.3（`shared.metrics.evaluate`），50 例冻结测试集（`10451–10500`），2000× 病例级 Bootstrap（`seed=42`）。  ",
        "> **补充性研究披露**：现有 50 例测试集已在前期实验中评价过，本轮 `EXP-FAZ-005` 至 `EXP-FAZ-009` 属于补充性对照与严格消融研究；所有训练、选模与自动框选参均严格隔离测试集。",
        "",
        "## 表 1：原版 MedSAM 不同提示协议对比（阈值 `0.80`）",
        "",
        "| 实验 | 提示方式 | 使用测试GT | Dice | IoU | Precision | Recall | HD95 (px) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        f"| `004A` | 零提示 `(-100,-100)` | 否 | `{m004a[0]}` | `{m004a[1]}` | `{m004a[2]}` | `{m004a[3]}` | `{m004a[4]}` |",
        f"| `004B` | 全图框 `[0,0,1024,1024]` | 否 | `{m004b[0]}` | `{m004b[1]}` | `{m004b[2]}` | `{m004b[3]}` | `{m004b[4]}` |",
        f"| `005` | 自动定位框 (`{s005['selected_locator']['name'] if s005 else 'N/A'}`) | 否 | `{m005[0]}` | `{m005[1]}` | `{m005[2]}` | `{m005[3]}` | `{m005[4]}` |",
        f"| `006` | Oracle 紧致框 (0% 边距) | **是** | `{m006[0]}` | `{m006[1]}` | `{m006[2]}` | `{m006[3]}` | `{m006[4]}` |",
        "",
        "> 注：`EXP-FAZ-006` (`prompt_mode=oracle`, `uses_test_gt_for_prompt=true`) 仅用于区分定位困难与分割困难，不参与全自动模型排名，亦不作为全自动部署性能。",
        "",
        "## 表 2：严格控制变量消融实验（统一锚定 `EXP-FAZ-003`：80 轮、零提示、阈值 `0.80`）",
        "",
        "| 实验 | LoRA (`r=8,α=16`) | Decoder 训练 | BCE 损失 | Dice Loss | Dice | IoU | HD95 (px) |",
        "|---|---|---|---|---|---:|---:|---:|",
        f"| `004A` *(未训练参考)* | × | × | × | × | `{m004a[0]}` | `{m004a[1]}` | `{m004a[4]}` |",
        f"| `007` (`Decoder-Only`) | × | √ | × | √ | `{m007[0]}` | `{m007[1]}` | `{m007[4]}` |",
        f"| `008` (`LoRA-r8`) | √ | × | × | √ | `{m008[0]}` | `{m008[1]}` | `{m008[4]}` |",
        f"| `009` (`Joint-Dice`) | √ | √ | × | √ | `{m009[0]}` | `{m009[1]}` | `{m009[4]}` |",
        f"| `003` (`Joint-BCE+Dice`) | √ | √ | √ | √ | `{m003[0]}` | `{m003[1]}` | `{m003[4]}` |",
        "",
        "## 表 3：最终全自动模型性能与效率对比（阈值 `0.80`）",
        "",
        "| 方法 | 提示协议 | 可训练参数 | 总参数 | Test Dice | Test IoU | Test HD95 | 单图耗时 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        f"| Original MedSAM + Auto Box (`005`) | 自动定位框 | `0` | `93.7M` | `{m005[0]}` | `{m005[1]}` | `{m005[4]}` | `{s005['inference_time_ms']['mean'] if s005 else 'N/A'}` |",
        f"| MedSAM Decoder Only (`007`) | 全自动零提示 | `{s007['trainable_params'] if s007 else 'N/A'}` | `93.7M` | `{m007[0]}` | `{m007[1]}` | `{m007[4]}` | `{s007['inference_time_ms']['mean'] if s007 else 'N/A'}` |",
        f"| MedSAM LoRA Only r=8 (`008`) | 全自动零提示 | `{s008['trainable_params'] if s008 else 'N/A'}` | `94.0M` | `{m008[0]}` | `{m008[1]}` | `{m008[4]}` | `{s008['inference_time_ms']['mean'] if s008 else 'N/A'}` |",
        f"| MedSAM Joint LoRA + Dice (`009`) | 全自动零提示 | `{s009['trainable_params'] if s009 else 'N/A'}` | `94.0M` | `{m009[0]}` | `{m009[1]}` | `{m009[4]}` | `{s009['inference_time_ms']['mean'] if s009 else 'N/A'}` |",
        f"| **MedSAM Joint LoRA + BCE+Dice (`003`)** | 全自动零提示 | `{s003['trainable_params'] if s003 else 'N/A'}` | `94.0M` | `{m003[0]}` | `{m003[1]}` | `{m003[4]}` | `{s003['inference_time_ms']['mean'] if s003 else 'N/A'}` |",
        f"| SAM ViT-H + LoRA (`001`, 大模型参考) | 全自动零提示 | `{s001['trainable_params'] if s001 else 'N/A'}` | `641.7M` | `{m001[0]}` | `{m001[1]}` | `{m001[4]}` | `{s001['inference_time_ms']['mean'] if s001 else 'N/A'}` |",
        "",
        "## 表 4：严格消融配对统计分析（n=50，2000× Bootstrap，探索性 Wilcoxon-Holm）",
        "",
        "| 消融因素对比 | Δ Dice (95% CI) | Δ IoU (95% CI) | Δ HD95 (有效对数) | 提高/下降/持平 | Wilcoxon `p_holm` (Dice) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in paired_list:
        p_str = f"{r['wilcoxon_p_dice_holm']:.3e}" if r["wilcoxon_p_dice_holm"] is not None else "null"
        md_lines.append(
            f"| `{r['comparison']}` | `{r['dice_mean_diff']:+.4f}` `[{r['dice_ci95_lo']:+.4f}, {r['dice_ci95_hi']:+.4f}]` "
            f"| `{r['iou_mean_diff']:+.4f}` `[{r['iou_ci95_lo']:+.4f}, {r['iou_ci95_hi']:+.4f}]` "
            f"| `{fmt(r['hd95_mean_diff'], 2)}` (`{r['hd95_valid_pairs']}/50`) "
            f"| `{r['dice_n_improved']} / {r['dice_n_worsened']} / {r['dice_n_tied']}` | `{p_str}` |"
        )

    md_lines += [
        "",
        "## 表 5：训练资源与推理效率汇总",
        "",
        "| 实验 | 最优 Val Epoch | 训练耗时 (min) | 训练峰值显存 (GiB) | 推理峰值显存 (GiB) | 单图推理耗时 (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for lbl, sx in [
        ("005 Auto-Box", s005), ("006 Oracle", s006),
        ("007 Decoder-Only", s007), ("008 LoRA-r8", s008),
        ("009 Joint-Dice", s009), ("003 Joint-BCE+Dice", s003),
    ]:
        if not sx:
            continue
        t_min = f"{sx['total_train_sec']/60:.1f}" if "total_train_sec" in sx else "—"
        tr_mem = f"{sx.get('train_peak_memory_gib', sx.get('peak_memory_gib', '—'))}" if "total_train_sec" in sx else "—"
        inf_mem = f"{sx.get('infer_peak_memory_gib', '—')}"
        md_lines.append(
            f"| `{lbl}` | `{sx.get('best_val_checkpoint_epoch', '—')}` | `{t_min}` | `{tr_mem}` | `{inf_mem}` | `{sx['inference_time_ms']['mean']}` |"
        )

    md_lines += [
        "",
        "## 局限性与统计解释边界",
        "",
        "1. 全部统计检验仅针对当前冻结 50 例测试样本与单次 `seed=42` 训练结果，不夸大外部中心泛化或临床诊断结论。",
        "2. 若表 4 中任一消融对比（如 `003 vs 009`）出现负差值或无统计显著差异，均已如实保留，不做任何筛选或隐藏。",
        "3. `EXP-FAZ-005` 自动定位器使用了训练集标注统计先验（原版 MedSAM 权重保持冻结）；`EXP-FAZ-006` 使用测试 GT 生成 Oracle 框，仅用于拆解定位误差与分割误差。",
        "4. 当前 OSS `/workspace` 处于 EIO 状态，全部完整实验产物保存在 `/root/cv-work-sam-octa/failover/FAZ_3M/`（`LOCAL_COMPLETE_OSS_MIRROR_PENDING`）。",
    ]

    report_p = root / "MEDSAM_FAZ_ABLATION_FINAL_REPORT.md"
    report_p.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[AGGREGATE] Wrote {report_p} and 5 figures in {fig_dir}", flush=True)


if __name__ == "__main__":
    main()
