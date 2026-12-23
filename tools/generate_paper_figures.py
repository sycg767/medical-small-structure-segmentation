"""Generate publication-grade figures (PNG 300 DPI + SVG) for the Jan 7 presentation & report.

Saves to Git-ignored `reports/figures/` (compliant with AGENTS.md Rule 7):
  1. fig1_three_stage_comparison.{png,svg}  - 3-stage All Dice evolution across 4 tasks + DRIVE
  2. fig2_mote_routing_heatmap.{png,svg}    - 4x4 unsupervised MoTE cross-modality expert routing heatmap
  3. fig3_qualitative_5datasets.png         - 5x5 qualitative panel (Original | GT | Native | SegMoTE | Error TP/FP/FN)
  4. fig4_failure_case_analysis.png         - Hard / failure case TP/FP/FN visual diagnosis
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from shared.contracts import Prompt
from shared.metrics import evaluate
from shared.paths import ROOT
from web.backend import octa500, segmote_service, services

OUT_DIR = ROOT / "reports" / "figures"

# Clean academic styling with Chinese font fallback on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180


def make_overlay(img: np.ndarray, mask: np.ndarray, color=(16, 230, 200), alpha=0.52) -> np.ndarray:
    out = img.astype(np.float32).copy()
    m = mask > 0
    for c in range(3):
        out[..., c] = np.where(m, out[..., c] * (1.0 - alpha) + color[c] * alpha, out[..., c])
    return np.clip(out, 0, 255).astype(np.uint8)


def make_error_map(img: np.ndarray, pred: np.ndarray, gt: np.ndarray, alpha=0.68) -> np.ndarray:
    """TP = Green, FP = Red, FN = Blue over dimmed grayscale background."""
    gray = np.mean(img.astype(np.float32), axis=-1, keepdims=True) * 0.55
    out = np.repeat(gray, 3, axis=-1)
    tp = (pred > 0) & (gt > 0)
    fp = (pred > 0) & (gt == 0)
    fn = (pred == 0) & (gt > 0)
    for mask_b, col in ((tp, (34, 211, 120)), (fp, (244, 63, 94)), (fn, (56, 189, 248))):
        for c in range(3):
            out[..., c] = np.where(mask_b, out[..., c] * (1.0 - alpha) + col[c] * alpha, out[..., c])
    return np.clip(out, 0, 255).astype(np.uint8)


def plot_fig1_three_stage() -> None:
    labels = ["CHASE_DB1\n(眼底血管)", "OCTA-500 3M\n(中心凹 FAZ)", "Ultrasound\n(超声神经, All)", "DRIVE 外部\n(零样本泛化)"]
    native = [0.1552, 0.8554, 0.1463, 0.2079]
    joint = [0.7483, 0.9739, 0.5868, 0.6873]
    segmote = [0.7555, 0.9746, 0.6901, 0.7180]

    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#FAFBFD")

    b1 = ax.bar(x - w, native, w, label="阶段 1：原版 MedSAM（冻结基线）", color="#94A3B8", edgecolor="#64748B", linewidth=0.8)
    b2 = ax.bar(x, joint, w, label="阶段 2：MedSAM + Joint-LoRA", color="#38BDF8", edgecolor="#0284C7", linewidth=0.8)
    b3 = ax.bar(x + w, segmote, w, label="阶段 3：Joint-LoRA + SegMoTE（无框主推）", color="#0D9488", edgecolor="#0F766E", linewidth=0.9)

    for bars, bold in ((b1, False), (b2, False), (b3, True)):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.014,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.8 if bold else 8.2,
                fontweight="bold" if bold else "normal",
                color="#0F766E" if bold else "#334155",
            )

    ax.set_ylim(0, 1.12)
    ax.set_ylabel("All Dice ↑", fontsize=11, fontweight="bold", color="#0F172A")
    ax.set_title("MedSAM 三阶段算法演进：核心基准与外部泛化性能对比", fontsize=13, fontweight="bold", pad=14, color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, color="#1E293B")
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="upper left", fontsize=9.2)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_three_stage_comparison.png", dpi=300)
    fig.savefig(OUT_DIR / "fig1_three_stage_comparison.svg")
    plt.close(fig)
    print("Saved fig1_three_stage_comparison.{png,svg}")


def plot_fig2_mote_routing() -> None:
    summary_path = ROOT / "results" / "member_c" / "EXP-SEGMOTE-001" / "test_summary.json"
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    order = [
        ("ultrasound", "Ultrasound\n(n=813)"),
        ("octa500_faz", "OCTA-500 3M\n(n=50)"),
        ("chase_db1", "CHASE_DB1\n(n=8)"),
        ("duke_dme", "Duke DME\n(n=22)"),
    ]
    mat = []
    counts_mat = []
    for tid, _ in order:
        cnt = np.array(data["test_results"][tid]["routing"]["expert_top1_counts"], dtype=np.float64)
        counts_mat.append(cnt.astype(int))
        mat.append(cnt / max(1.0, cnt.sum()) * 100.0)
    mat = np.array(mat)

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    fig.patch.set_facecolor("white")
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")

    ax.set_xticks(range(4))
    ax.set_xticklabels([f"Expert {i}" for i in range(4)], fontsize=10.5, fontweight="bold", color="#0F172A")
    ax.set_yticks(range(4))
    ax.set_yticklabels([lbl for _, lbl in order], fontsize=10, color="#0F172A")
    ax.set_title("MoTE 令牌级路由器在四模态测试集上的无监督自发分工（Top-1 占比 %）", fontsize=11.5, fontweight="bold", pad=12, color="#0F172A")

    for i in range(4):
        for j in range(4):
            val = mat[i, j]
            cnt = counts_mat[i][j]
            txt_color = "white" if val >= 55 else "#0F172A"
            ax.text(j, i, f"{val:.1f}%\n({cnt})", ha="center", va="center", fontsize=9.5, fontweight="bold" if val >= 50 else "normal", color=txt_color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("样本路由占比 (%)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_mote_routing_heatmap.png", dpi=300)
    fig.savefig(OUT_DIR / "fig2_mote_routing_heatmap.svg")
    plt.close(fig)
    print("Saved fig2_mote_routing_heatmap.{png,svg}")


def _infer_native_and_segmote(task_id: str, img: np.ndarray, gt: np.ndarray, device: str, model_task: str | None = None):
    m_task = model_task or task_id
    # Native MedSAM with auto-prompt
    img_uri = services.png_uri(img)
    img_b64 = img_uri.split(",", 1)[1]
    ap = services.run_auto_prompt(m_task, img_b64)
    boxes = tuple(tuple(b) for b in ap["boxes"])
    if m_task == octa500.OCTA_TASK_ID:
        pred_nat = octa500.predict_octa_native(img, Prompt(boxes, "auto"), device)
    else:
        res_nat = services._infer_medsam_native_fast(
            {"task": m_task, "model": "medsam", "image": img_b64, "boxes": ap["boxes"], "prompt_source": "auto"},
            device,
        )
        pred_nat = services.decode(res_nat["mask_png"].split(",", 1)[1], is_mask=True)

    pred_sm, _ = segmote_service.predict_segmote(img, task_id=m_task, device=device)
    m_nat = evaluate(pred_nat, gt)
    m_sm = evaluate(pred_sm, gt)
    return pred_nat, pred_sm, m_nat, m_sm


def plot_fig3_and_fig4(device: str) -> None:
    # Select representative samples across all 4 tasks + external DRIVE
    chase_s = services.load_dataset_sample("chase_db1", "Image_11L", "test")
    chase_img = services.decode(chase_s["image_b64"])
    chase_gt = services.decode(chase_s["gt_b64"], is_mask=True)

    octa_img, octa_gt, _ = octa500.load_octa_arrays("10488")

    # Find a positive ultrasound test sample
    us_list = services.get_dataset_samples("ultrasound", "test", 0, 100)["samples"]
    us_pos_id = next(s["sample_id"] for s in us_list if s["has_foreground"])
    us_s = services.load_dataset_sample("ultrasound", us_pos_id, "test")
    us_img = services.decode(us_s["image_b64"])
    us_gt = services.decode(us_s["gt_b64"], is_mask=True)

    # Find a positive Duke DME test sample
    dk_list = services.get_dataset_samples("duke_dme", "test", 0, 50)["samples"]
    dk_pos_id = next(s["sample_id"] for s in dk_list if s["has_foreground"])
    dk_s = services.load_dataset_sample("duke_dme", dk_pos_id, "test")
    dk_img = services.decode(dk_s["image_b64"])
    dk_gt = services.decode(dk_s["gt_b64"], is_mask=True)

    # External DRIVE sample 01
    drive_dir = ROOT / "datasets" / "DRIVE_external" / "test"
    with Image.open(drive_dir / "images" / "01_test.tif") as im:
        drv_img = np.asarray(im.convert("RGB"), dtype=np.uint8)
    with Image.open(drive_dir / "1st_manual" / "01_manual1.gif") as im:
        drv_gt = (np.asarray(im.convert("L"), dtype=np.uint8) > 127).astype(np.uint8)

    rows_spec = [
        ("CHASE_DB1\n(Image_11L)", "chase_db1", chase_img, chase_gt, "chase_db1"),
        ("OCTA-500 3M\n(Case 10488)", "octa500_faz", octa_img, octa_gt, "octa500_faz"),
        (f"Ultrasound\n({us_pos_id})", "ultrasound", us_img, us_gt, "ultrasound"),
        (f"Duke DME\n({dk_pos_id})", "duke_dme", dk_img, dk_gt, "duke_dme"),
        ("DRIVE 外部\n(01_test 零样本)", "drive", drv_img, drv_gt, "chase_db1"),
    ]

    col_titles = ["原始影像", "真实标注 (GT)", "原版 MedSAM", "Joint-LoRA + SegMoTE", "误差分布 (TP绿/FP红/FN蓝)"]
    fig, axes = plt.subplots(len(rows_spec), 5, figsize=(16.5, 16.0))
    fig.patch.set_facecolor("white")

    for r_idx, (row_lbl, tid, img, gt, model_task) in enumerate(rows_spec):
        pred_nat, pred_sm, m_nat, m_sm = _infer_native_and_segmote(tid, img, gt, device, model_task=model_task)
        panels = [
            (img, ""),
            ((gt * 255).astype(np.uint8), "GT"),
            (make_overlay(img, pred_nat, color=(251, 146, 60)), f"Dice {m_nat['dice']:.4f}"),
            (make_overlay(img, pred_sm, color=(20, 224, 198)), f"Dice {m_sm['dice']:.4f}"),
            (make_error_map(img, pred_sm, gt), f"HD95 {m_sm['hd95']:.1f}px" if m_sm["hd95"] is not None else "HD95 —"),
        ]
        for c_idx, (arr, badge) in enumerate(panels):
            ax = axes[r_idx, c_idx]
            if arr.ndim == 2:
                ax.imshow(arr, cmap="gray")
            else:
                ax.imshow(arr)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=11, fontweight="bold", pad=8, color="#0F172A")
            if c_idx == 0:
                ax.set_ylabel(row_lbl, fontsize=10, fontweight="bold", color="#0F172A", labelpad=8)
            if badge and c_idx >= 2:
                ax.text(
                    0.04, 0.94, badge, transform=ax.transAxes, ha="left", va="top",
                    fontsize=9, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#0F172A", alpha=0.78, edgecolor="none"),
                )

    fig.suptitle("四项医学影像任务与外部 DRIVE 零样本定性对比（原版 MedSAM vs Joint-LoRA + SegMoTE）", fontsize=14, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(OUT_DIR / "fig3_qualitative_5datasets.png", dpi=240)
    plt.close(fig)
    print("Saved fig3_qualitative_5datasets.png")

    # Fig 4: Hard / Failure case analysis (OCTA worst 10458, hard DRIVE 08_test, hard Duke DME)
    octa_hard_img, octa_hard_gt, _ = octa500.load_octa_arrays("10458")
    with Image.open(drive_dir / "images" / "08_test.tif") as im:
        drv_hard_img = np.asarray(im.convert("RGB"), dtype=np.uint8)
    with Image.open(drive_dir / "1st_manual" / "08_manual1.gif") as im:
        drv_hard_gt = (np.asarray(im.convert("L"), dtype=np.uint8) > 127).astype(np.uint8)

    hard_specs = [
        ("OCTA-500 最难病变眼\n(Case 10458)", "octa500_faz", octa_hard_img, octa_hard_gt, "octa500_faz"),
        ("DRIVE 暗光细血管\n(08_test 零样本)", "drive", drv_hard_img, drv_hard_gt, "chase_db1"),
        (f"Duke DME 极小积液\n({dk_pos_id})", "duke_dme", dk_img, dk_gt, "duke_dme"),
    ]
    fig, axes = plt.subplots(len(hard_specs), 4, figsize=(13.8, 9.8))
    fig.patch.set_facecolor("white")
    h_titles = ["原始影像", "真实标注 (GT)", "Joint-LoRA + SegMoTE 预测", "误差诊断 (TP绿 / FP红 / FN蓝)"]
    for r_idx, (lbl, tid, img, gt, m_task) in enumerate(hard_specs):
        _, pred_sm, _, m_sm = _infer_native_and_segmote(tid, img, gt, device, model_task=m_task)
        panels = [
            (img, ""),
            ((gt * 255).astype(np.uint8), ""),
            (make_overlay(img, pred_sm, color=(20, 224, 198)), f"Dice {m_sm['dice']:.4f}"),
            (make_error_map(img, pred_sm, gt), f"P={m_sm['precision']:.3f} R={m_sm['recall']:.3f}" if m_sm["precision"] is not None else "Empty"),
        ]
        for c_idx, (arr, badge) in enumerate(panels):
            ax = axes[r_idx, c_idx]
            ax.imshow(arr, cmap="gray" if arr.ndim == 2 else None)
            ax.set_xticks([]); ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(h_titles[c_idx], fontsize=10.8, fontweight="bold", pad=8)
            if c_idx == 0:
                ax.set_ylabel(lbl, fontsize=9.8, fontweight="bold", labelpad=8)
            if badge:
                ax.text(
                    0.04, 0.94, badge, transform=ax.transAxes, ha="left", va="top",
                    fontsize=9, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#0F172A", alpha=0.78, edgecolor="none"),
                )
    fig.suptitle("困难样本与失败案例误差分布分析（绿色=TP 命中，红色=FP 过分割，蓝色=FN 漏检）", fontsize=13.2, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.968])
    fig.savefig(OUT_DIR / "fig4_failure_case_analysis.png", dpi=240)
    plt.close(fig)
    print("Saved fig4_failure_case_analysis.png")


def main() -> None:
    import torch

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    plot_fig1_three_stage()
    plot_fig2_mote_routing()
    plot_fig3_and_fig4(device)
    print("ALL_FIGURES_DONE")


if __name__ == "__main__":
    main()
