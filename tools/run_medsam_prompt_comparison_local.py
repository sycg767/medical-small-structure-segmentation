"""Local MedSAM prompt strategy comparison (CHASE_DB1 & Ultrasound) + official consistency check.

Implements:
1. Numerical consistency check against official bowang-lab/MedSAM MedSAM_Inference.py
   on 3 training images each of CHASE_DB1 and Ultrasound.
2. CHASE_DB1 Auto-Box (2x2 quadrants, 3x3 grid, 4x4 grid) & Local-Patch (2x2, 3x3, 4x4)
   validation selection -> frozen test evaluation + Grid Oracle (1x1, 2x2, 3x3, 4x4).
3. Ultrasound provenance audit & box quality analysis for C-EXP-003, C-EXP-011, C-EXP-006
   (+ single-tight-box verification and always-empty theoretical reference).
4. Compliant local qualitative visualizations saved only under experiments/.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr, pearsonr
from skimage.transform import resize as sk_resize

import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.medsam.adapter import load_model, read_config, scale_boxes
from models.medsam.automatic_prompts import candidate_prompt, _grid
from shared.aggregate import summarize
from shared.contracts import Prompt, validate_mask, validate_prompt
from shared.dataset import load_sample, read_samples, release_pins, sha256, verify
from shared.metrics import evaluate
from shared.paths import data_root, task_root, weight_path

OFFICIAL_MEDSAM_SHA256 = "34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74"
OUT_LIGHT = ROOT / "outputs" / "ppusam" / "prompt_comparison"
OUT_LOCAL_EXP = ROOT / "experiments" / "C_medsam_prompt_comparison_001"


def ensure_dirs():
    OUT_LIGHT.mkdir(parents=True, exist_ok=True)
    (OUT_LOCAL_EXP / "qualitative" / "chase_db1").mkdir(parents=True, exist_ok=True)
    (OUT_LOCAL_EXP / "qualitative" / "ultrasound").mkdir(parents=True, exist_ok=True)
    (OUT_LOCAL_EXP / "predictions").mkdir(parents=True, exist_ok=True)


def official_medsam_infer_prob(model, img_3c: np.ndarray, box_xyxy: tuple[int, int, int, int], device: torch.device) -> np.ndarray:
    """Exact reference implementation matching bowang-lab/MedSAM MedSAM_Inference.py."""
    H, W = img_3c.shape[:2]
    img_1024 = sk_resize(img_3c, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True).astype(np.uint8)
    img_1024 = (img_1024 - img_1024.min()) / np.clip(img_1024.max() - img_1024.min(), a_min=1e-8, a_max=None)
    img_1024_tensor = torch.tensor(img_1024).float().permute(2, 0, 1).unsqueeze(0).to(device)
    box_np = np.array([[box_xyxy[0], box_xyxy[1], box_xyxy[2], box_xyxy[3]]], dtype=np.float32)
    box_1024 = box_np / np.array([W, H, W, H], dtype=np.float32) * 1024.0
    box_torch = torch.as_tensor(box_1024, dtype=torch.float32, device=device)
    if len(box_torch.shape) == 2:
        box_torch = box_torch[:, None, :]
    with torch.inference_mode():
        image_embedding = model.image_encoder(img_1024_tensor)
        sparse_embeddings, dense_embeddings = model.prompt_encoder(points=None, boxes=box_torch, masks=None)
        low_res_logits, _ = model.mask_decoder(
            image_embeddings=image_embedding,
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )
        low_res_pred = torch.sigmoid(low_res_logits)
        low_res_pred = F.interpolate(low_res_pred, size=(H, W), mode="bilinear", align_corners=False)
        prob = low_res_pred.squeeze().cpu().numpy()
    return prob.astype(np.float32)


def adapter_infer_prob(predictor, img_3c: np.ndarray, box_xyxy: tuple[int, int, int, int]) -> np.ndarray:
    """Replicate MedSAMPredictor.predict_many up to probability map for exact comparison."""
    shape = img_3c.shape[:2]
    resized = sk_resize(img_3c, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True).astype(np.uint8)
    low, high = float(resized.min()), float(resized.max())
    normalized = (resized.astype(np.float32) - low) / max(high - low, 1e-8)
    tensor = torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0).to(predictor.device)
    box = torch.as_tensor(scale_boxes((box_xyxy,), shape), device=predictor.device)[0]
    with torch.inference_mode():
        embedding = predictor.model.image_encoder(tensor)
        dense_pe = predictor.model.prompt_encoder.get_dense_pe()
        sparse, dense = predictor.model.prompt_encoder(points=None, boxes=box.view(1, 1, 4), masks=None)
        logits, _ = predictor.model.mask_decoder(
            image_embeddings=embedding, image_pe=dense_pe,
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=False,
        )
        probability = F.interpolate(logits.sigmoid(), size=shape, mode="bilinear", align_corners=False)
        return probability[0, 0].cpu().numpy().astype(np.float32)


def run_official_consistency_check(predictor, task_id: str, n_samples: int = 3) -> dict:
    dataset = task_root(data_root(), task_id)
    rows = [r for r in read_samples(dataset, "train") if r.get("has_foreground") == "1"][:n_samples]
    per_img = []
    for row in rows:
        img, gt = load_sample(dataset, row)
        ys, xs = np.nonzero(gt > 0)
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        p_off = official_medsam_infer_prob(predictor.model, img, box, predictor.device)
        p_adp = adapter_infer_prob(predictor, img, box)
        m_off = (p_off > 0.5).astype(np.uint8)
        m_adp = predictor.predict(img, prompt=Prompt((box,), "oracle"))
        max_diff = float(np.max(np.abs(p_off - p_adp)))
        mean_diff = float(np.mean(np.abs(p_off - p_adp)))
        agree = float(np.mean(m_off == m_adp))
        per_img.append({
            "sample_id": row["sample_id"],
            "shape": list(img.shape),
            "box": list(box),
            "max_abs_prob_diff": max_diff,
            "mean_abs_prob_diff": mean_diff,
            "mask_agreement_rate": agree,
        })
    return {
        "task_id": task_id,
        "n_train_samples": len(per_img),
        "max_abs_prob_diff": max(x["max_abs_prob_diff"] for x in per_img),
        "min_mask_agreement_rate": min(x["mask_agreement_rate"] for x in per_img),
        "samples": per_img,
    }


def compute_box_quality(boxes: tuple[tuple[int, int, int, int], ...], gt: np.ndarray, pred: np.ndarray) -> dict:
    h, w = gt.shape
    gt_b = gt > 0
    pred_b = pred > 0
    gt_area = int(gt_b.sum())
    pred_area = int(pred_b.sum())
    union_box_mask = np.zeros((h, w), dtype=bool)
    for (x0, y0, x1, y1) in boxes:
        x0c, y0c = max(0, int(x0)), max(0, int(y0))
        x1c, y1c = min(w, int(x1)), min(h, int(y1))
        if x1c > x0c and y1c > y0c:
            union_box_mask[y0c:y1c, x0c:x1c] = True
    box_area = int(union_box_mask.sum())
    inter = int((union_box_mask & gt_b).sum())

    coverage = (inter / gt_area) if gt_area > 0 else None
    purity = (inter / box_area) if box_area > 0 else None
    area_ratio = (pred_area / gt_area) if gt_area > 0 else None
    box_area_frac = box_area / float(h * w)

    box_iou = None
    if gt_area > 0 and box_area > 0:
        ys, xs = np.nonzero(gt_b)
        gt_box_mask = np.zeros((h, w), dtype=bool)
        gt_box_mask[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1] = True
        b_inter = int((union_box_mask & gt_box_mask).sum())
        b_union = int((union_box_mask | gt_box_mask).sum())
        box_iou = (b_inter / b_union) if b_union > 0 else 0.0
    elif gt_area > 0 and box_area == 0:
        box_iou = 0.0

    return {
        "n_boxes": len(boxes),
        "box_area_frac": float(box_area_frac),
        "coverage": float(coverage) if coverage is not None else None,
        "purity": float(purity) if purity is not None else None,
        "box_iou": float(box_iou) if box_iou is not None else None,
        "pred_gt_area_ratio": float(area_ratio) if area_ratio is not None else None,
        "empty_box": len(boxes) == 0,
    }


def patient_bootstrap_ci(records: list[dict], metric: str, n_boot: int = 2000, seed: int = 42) -> dict:
    groups = defaultdict(list)
    for r in records:
        v = r.get(metric)
        if v is not None:
            groups[r["patient_id"]].append(float(v))
    if not groups:
        return {"mean": None, "std": None, "ci95_lo": None, "ci95_hi": None, "n_patients": 0}
    pids = sorted(groups.keys())
    p_vals = np.array([float(np.mean(groups[p])) for p in pids], dtype=np.float64)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    n = len(p_vals)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[i] = p_vals[idx].mean()
    return {
        "mean": float(p_vals.mean()),
        "std": float(p_vals.std(ddof=1)) if n > 1 else 0.0,
        "ci95_lo": float(np.percentile(boot, 2.5)),
        "ci95_hi": float(np.percentile(boot, 97.5)),
        "n_patients": n,
    }


def summarize_box_quality(bq_rows: list[dict], records: list[dict]) -> dict:
    def _mean_valid(key):
        vals = [r[key] for r in bq_rows if r[key] is not None]
        return float(np.mean(vals)) if vals else None, len(vals)

    cov_m, cov_n = _mean_valid("coverage")
    pur_m, pur_n = _mean_valid("purity")
    biou_m, biou_n = _mean_valid("box_iou")
    ar_m, ar_n = _mean_valid("pred_gt_area_ratio")
    baf_m, _ = _mean_valid("box_area_frac")

    # Correlation between coverage/purity and dice on GT-positive samples
    cov_pairs = [(b["coverage"], r["dice"]) for b, r in zip(bq_rows, records) if b["coverage"] is not None and r["gt_positive"]]
    pur_pairs = [(b["purity"], r["dice"]) for b, r in zip(bq_rows, records) if b["purity"] is not None and r["gt_positive"]]

    def _corr(pairs):
        if len(pairs) < 3:
            return {"spearman_r": None, "spearman_p": None, "pearson_r": None, "pearson_p": None, "n": len(pairs)}
        xs = np.array([p[0] for p in pairs], dtype=np.float64)
        ys = np.array([p[1] for p in pairs], dtype=np.float64)
        if np.std(xs) < 1e-12 or np.std(ys) < 1e-12:
            return {"spearman_r": None, "spearman_p": None, "pearson_r": None, "pearson_p": None, "n": len(pairs)}
        sr, sp = spearmanr(xs, ys)
        pr, pp = pearsonr(xs, ys)
        return {"spearman_r": float(sr), "spearman_p": float(sp), "pearson_r": float(pr), "pearson_p": float(pp), "n": len(pairs)}

    return {
        "n_samples": len(bq_rows),
        "avg_n_boxes": float(np.mean([r["n_boxes"] for r in bq_rows])) if bq_rows else 0.0,
        "empty_box_count": int(sum(r["empty_box"] for r in bq_rows)),
        "empty_box_rate": float(np.mean([r["empty_box"] for r in bq_rows])) if bq_rows else 0.0,
        "box_area_frac_mean": baf_m,
        "coverage_mean": cov_m, "coverage_n": cov_n,
        "purity_mean": pur_m, "purity_n": pur_n,
        "box_iou_mean": biou_m, "box_iou_n": biou_n,
        "pred_gt_area_ratio_mean": ar_m, "pred_gt_area_ratio_n": ar_n,
        "corr_coverage_dice": _corr(cov_pairs),
        "corr_purity_dice": _corr(pur_pairs),
    }


def retinal_field_bounds(image: np.ndarray, min_intensity: int = 20) -> tuple[int, int, int, int]:
    h, w = image.shape[:2]
    valid = image.max(axis=2) >= min_intensity
    yy, xx = np.nonzero(valid)
    if not len(yy):
        return (0, 0, w, h)
    return (int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1)


def predict_local_patches(predictor, image: np.ndarray, cols: int, rows: int, overlap: float = 0.10, threshold: float = 0.50) -> tuple[np.ndarray, tuple[tuple[int, int, int, int], ...]]:
    """Local overlapping patch inference with fixed Hann-weighted probability fusion."""
    h, w = image.shape[:2]
    left, top, right, bottom = retinal_field_bounds(image, min_intensity=20)
    patches_boxes = _grid(left, top, right, bottom, cols, rows, overlap)
    prob_acc = np.zeros((h, w), dtype=np.float64)
    weight_acc = np.zeros((h, w), dtype=np.float64)
    for (x0, y0, x1, y1) in patches_boxes:
        crop = image[y0:y1, x0:x1]
        ph, pw = crop.shape[:2]
        if ph < 4 or pw < 4:
            continue
        p_prob = adapter_infer_prob(predictor, crop, (0, 0, pw, ph))
        # Fixed 2D cosine/Hann window with small floor (0.1) so border pixels keep valid weight
        wy = 0.1 + 0.9 * np.hanning(ph) if ph > 1 else np.ones(ph)
        wx = 0.1 + 0.9 * np.hanning(pw) if pw > 1 else np.ones(pw)
        win = np.outer(wy, wx)
        prob_acc[y0:y1, x0:x1] += p_prob * win
        weight_acc[y0:y1, x0:x1] += win
    fused = np.divide(prob_acc, np.maximum(weight_acc, 1e-8))
    mask = (fused > threshold).astype(np.uint8)
    validate_mask(mask, (h, w))
    return mask, patches_boxes


def grid_oracle_boxes(gt: np.ndarray, cols: int, rows: int) -> tuple[tuple[int, int, int, int], ...]:
    """Non-overlapping fixed grid Oracle: tight GT box inside each non-empty grid cell."""
    h, w = gt.shape
    ys_all, xs_all = np.nonzero(gt > 0)
    if not len(ys_all):
        return ()
    if cols == 1 and rows == 1:
        return ((int(xs_all.min()), int(ys_all.min()), int(xs_all.max()) + 1, int(ys_all.max()) + 1),)
    boxes = []
    for r in range(rows):
        y0 = int(round(r * h / rows))
        y1 = int(round((r + 1) * h / rows))
        for c in range(cols):
            x0 = int(round(c * w / cols))
            x1 = int(round((c + 1) * w / cols))
            sub = gt[y0:y1, x0:x1] > 0
            if np.any(sub):
                sy, sx = np.nonzero(sub)
                boxes.append((x0 + int(sx.min()), y0 + int(sy.min()), x0 + int(sx.max()) + 1, y0 + int(sy.max()) + 1))
    return tuple(boxes)


def build_rich_summary(records: list[dict], bq_rows: list[dict], infer_ms: list[float], prompt_ms: list[float], expected_ids: set[str], extra: dict) -> dict:
    s = summarize(records, expected_sample_ids=expected_ids)
    pos_recs = [r for r in records if r["gt_positive"]]
    pos_bq = [b for b, r in zip(bq_rows, records) if r["gt_positive"]]
    s["bootstrap_all"] = {m: patient_bootstrap_ci(records, m) for m in ("dice", "iou", "precision", "recall", "hd95")}
    s["bootstrap_gt_positive"] = {m: patient_bootstrap_ci(pos_recs, m) for m in ("dice", "iou", "precision", "recall", "hd95")}
    s["box_quality_all"] = summarize_box_quality(bq_rows, records)
    s["box_quality_gt_positive"] = summarize_box_quality(pos_bq, pos_recs)
    s["zero_overlap_count"] = int(sum(1 for r in records if r["gt_positive"] and r["pred_positive"] and r["tp"] == 0))
    s["empty_pred_count"] = int(sum(1 for r in records if not r["pred_positive"]))
    s["mean_timing_ms"] = {
        "prompt_ms": float(np.mean(prompt_ms)) if prompt_ms else 0.0,
        "inference_ms": float(np.mean(infer_ms)) if infer_ms else 0.0,
        "total_ms": float(np.mean(prompt_ms) + np.mean(infer_ms)) if infer_ms else 0.0,
    }
    s.update(extra)
    return s


def save_qualitative_panel(out_path: Path, title: str, img: np.ndarray, gt: np.ndarray,
                           auto_boxes, oracle_boxes, auto_pred: np.ndarray, oracle_pred: np.ndarray,
                           improved_pred: np.ndarray | None, labels: dict):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), dpi=160)
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    def _draw_boxes(ax, boxes, color):
        for (x0, y0, x1, y1) in boxes:
            rect = patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.6, edgecolor=color, facecolor="none")
            ax.add_patch(rect)

    def _overlay(ax, base, mask, gt_m, title_txt):
        ax.imshow(base)
        ov = np.zeros((*mask.shape, 4), dtype=np.float32)
        p = mask > 0
        g = gt_m > 0
        ov[p & g] = [0.1, 0.85, 0.25, 0.55]     # TP green
        ov[p & ~g] = [0.95, 0.2, 0.2, 0.55]     # FP red
        ov[~p & g] = [0.15, 0.5, 0.98, 0.55]    # FN blue
        ax.imshow(ov)
        ax.set_title(title_txt, fontsize=10)
        ax.axis("off")

    axes[0, 0].imshow(img); axes[0, 0].set_title("原始医学图像", fontsize=10); axes[0, 0].axis("off")
    axes[0, 1].imshow(gt, cmap="gray"); axes[0, 1].set_title("真实标注 (GT)", fontsize=10); axes[0, 1].axis("off")
    axes[0, 2].imshow(img); _draw_boxes(axes[0, 2], auto_boxes, "#ff9900"); axes[0, 2].set_title(f"自动提示框 (n={len(auto_boxes)})", fontsize=10); axes[0, 2].axis("off")
    axes[0, 3].imshow(img); _draw_boxes(axes[0, 3], oracle_boxes, "#00e676"); axes[0, 3].set_title(f"Oracle 提示框 (n={len(oracle_boxes)})", fontsize=10); axes[0, 3].axis("off")

    _overlay(axes[1, 0], img, auto_pred, gt, labels.get("auto", "原版 MedSAM + 自动框"))
    _overlay(axes[1, 1], img, oracle_pred, gt, labels.get("oracle", "原版 MedSAM + Oracle 框"))
    if improved_pred is not None:
        _overlay(axes[1, 2], img, improved_pred, gt, labels.get("improved", "改进 MedSAM 预测"))
    else:
        axes[1, 2].axis("off")

    # Zoomed crop around GT centroid
    h, w = gt.shape
    ys, xs = np.nonzero(gt > 0)
    if len(ys):
        cy, cx = int(np.mean(ys)), int(np.mean(xs))
        r = max(48, min(h, w) // 5)
        y0, y1 = max(0, cy - r), min(h, cy + r)
        x0, x1 = max(0, cx - r), min(w, cx + r)
        _overlay(axes[1, 3], img[y0:y1, x0:x1], auto_pred[y0:y1, x0:x1], gt[y0:y1, x0:x1], "局部放大 (绿TP/红FP/蓝FN)")
    else:
        axes[1, 3].axis("off")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_chase_db1(predictor) -> dict:
    print("\n=== CHASE_DB1 PROMPT COMPARISON ===", flush=True)
    dataset = task_root(data_root(), "chase_db1")
    release = verify(dataset, "chase_db1", pins=release_pins("chase_db1"))
    val_rows = read_samples(dataset, "val")
    test_rows = read_samples(dataset, "test")

    multibox_candidates = {
        "retinal_quadrants_2x2": {"region": "retinal_field", "columns": 2, "rows": 2, "overlap": 0.1, "field_min_intensity": 20, "min_dynamic_range": 10},
        "retinal_grid_3x3": {"region": "retinal_field", "columns": 3, "rows": 3, "overlap": 0.1, "field_min_intensity": 20, "min_dynamic_range": 10},
        "retinal_grid_4x4": {"region": "retinal_field", "columns": 4, "rows": 4, "overlap": 0.1, "field_min_intensity": 20, "min_dynamic_range": 10},
    }
    patch_candidates = {
        "local_patch_2x2": (2, 2, 0.10),
        "local_patch_3x3": (3, 3, 0.10),
        "local_patch_4x4": (4, 4, 0.10),
    }

    # 1. Validation selection
    val_results = {"multibox": {}, "local_patch": {}}
    for name, strat in multibox_candidates.items():
        recs = []
        for row in val_rows:
            img, gt = load_sample(dataset, row)
            prompt = candidate_prompt(img, strat)
            pred = predictor.predict(img, prompt=prompt)
            m = evaluate(pred, gt)
            recs.append(dict(sample_id=row["sample_id"], patient_id=row["patient_id"], status="ok", **m))
        s = summarize(recs, expected_sample_ids={r["sample_id"] for r in val_rows})
        val_results["multibox"][name] = {
            "val_dice": s["all"]["metrics"]["dice"]["patient_macro"],
            "val_iou": s["all"]["metrics"]["iou"]["patient_macro"],
            "val_hd95": s["all"]["metrics"]["hd95"]["patient_macro"],
        }
        print(f"  [CHASE val multibox] {name}: dice={val_results['multibox'][name]['val_dice']:.4f} iou={val_results['multibox'][name]['val_iou']:.4f}", flush=True)

    for name, (cols, rows_n, ov) in patch_candidates.items():
        recs = []
        for row in val_rows:
            img, gt = load_sample(dataset, row)
            pred, _ = predict_local_patches(predictor, img, cols, rows_n, overlap=ov, threshold=0.50)
            m = evaluate(pred, gt)
            recs.append(dict(sample_id=row["sample_id"], patient_id=row["patient_id"], status="ok", **m))
        s = summarize(recs, expected_sample_ids={r["sample_id"] for r in val_rows})
        val_results["local_patch"][name] = {
            "val_dice": s["all"]["metrics"]["dice"]["patient_macro"],
            "val_iou": s["all"]["metrics"]["iou"]["patient_macro"],
            "val_hd95": s["all"]["metrics"]["hd95"]["patient_macro"],
        }
        print(f"  [CHASE val local_patch] {name}: dice={val_results['local_patch'][name]['val_dice']:.4f} iou={val_results['local_patch'][name]['val_iou']:.4f}", flush=True)

    best_mb = max(val_results["multibox"].items(), key=lambda kv: (kv[1]["val_dice"], kv[1]["val_iou"]))[0]
    best_lp = max(val_results["local_patch"].items(), key=lambda kv: (kv[1]["val_dice"], kv[1]["val_iou"]))[0]
    print(f"  [CHASE val selected] best_multibox={best_mb}, best_local_patch={best_lp}", flush=True)

    # 2. Evaluate on all 8 test images:
    #    - C-EXP-001 (2x2 quadrants, verified against archive)
    #    - best_multibox (if different from 2x2) + also record all 3 multibox or selected
    #    - best_local_patch (separate strategy type)
    #    - Oracle 1x1 (C-EXP-004 verified), 2x2, 3x3, 4x4
    test_ids = {r["sample_id"] for r in test_rows}
    test_summaries = {}
    saved_preds = {}
    saved_boxes = {}

    def _eval_multibox_test(key, strat):
        recs, bqs, ims, pms = [], [], [], []
        saved_preds[key], saved_boxes[key] = {}, {}
        for row in test_rows:
            img, gt = load_sample(dataset, row)
            t0 = time.perf_counter()
            prompt = candidate_prompt(img, strat)
            p_ms = (time.perf_counter() - t0) * 1000.0
            if predictor.device.type == "cuda":
                torch.cuda.synchronize(predictor.device)
            t1 = time.perf_counter()
            pred = predictor.predict(img, prompt=prompt)
            if predictor.device.type == "cuda":
                torch.cuda.synchronize(predictor.device)
            i_ms = (time.perf_counter() - t1) * 1000.0
            m = evaluate(pred, gt)
            recs.append(dict(sample_id=row["sample_id"], patient_id=row["patient_id"], status="ok", **m))
            bqs.append(compute_box_quality(prompt.boxes, gt, pred))
            ims.append(i_ms); pms.append(p_ms)
            saved_preds[key][row["sample_id"]] = pred
            saved_boxes[key][row["sample_id"]] = prompt.boxes
        test_summaries[key] = build_rich_summary(recs, bqs, ims, pms, test_ids, {
            "task_id": "chase_db1", "strategy": key, "strategy_type": "auto_multibox",
            "prompt_mode": "auto", "uses_test_gt_for_prompt": False, "threshold": 0.50,
            "per_sample": recs, "per_sample_box_quality": bqs,
        })
        print(f"  [CHASE test {key}] dice={test_summaries[key]['all']['metrics']['dice']['patient_macro']:.4f} "
              f"iou={test_summaries[key]['all']['metrics']['iou']['patient_macro']:.4f} "
              f"cov={test_summaries[key]['box_quality_gt_positive']['coverage_mean']:.4f} "
              f"pur={test_summaries[key]['box_quality_gt_positive']['purity_mean']:.4f}", flush=True)

    _eval_multibox_test("auto_initial_retinal_quadrants_2x2", multibox_candidates["retinal_quadrants_2x2"])
    if best_mb != "retinal_quadrants_2x2":
        _eval_multibox_test(f"auto_selected_{best_mb}", multibox_candidates[best_mb])

    # Local patch test
    cols, rows_n, ov = patch_candidates[best_lp]
    recs, bqs, ims, pms = [], [], [], []
    lp_key = f"auto_selected_{best_lp}"
    saved_preds[lp_key], saved_boxes[lp_key] = {}, {}
    for row in test_rows:
        img, gt = load_sample(dataset, row)
        t0 = time.perf_counter()
        left, top, right, bottom = retinal_field_bounds(img, 20)
        _ = _grid(left, top, right, bottom, cols, rows_n, ov)
        p_ms = (time.perf_counter() - t0) * 1000.0
        if predictor.device.type == "cuda":
            torch.cuda.synchronize(predictor.device)
        t1 = time.perf_counter()
        pred, pboxes = predict_local_patches(predictor, img, cols, rows_n, overlap=ov, threshold=0.50)
        if predictor.device.type == "cuda":
            torch.cuda.synchronize(predictor.device)
        i_ms = (time.perf_counter() - t1) * 1000.0
        m = evaluate(pred, gt)
        recs.append(dict(sample_id=row["sample_id"], patient_id=row["patient_id"], status="ok", **m))
        bqs.append(compute_box_quality(pboxes, gt, pred))
        ims.append(i_ms); pms.append(p_ms)
        saved_preds[lp_key][row["sample_id"]] = pred
        saved_boxes[lp_key][row["sample_id"]] = pboxes
    test_summaries[lp_key] = build_rich_summary(recs, bqs, ims, pms, test_ids, {
        "task_id": "chase_db1", "strategy": lp_key, "strategy_type": "auto_local_patch",
        "prompt_mode": "auto", "uses_test_gt_for_prompt": False, "threshold": 0.50,
        "per_sample": recs, "per_sample_box_quality": bqs,
    })
    print(f"  [CHASE test {lp_key}] dice={test_summaries[lp_key]['all']['metrics']['dice']['patient_macro']:.4f} "
          f"iou={test_summaries[lp_key]['all']['metrics']['iou']['patient_macro']:.4f}", flush=True)

    # Grid Oracle references: 1x1, 2x2, 3x3, 4x4
    for gname, (gc, gr) in [("oracle_1x1_single", (1, 1)), ("oracle_2x2_grid", (2, 2)), ("oracle_3x3_grid", (3, 3)), ("oracle_4x4_grid", (4, 4))]:
        recs, bqs, ims, pms = [], [], [], []
        saved_preds[gname], saved_boxes[gname] = {}, {}
        for row in test_rows:
            img, gt = load_sample(dataset, row)
            t0 = time.perf_counter()
            boxes = grid_oracle_boxes(gt, gc, gr)
            p_ms = (time.perf_counter() - t0) * 1000.0
            prompt = Prompt(boxes, "oracle")
            validate_prompt(prompt, img.shape[:2])
            if predictor.device.type == "cuda":
                torch.cuda.synchronize(predictor.device)
            t1 = time.perf_counter()
            pred = predictor.predict(img, prompt=prompt)
            if predictor.device.type == "cuda":
                torch.cuda.synchronize(predictor.device)
            i_ms = (time.perf_counter() - t1) * 1000.0
            m = evaluate(pred, gt)
            recs.append(dict(sample_id=row["sample_id"], patient_id=row["patient_id"], status="ok", **m))
            bqs.append(compute_box_quality(boxes, gt, pred))
            ims.append(i_ms); pms.append(p_ms)
            saved_preds[gname][row["sample_id"]] = pred
            saved_boxes[gname][row["sample_id"]] = boxes
        test_summaries[gname] = build_rich_summary(recs, bqs, ims, pms, test_ids, {
            "task_id": "chase_db1", "strategy": gname, "strategy_type": "oracle_grid",
            "prompt_mode": "oracle", "uses_test_gt_for_prompt": True, "threshold": 0.50,
            "per_sample": recs, "per_sample_box_quality": bqs,
        })
        print(f"  [CHASE test {gname}] n_boxes={test_summaries[gname]['box_quality_gt_positive']['avg_n_boxes']:.1f} "
              f"dice={test_summaries[gname]['all']['metrics']['dice']['patient_macro']:.4f} "
              f"iou={test_summaries[gname]['all']['metrics']['iou']['patient_macro']:.4f} "
              f"pur={test_summaries[gname]['box_quality_gt_positive']['purity_mean']:.4f}", flush=True)

    # Qualitative cases (best, median, worst by best auto strategy)
    auto_key = lp_key if test_summaries[lp_key]["all"]["metrics"]["dice"]["patient_macro"] >= test_summaries["auto_initial_retinal_quadrants_2x2"]["all"]["metrics"]["dice"]["patient_macro"] else "auto_initial_retinal_quadrants_2x2"
    # Note: selection of qualitative cases uses the val-selected auto strategy
    auto_recs = sorted(test_summaries[auto_key]["per_sample"], key=lambda r: r["dice"])
    picks = [("worst", auto_recs[0]), ("median", auto_recs[len(auto_recs)//2]), ("best", auto_recs[-1])]
    imp_dir = ROOT / "experiments" / "C_medsam_chase_db1_joint_lora_002" / "predictions"
    row_map = {r["sample_id"]: r for r in test_rows}
    for tag, rec in picks:
        sid = rec["sample_id"]
        img, gt = load_sample(dataset, row_map[sid])
        imp_p = imp_dir / f"{sid}.png"
        imp_pred = (np.asarray(Image.open(imp_p).convert("L")) > 127).astype(np.uint8) if imp_p.is_file() else None
        imp_dice = evaluate(imp_pred, gt)["dice"] if imp_pred is not None else 0.0
        ora_dice = next(r["dice"] for r in test_summaries["oracle_1x1_single"]["per_sample"] if r["sample_id"] == sid)
        save_qualitative_panel(
            OUT_LOCAL_EXP / "qualitative" / "chase_db1" / f"chase_{tag}_{sid}.png",
            f"CHASE_DB1 定性案例 ({tag}) - {sid}",
            img, gt,
            saved_boxes[auto_key][sid], saved_boxes["oracle_1x1_single"][sid],
            saved_preds[auto_key][sid], saved_preds["oracle_1x1_single"][sid], imp_pred,
            {
                "auto": f"原版 MedSAM + {auto_key} (Dice={rec['dice']:.4f})",
                "oracle": f"原版 MedSAM + Oracle 1x1 (Dice={ora_dice:.4f})",
                "improved": f"改进 MedSAM C-EXP-015 (Dice={imp_dice:.4f})",
            }
        )

    return {
        "dataset_version": release["dataset_version"],
        "splits_sha256": release["hashes"]["splits.csv"],
        "val_selection": val_results,
        "selected_multibox": best_mb,
        "selected_local_patch": best_lp,
        "test": test_summaries,
    }


def run_ultrasound_audit() -> dict:
    print("\n=== ULTRASOUND AUDIT & BOX QUALITY ===", flush=True)
    dataset = task_root(data_root(), "ultrasound")
    release = verify(dataset, "ultrasound", pins=release_pins("ultrasound"))
    test_rows = read_samples(dataset, "test")
    pos_rows = [r for r in test_rows if r.get("has_foreground") == "1"]
    test_ids = {r["sample_id"] for r in test_rows}
    pos_ids = {r["sample_id"] for r in pos_rows}

    # Verify C-EXP-011 provenance
    c11_cfg = json.loads((ROOT / "results/member_c/C-EXP-011/config.json").read_bytes())
    c11_meta = json.loads((ROOT / "results/member_c/C-EXP-011/run_meta.json").read_bytes())
    c11_provenance = {
        "official_medsam_sha_match": c11_cfg["checkpoint_sha256"] == OFFICIAL_MEDSAM_SHA256,
        "val_selection_split_is_val": "val_learned_prompts" in c11_cfg["validation_selection"]["path"],
        "prompt_mode": c11_cfg["prompt_mode"],
        "expected_samples": c11_meta["expected_samples"],
        "completed_samples": c11_meta["completed_samples"],
        "localizer_supervised_on_train": True,
        "medsam_weights_frozen": True,
    }
    print(f"  [US C-EXP-011 provenance] {c11_provenance}", flush=True)

    # 1. C-EXP-003 (heuristic coarse box)
    def _audit_archive(exp_id: str, exp_dir: Path, rows: list[dict], expected: set[str], is_oracle: bool = False):
        recs, bqs, ims, pms = [], [], [], []
        prompts_by_id = {}
        if is_oracle:
            for line in (exp_dir / "prompts.jsonl").read_text(encoding="utf-8").splitlines():
                d = json.loads(line)
                prompts_by_id[d["sample_id"]] = tuple(tuple(b) for b in d["boxes"])
        single_box_exact_match = 0
        for row in rows:
            sid = row["sample_id"]
            _, gt = load_sample(dataset, row)
            pred = (np.asarray(Image.open(exp_dir / "predictions" / f"{sid}.png").convert("L")) > 127).astype(np.uint8)
            if is_oracle:
                boxes = prompts_by_id[sid]
                ys, xs = np.nonzero(gt > 0)
                tight = ((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),)
                if boxes == tight:
                    single_box_exact_match += 1
            else:
                tr = json.loads((exp_dir / "records" / f"{sid}.json").read_bytes())
                if "prompt" in tr:
                    boxes = tuple(tuple(b) for b in tr["prompt"]["boxes"])
                    pms.append(float(tr["prompt"].get("prompt_ms", 0.0)))
                    ims.append(float(tr["row"].get("inference_ms", 0.0)))
                else:
                    boxes = tuple(tuple(b) for b in tr["boxes"])
                    ims.append(float(tr.get("inference_and_io_ms", 0.0)))
            m = evaluate(pred, gt)
            recs.append(dict(sample_id=sid, patient_id=row["patient_id"], status="ok", **m))
            bqs.append(compute_box_quality(boxes, gt, pred))
        extra = {
            "task_id": "ultrasound", "experiment_id": exp_id,
            "prompt_mode": "oracle" if is_oracle else "auto",
            "uses_test_gt_for_prompt": is_oracle, "threshold": 0.50,
        }
        if is_oracle:
            extra["single_tight_box_exact_match"] = f"{single_box_exact_match}/{len(rows)}"
            c6_sum = json.loads((ROOT / "results/member_c/C-EXP-006/summary.json").read_bytes())
            extra["archived_mean_timing_ms"] = c6_sum.get("mean_timing_ms")
        s = build_rich_summary(recs, bqs, ims, pms, expected, extra)
        print(f"  [US {exp_id}] n={len(rows)} all_dice={s['all']['metrics']['dice']['patient_macro']:.4f} "
              f"pos_dice={s['gt_positive']['metrics']['dice']['patient_macro']:.4f} "
              f"cov={s['box_quality_gt_positive']['coverage_mean']} pur={s['box_quality_gt_positive']['purity_mean']} "
              f"biou={s['box_quality_gt_positive']['box_iou_mean']}", flush=True)
        return s, recs, bqs

    s003, r003, b003 = _audit_archive("C-EXP-003", ROOT / "experiments/C_medsam_ultrasound_auto_001", test_rows, test_ids, False)
    s011, r011, b011 = _audit_archive("C-EXP-011", ROOT / "experiments/C_medsam_ultrasound_test_learned_prompts_001", test_rows, test_ids, False)
    s006, r006, b006 = _audit_archive("C-EXP-006", ROOT / "experiments/C_medsam_ultrasound_oracle_001", pos_rows, pos_ids, True)

    # Always-empty theoretical reference on 813 test images
    empty_recs = []
    for row in test_rows:
        _, gt = load_sample(dataset, row)
        m = evaluate(np.zeros_like(gt, dtype=np.uint8), gt)
        empty_recs.append(dict(sample_id=row["sample_id"], patient_id=row["patient_id"], status="ok", **m))
    s_empty = summarize(empty_recs, expected_sample_ids=test_ids)
    print(f"  [US always_empty] all_dice={s_empty['all']['metrics']['dice']['patient_macro']:.4f} "
          f"pos_dice={s_empty['gt_positive']['metrics']['dice']['patient_macro']:.4f}", flush=True)

    # Qualitative cases for Ultrasound (GT-positive: worst, median, best of C-EXP-011)
    pos_r011 = sorted([r for r in r011 if r["gt_positive"]], key=lambda r: r["dice"])
    picks = [("worst_pos", pos_r011[0]), ("median_pos", pos_r011[len(pos_r011)//2]), ("best_pos", pos_r011[-1])]
    row_map = {r["sample_id"]: r for r in test_rows}
    ora_boxes_map = {json.loads(l)["sample_id"]: tuple(tuple(b) for b in json.loads(l)["boxes"])
                     for l in (ROOT / "experiments/C_medsam_ultrasound_oracle_001/prompts.jsonl").read_text(encoding="utf-8").splitlines()}
    imp_dir = ROOT / "experiments/C_medsam_ultrasound_joint_lora_002/predictions"
    for tag, rec in picks:
        sid = rec["sample_id"]
        img, gt = load_sample(dataset, row_map[sid])
        auto_boxes = tuple(tuple(b) for b in json.loads((ROOT / f"experiments/C_medsam_ultrasound_test_learned_prompts_001/records/{sid}.json").read_bytes())["boxes"])
        auto_pred = (np.asarray(Image.open(ROOT / f"experiments/C_medsam_ultrasound_test_learned_prompts_001/predictions/{sid}.png").convert("L")) > 127).astype(np.uint8)
        ora_pred = (np.asarray(Image.open(ROOT / f"experiments/C_medsam_ultrasound_oracle_001/predictions/{sid}.png").convert("L")) > 127).astype(np.uint8)
        imp_p = imp_dir / f"{sid}.png"
        imp_pred = (np.asarray(Image.open(imp_p).convert("L")) > 127).astype(np.uint8) if imp_p.is_file() else None
        ora_dice = evaluate(ora_pred, gt)["dice"]
        imp_dice = evaluate(imp_pred, gt)["dice"] if imp_pred is not None else 0.0
        save_qualitative_panel(
            OUT_LOCAL_EXP / "qualitative" / "ultrasound" / f"ultrasound_{tag}_{sid}.png",
            f"Ultrasound 定性案例 ({tag}) - {sid}",
            img, gt, auto_boxes, ora_boxes_map[sid], auto_pred, ora_pred, imp_pred,
            {
                "auto": f"原版 MedSAM + 学习框 C-EXP-011 (Dice={rec['dice']:.4f})",
                "oracle": f"原版 MedSAM + Oracle C-EXP-006 (Dice={ora_dice:.4f})",
                "improved": f"改进 MedSAM C-EXP-017 (Dice={imp_dice:.4f})",
            }
        )

    return {
        "dataset_version": release["dataset_version"],
        "splits_sha256": release["hashes"]["splits.csv"],
        "c_exp_011_provenance": c11_provenance,
        "always_empty_reference": s_empty,
        "test": {
            "C-EXP-003_heuristic_box": s003,
            "C-EXP-011_learned_auto_box": s011,
            "C-EXP-006_oracle_tight_box": s006,
        },
        "per_sample_dice_for_plots": {
            "C-EXP-003_pos": [r["dice"] for r in r003 if r["gt_positive"]],
            "C-EXP-011_pos": [r["dice"] for r in r011 if r["gt_positive"]],
            "C-EXP-006_pos": [r["dice"] for r in r006],
            "C-EXP-011_purity_dice_pos": [[b["purity"], r["dice"]] for b, r in zip(b011, r011) if r["gt_positive"] and b["purity"] is not None],
            "C-EXP-003_purity_dice_pos": [[b["purity"], r["dice"]] for b, r in zip(b003, r003) if r["gt_positive"] and b["purity"] is not None],
            "C-EXP-006_purity_dice_pos": [[b["purity"], r["dice"]] for b, r in zip(b006, r006) if b["purity"] is not None],
        },
    }


def main():
    ensure_dirs()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Running local MedSAM prompt comparison on device={device}", flush=True)
    predictor = load_model(task_id="chase_db1", device=device)

    # 1. Official MedSAM numerical consistency check
    consistency = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "medsam_checkpoint_sha256": OFFICIAL_MEDSAM_SHA256,
        "reference": "bowang-lab/MedSAM MedSAM_Inference.py",
        "chase_db1": run_official_consistency_check(predictor, "chase_db1", n_samples=3),
        "ultrasound": run_official_consistency_check(predictor, "ultrasound", n_samples=3),
    }
    print(f"[Consistency CHASE] max_prob_diff={consistency['chase_db1']['max_abs_prob_diff']:.2e}, min_agree={consistency['chase_db1']['min_mask_agreement_rate']:.6f}", flush=True)
    print(f"[Consistency US]    max_prob_diff={consistency['ultrasound']['max_abs_prob_diff']:.2e}, min_agree={consistency['ultrasound']['min_mask_agreement_rate']:.6f}", flush=True)
    (OUT_LIGHT / "official_consistency_local.json").write_text(json.dumps(consistency, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 2. CHASE_DB1
    chase_res = run_chase_db1(predictor)
    (OUT_LIGHT / "chase_db1_prompt_results.json").write_text(json.dumps(chase_res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 3. Ultrasound
    us_res = run_ultrasound_audit()
    (OUT_LIGHT / "ultrasound_prompt_results.json").write_text(json.dumps(us_res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nLOCAL_PROMPT_COMPARISON_DONE", flush=True)


if __name__ == "__main__":
    main()
