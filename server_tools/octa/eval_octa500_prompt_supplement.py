"""OCTA-500 3M FAZ supplementary prompt comparison on JSRY PPU.

Performs:
1. Official bowang-lab/MedSAM MedSAM_Inference.py numerical consistency check on 3 train images
   (comparing official skimage resize order=3 anti_aliasing=True vs medsam_preprocess_1024 in 005/006).
2. Reuses & verifies EXP-FAZ-004B (Full Box), EXP-FAZ-005 (Auto Box), EXP-FAZ-006 (Oracle 0/5/10%).
3. Adds Oracle 20% margin sensitivity (using exact same official MedSAM ViT-B weights, strict=True).
4. Computes full Prompt Box Quality Metrics (Coverage, Purity, Box IoU, Pred/GT area ratio,
   failure rate, avg boxes, prompt time, Spearman/Pearson correlation with Dice) for all strategies.
5. Saves compliant qualitative cases (worst, median, best) ONLY on server under
   /root/cv-work-sam-octa/failover/PROMPT_COMPARISON/qualitative/ (never pulled to Windows).
"""

from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from skimage.transform import resize as sk_resize

CODE_DIR = Path("/root/cv-work-sam-octa/code")
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from eval_exp_faz_004_medsam_baseline import evaluate_prob_dict, load_native_medsam
from eval_exp_faz_005_006_prompts import (
    IMG_SIZE,
    expand_and_clip_box,
    infer_medsam_box_image_only,
    locate_adaptive_box_from_image,
    tight_box_xyxy,
)
from failover_io import atomic_write_file
from train_exp_faz_001 import OFFICIAL_SPLITS, load_case_gt_faz, load_case_image_3ch

DATASET_ROOT = Path("/root/cv-work-sam-octa/datasets/OCTA-500/OCTA_3M")
WEIGHTS_PATH = Path("/root/cv-work-sam-octa/inputs/medsam_vit_b.pth")
MEDSAM_SHA256 = "34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74"
DATASET_SHA256 = "1c3c265af820c021b7e7885cfd27adf55fb67d1d2dda4dd459456bbfae73702d"
FAILOVER_FAZ = Path("/root/cv-work-sam-octa/failover/FAZ_3M")
OUT_ROOT = Path("/root/cv-work-sam-octa/failover/PROMPT_COMPARISON")


def official_medsam_infer_prob_octa(model, img_3c: np.ndarray, box_xyxy, device) -> np.ndarray:
    img_hwc = np.transpose(img_3c, (1, 2, 0)) if img_3c.shape[0] == 3 else img_3c
    H, W = img_hwc.shape[:2]
    img_1024 = sk_resize(img_hwc, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True).astype(np.uint8)
    img_1024 = (img_1024 - img_1024.min()) / np.clip(img_1024.max() - img_1024.min(), a_min=1e-8, a_max=None)
    t_img = torch.tensor(img_1024).float().permute(2, 0, 1).unsqueeze(0).to(device)
    box_np = np.array([[box_xyxy[0], box_xyxy[1], box_xyxy[2], box_xyxy[3]]], dtype=np.float32)
    box_1024 = box_np / np.array([W, H, W, H], dtype=np.float32) * 1024.0
    box_torch = torch.as_tensor(box_1024, dtype=torch.float32, device=device)[:, None, :]
    with torch.inference_mode():
        emb = model.image_encoder(t_img)
        sp, dn = model.prompt_encoder(points=None, boxes=box_torch, masks=None)
        logits, _ = model.mask_decoder(
            image_embeddings=emb,
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sp,
            dense_prompt_embeddings=dn,
            multimask_output=False,
        )
        prob = F.interpolate(torch.sigmoid(logits), size=(H, W), mode="bilinear", align_corners=False)
        return prob[0, 0].cpu().numpy().astype(np.float32)


def compute_box_quality_single(box, gt: np.ndarray, pred: np.ndarray) -> dict:
    h, w = gt.shape
    gt_b = gt > 0
    pred_b = pred > 0
    gt_area = int(gt_b.sum())
    pred_area = int(pred_b.sum())
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    box_mask = np.zeros((h, w), dtype=bool)
    if x1 > x0 and y1 > y0:
        box_mask[y0:y1, x0:x1] = True
    box_area = int(box_mask.sum())
    inter = int((box_mask & gt_b).sum())

    ys, xs = np.nonzero(gt_b)
    gt_box_mask = np.zeros((h, w), dtype=bool)
    gt_box_mask[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1] = True
    b_inter = int((box_mask & gt_box_mask).sum())
    b_union = int((box_mask | gt_box_mask).sum())

    return {
        "n_boxes": 1 if box_area > 0 else 0,
        "box_area_frac": box_area / float(h * w),
        "coverage": (inter / gt_area) if gt_area > 0 else None,
        "purity": (inter / box_area) if box_area > 0 else None,
        "box_iou": (b_inter / b_union) if b_union > 0 else 0.0,
        "pred_gt_area_ratio": (pred_area / gt_area) if gt_area > 0 else None,
        "empty_box": box_area == 0,
    }


def summarize_bq(bq_rows: list[dict], dices: list[float]) -> dict:
    def _m(k):
        vals = [r[k] for r in bq_rows if r[k] is not None]
        return float(np.mean(vals)) if vals else None, len(vals)

    def _corr(xs, ys):
        if len(xs) < 3 or np.std(xs) < 1e-12 or np.std(ys) < 1e-12:
            return {"spearman_r": None, "spearman_p": None, "pearson_r": None, "pearson_p": None, "n": len(xs)}
        sr, sp = spearmanr(xs, ys)
        pr, pp = pearsonr(xs, ys)
        return {"spearman_r": float(sr), "spearman_p": float(sp), "pearson_r": float(pr), "pearson_p": float(pp), "n": len(xs)}

    cov_m, cov_n = _m("coverage")
    pur_m, pur_n = _m("purity")
    biou_m, biou_n = _m("box_iou")
    ar_m, ar_n = _m("pred_gt_area_ratio")
    baf_m, _ = _m("box_area_frac")
    cov_xs = [r["coverage"] for r in bq_rows if r["coverage"] is not None]
    pur_xs = [r["purity"] for r in bq_rows if r["purity"] is not None]
    return {
        "n_samples": len(bq_rows),
        "avg_n_boxes": float(np.mean([r["n_boxes"] for r in bq_rows])),
        "empty_box_count": int(sum(r["empty_box"] for r in bq_rows)),
        "empty_box_rate": float(np.mean([r["empty_box"] for r in bq_rows])),
        "box_area_frac_mean": baf_m,
        "coverage_mean": cov_m, "coverage_n": cov_n,
        "purity_mean": pur_m, "purity_n": pur_n,
        "box_iou_mean": biou_m, "box_iou_n": biou_n,
        "pred_gt_area_ratio_mean": ar_m, "pred_gt_area_ratio_n": ar_n,
        "corr_coverage_dice": _corr(cov_xs, dices),
        "corr_purity_dice": _corr(pur_xs, dices),
    }


def _dice_bin(p: np.ndarray, g: np.ndarray) -> float:
    pb, gb = p > 0, g > 0
    tp = int((pb & gb).sum())
    denom = int(pb.sum()) + int(gb.sum())
    return (2.0 * tp / denom) if denom > 0 else 1.0


def save_qual_octa(out_path: Path, title: str, img_3c: np.ndarray, gt: np.ndarray,
                   auto_box, ora_box, auto_pred: np.ndarray, ora_pred: np.ndarray, imp_pred: np.ndarray, labels: dict):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), dpi=160)

    def _box(ax, b, color):
        rect = patches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], linewidth=1.8, edgecolor=color, facecolor="none")
        ax.add_patch(rect)

    def _ov(ax, base, mask, g, t):
        ax.imshow(base)
        ov = np.zeros((*mask.shape, 4), dtype=np.float32)
        p, gb = mask > 0, g > 0
        ov[p & gb] = [0.1, 0.85, 0.25, 0.55]
        ov[p & ~gb] = [0.95, 0.2, 0.2, 0.55]
        ov[~p & gb] = [0.15, 0.5, 0.98, 0.55]
        ax.imshow(ov)
        ax.set_title(t, fontsize=10)
        ax.axis("off")

    img_hwc = np.transpose(img_3c, (1, 2, 0)) if img_3c.shape[0] == 3 else img_3c
    vis = img_hwc[:, :, 1]
    vis_rgb = np.stack([vis, vis, vis], axis=-1)
    axes[0, 0].imshow(vis_rgb); axes[0, 0].set_title("OCTA(ILM_OPL)", fontsize=10); axes[0, 0].axis("off")
    axes[0, 1].imshow(gt, cmap="gray"); axes[0, 1].set_title("GT_FAZ", fontsize=10); axes[0, 1].axis("off")
    axes[0, 2].imshow(vis_rgb); _box(axes[0, 2], auto_box, "#ff9900"); axes[0, 2].set_title("Auto Box", fontsize=10); axes[0, 2].axis("off")
    axes[0, 3].imshow(vis_rgb); _box(axes[0, 3], ora_box, "#00e676"); axes[0, 3].set_title("Oracle Box (0%)", fontsize=10); axes[0, 3].axis("off")

    _ov(axes[1, 0], vis_rgb, auto_pred, gt, labels["auto"])
    _ov(axes[1, 1], vis_rgb, ora_pred, gt, labels["oracle"])
    _ov(axes[1, 2], vis_rgb, imp_pred, gt, labels["improved"])

    ys, xs = np.nonzero(gt > 0)
    cy, cx = int(np.mean(ys)), int(np.mean(xs))
    r = 64
    y0, y1 = max(0, cy - r), min(gt.shape[0], cy + r)
    x0, x1 = max(0, cx - r), min(gt.shape[1], cx + r)
    _ov(axes[1, 3], vis_rgb[y0:y1, x0:x1], auto_pred[y0:y1, x0:x1], gt[y0:y1, x0:x1], "Zoom Auto Pred (G:TP R:FP B:FN)")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "qualitative").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = load_native_medsam(WEIGHTS_PATH, Path("/root/cv-work-sam-octa/code/SAM-OCTA-extend"), device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable_params == 0, f"Expected 0 trainable params, got {trainable_params}"

    train_cids = OFFICIAL_SPLITS["train"]
    test_cids = OFFICIAL_SPLITS["test"]

    # 1. Official MedSAM numerical consistency check on 3 train images
    cons_samples = []
    for cid in train_cids[:3]:
        img = load_case_image_3ch(DATASET_ROOT, cid)
        gt = load_case_gt_faz(DATASET_ROOT, cid)
        box = tight_box_xyxy(gt)
        p_off = official_medsam_infer_prob_octa(model, img, box, device)
        p_our, _ = infer_medsam_box_image_only(model, img, box, device)
        m_off_80 = (p_off > 0.80).astype(np.uint8)
        m_our_80 = (p_our > 0.80).astype(np.uint8)
        m_off_50 = (p_off > 0.50).astype(np.uint8)
        m_our_50 = (p_our > 0.50).astype(np.uint8)
        cons_samples.append({
            "case_id": str(cid),
            "box": [float(v) for v in box],
            "max_abs_prob_diff_skimage_vs_torch_bilinear": float(np.max(np.abs(p_off - p_our))),
            "mean_abs_prob_diff_skimage_vs_torch_bilinear": float(np.mean(np.abs(p_off - p_our))),
            "mask_agreement_thr080": float(np.mean(m_off_80 == m_our_80)),
            "mask_agreement_thr050": float(np.mean(m_off_50 == m_our_50)),
        })
    consistency = {
        "task_id": "octa500_3m_faz",
        "medsam_checkpoint_sha256": MEDSAM_SHA256,
        "dataset_sha256": DATASET_SHA256,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "note": "Compares official MedSAM_Inference.py (skimage resize order=3 anti_aliasing=True) vs medsam_preprocess_1024 (F.interpolate bilinear)",
        "max_abs_prob_diff": max(x["max_abs_prob_diff_skimage_vs_torch_bilinear"] for x in cons_samples),
        "mean_abs_prob_diff": float(np.mean([x["mean_abs_prob_diff_skimage_vs_torch_bilinear"] for x in cons_samples])),
        "min_mask_agreement_thr080": min(x["mask_agreement_thr080"] for x in cons_samples),
        "min_mask_agreement_thr050": min(x["mask_agreement_thr050"] for x in cons_samples),
        "samples": cons_samples,
    }
    print(f"[OCTA Consistency] max_prob_diff={consistency['max_abs_prob_diff']:.4f} "
          f"mean_prob_diff={consistency['mean_abs_prob_diff']:.5f} "
          f"min_agree_080={consistency['min_mask_agreement_thr080']:.5f} "
          f"min_agree_050={consistency['min_mask_agreement_thr050']:.5f}", flush=True)

    # 2. Oracle 20% margin on all 50 test cases
    test_gts = {cid: load_case_gt_faz(DATASET_ROOT, cid) for cid in test_cids}
    ora20_probs, ora20_times, ora20_bq, ora20_dices = {}, [], [], []
    for cid in test_cids:
        img = load_case_image_3ch(DATASET_ROOT, cid)
        gt = test_gts[cid]
        box = expand_and_clip_box(tight_box_xyxy(gt), 0.20)
        prob, ms = infer_medsam_box_image_only(model, img, box, device)
        ora20_probs[cid] = prob
        ora20_times.append(ms)
        p80 = (prob > 0.80).astype(np.uint8)
        ora20_bq.append(compute_box_quality_single(box, gt, p80))
        ora20_dices.append(_dice_bin(p80, gt))

    _, ora20_80 = evaluate_prob_dict(ora20_probs, DATASET_ROOT, test_cids, 0.80)
    _, ora20_50 = evaluate_prob_dict(ora20_probs, DATASET_ROOT, test_cids, 0.50)
    ora20_summary = {
        "prompt_mode": "oracle",
        "uses_test_gt_for_prompt": True,
        "margin": 0.20,
        "thr080": ora20_80,
        "thr050": ora20_50,
        "box_quality_thr080": summarize_bq(ora20_bq, ora20_dices),
        "mean_infer_ms": float(np.mean(ora20_times)),
    }
    d80 = ora20_80.get("metrics", ora20_80)["dice"]["mean"]
    i80 = ora20_80.get("metrics", ora20_80)["iou"]["mean"]
    d50 = ora20_50.get("metrics", ora20_50)["dice"]["mean"]
    print(f"[OCTA Oracle 20%] thr080 dice={d80:.4f} iou={i80:.4f} thr050 dice={d50:.4f}", flush=True)

    # 3. Compute Box Quality on archived 004B, 005, 006 (0/5/10%)
    cfg005 = json.loads((FAILOVER_FAZ / "EXP-FAZ-005-MEDSAM-AUTOBOX/config.json").read_text(encoding="utf-8"))
    train_stats = cfg005["train_box_stats"]
    sel_params = cfg005["selected_locator"]["params"]
    fb_box = tuple(float(v) for v in sel_params["fallback_box_xyxy"])
    dq = float(sel_params["dark_quantile"])
    mg = float(sel_params["margin"])
    auto_prompt_times = []
    auto_boxes_map = {}

    bq_004b, d_004b = [], []
    bq_005, d_005 = [], []
    bq_006_0, d_006_0 = [], []
    bq_006_5, d_006_5 = [], []
    bq_006_10, d_006_10 = [], []

    def _load_prob(exp_dir: Path, cid: str, patterns: list[str]) -> np.ndarray | None:
        for pat in patterns:
            p = exp_dir / pat.format(cid=cid)
            if p.is_file():
                return np.load(p)
        return None

    for cid in test_cids:
        img = load_case_image_3ch(DATASET_ROOT, cid)
        gt = test_gts[cid]
        h, w = gt.shape

        # 004B full box
        prob4b = _load_prob(FAILOVER_FAZ / "EXP-FAZ-004-MEDSAM-BASELINE/probability_maps", cid, [
            "EXP-FAZ-004B/{cid}.npy", "004B/{cid}.npy", "full_box/{cid}.npy", "{cid}_full_box.npy"
        ])
        if prob4b is None:
            prob4b, _ = infer_medsam_box_image_only(model, img, (0.0, 0.0, float(w), float(h)), device)
        p4b = (prob4b > 0.80).astype(np.uint8)
        bq_004b.append(compute_box_quality_single((0, 0, w, h), gt, p4b))
        d_004b.append(_dice_bin(p4b, gt))

        # 005 auto box (exact frozen deterministic locator)
        tp0 = time.perf_counter()
        abox, _ = locate_adaptive_box_from_image(img, train_stats, dq, mg, fb_box)
        auto_prompt_times.append((time.perf_counter() - tp0) * 1000.0)
        auto_boxes_map[cid] = abox
        prob5 = _load_prob(FAILOVER_FAZ / "EXP-FAZ-005-MEDSAM-AUTOBOX/probability_maps", cid, ["{cid}.npy", "prob_{cid}.npy"])
        if prob5 is None:
            prob5, _ = infer_medsam_box_image_only(model, img, abox, device)
        p5 = (prob5 > 0.80).astype(np.uint8)
        bq_005.append(compute_box_quality_single(abox, gt, p5))
        d_005.append(_dice_bin(p5, gt))

        # 006 oracle 0/5/10%
        tbox = tight_box_xyxy(gt)
        for margin, bq_list, d_list, sub in [
            (0.00, bq_006_0, d_006_0, "tight_0pct"),
            (0.05, bq_006_5, d_006_5, "margin_5pct"),
            (0.10, bq_006_10, d_006_10, "margin_10pct"),
        ]:
            obox = expand_and_clip_box(tbox, margin)
            prob6 = _load_prob(FAILOVER_FAZ / "EXP-FAZ-006-MEDSAM-ORACLE/probability_maps", cid, [
                f"{sub}/{{cid}}.npy", f"m{int(margin*100):02d}/{{cid}}.npy", "{cid}.npy" if margin == 0 else "NONE"
            ])
            if prob6 is None:
                prob6, _ = infer_medsam_box_image_only(model, img, obox, device)
            p6 = (prob6 > 0.80).astype(np.uint8)
            bq_list.append(compute_box_quality_single(obox, gt, p6))
            d_list.append(_dice_bin(p6, gt))

    # Qualitative cases (worst, median, best by 005 auto box Dice) -> saved ONLY on server
    order = sorted(range(len(test_cids)), key=lambda i: d_005[i])
    for tag, idx in [("worst", order[0]), ("median", order[len(order)//2]), ("best", order[-1])]:
        cid = test_cids[idx]
        img = load_case_image_3ch(DATASET_ROOT, cid)
        gt = test_gts[cid]
        abox = auto_boxes_map[cid]
        obox = tight_box_xyxy(gt)
        prob5, _ = infer_medsam_box_image_only(model, img, abox, device)
        prob6, _ = infer_medsam_box_image_only(model, img, obox, device)
        p5 = (prob5 > 0.80).astype(np.uint8)
        p6 = (prob6 > 0.80).astype(np.uint8)
        prob3 = _load_prob(FAILOVER_FAZ / "EXP-FAZ-003-MEDSAM-JOINT/probability_maps", cid, ["{cid}.npy", "prob_{cid}.npy"])
        p3 = (prob3 > 0.80).astype(np.uint8) if prob3 is not None else np.zeros_like(gt)
        d3 = _dice_bin(p3, gt)
        save_qual_octa(
            OUT_ROOT / "qualitative" / f"octa500_{tag}_{cid}.png",
            f"OCTA-500 3M FAZ ({tag}) - Case {cid}",
            img, gt, abox, obox, p5, p6, p3,
            {
                "auto": f"Auto Box 005 (Dice={d_005[idx]:.4f})",
                "oracle": f"Oracle 0% 006 (Dice={d_006_0[idx]:.4f})",
                "improved": f"Joint-LoRA 003 (Dice={d3:.4f})",
            }
        )

    out_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "official_consistency": consistency,
        "oracle_20pct": ora20_summary,
        "box_quality_thr080": {
            "EXP-FAZ-004B_full_box": summarize_bq(bq_004b, d_004b),
            "EXP-FAZ-005_auto_box": summarize_bq(bq_005, d_005),
            "EXP-FAZ-006_oracle_0pct": summarize_bq(bq_006_0, d_006_0),
            "EXP-FAZ-006_oracle_5pct": summarize_bq(bq_006_5, d_006_5),
            "EXP-FAZ-006_oracle_10pct": summarize_bq(bq_006_10, d_006_10),
            "EXP-FAZ-006_oracle_20pct": ora20_summary["box_quality_thr080"],
        },
        "auto_box_mean_prompt_ms": float(np.mean(auto_prompt_times)),
        "per_sample_for_plots": {
            "004B_dice": d_004b,
            "005_dice": d_005,
            "006_0pct_dice": d_006_0,
            "005_purity_dice": [[b["purity"], d] for b, d in zip(bq_005, d_005)],
            "004B_purity_dice": [[b["purity"], d] for b, d in zip(bq_004b, d_004b)],
            "006_0pct_purity_dice": [[b["purity"], d] for b, d in zip(bq_006_0, d_006_0)],
        },
    }
    atomic_write_file(OUT_ROOT / "octa500_prompt_results.json", (json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    print("OCTA500_PROMPT_SUPPLEMENT_DONE", flush=True)


if __name__ == "__main__":
    main()
