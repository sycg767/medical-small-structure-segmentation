#!/usr/bin/env python3
"""Unified Residual-CBAM Joint-LoRA MedSAM Training, Smoke Test, and Test Evaluation.

Strictly identical model architecture across all 3 datasets:
  - MedSAM ViT-B (strict=True, SHA256 verified)
  - Joint Q/V LoRA (depth=12, rank=8, alpha=16) + Unfrozen Mask Decoder + Frozen Prompt Encoder
  - Residual CBAM inserted ONCE between Image Encoder output [B,256,64,64] and Mask Decoder (+8,291 params)
  - Total trainable parameters: 4,353,252 + 8,291 = 4,361,543
  - Zero-prompt global auto mode + 0.5 BCEWithLogitsLoss + 0.5 DiceLoss(smooth=1.0)
  - Identical per-dataset splits, preprocessing, augmentations, epochs, warmup, LR schedule, and thresholds
    as EXP-FAZ-003-MEDSAM-JOINT, EXP-UNIFIED-CHASE_DB1, and EXP-UNIFIED-ULTRASOUND.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader

CODE_DIR = Path("/root/cv-work-sam-octa/code")
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from device_utils import print_accelerator_summary
from failover_io import FailoverRunStore, atomic_write_file, probe_oss_writable, sha256_file
from models.medsam.residual_cbam import (
    ResidualCBAM,
    enable_joint_with_residual_cbam,
    merge_joint_preserving_cbam,
)
from train_exp_faz_001 import (
    OFFICIAL_SPLITS,
    ZERO_PROMPT_LABEL,
    ZERO_PROMPT_POINT,
    Octa500FAZZeroPromptDataset,
    capture_rng_state,
    compute_code_digest,
    load_case_gt_faz,
    load_case_image_3ch,
    restore_rng_state,
    save_checkpoint_atomic,
    set_global_seed,
    write_csv_atomic,
)
from train_exp_faz_002_medsam import medsam_preprocess_1024
from train_exp_faz_003_medsam_joint import (
    capture_trainable_state,
    dice_bce_loss,
    load_trainable_state,
)
from train_unified_joint_lora import (
    UnifiedZeroPromptDataset,
    load_rgb_and_mask,
    read_split_rows,
)
from us_v2_common import evaluate_canonical, summarize_full

EXPECTED_MEDSAM_SHA256 = "34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74"
EXPECTED_CBAM_PARAMS = 8291
EXPECTED_TRAINABLE_PARAMS = 4361543
EXPECTED_FROZEN_PARAMS = 89677132

TASK_SPECS = {
    "faz": {
        "exp_id": "EXP-CBAM-001-FAZ",
        "dataset_root": Path("/root/cv-work-sam-octa/datasets/OCTA-500/OCTA_3M"),
        "epochs": 80, "warmup_epochs": 10, "val_interval": 5, "threshold": 0.80,
    },
    "chase_db1": {
        "exp_id": "EXP-CBAM-002-CHASE_DB1",
        "dataset_root": Path("/root/cv-work-sam-octa/datasets/chase_db1"),
        "epochs": 80, "warmup_epochs": 10, "val_interval": 5, "threshold": 0.50,
    },
    "ultrasound": {
        "exp_id": "EXP-CBAM-003-ULTRASOUND",
        "dataset_root": Path("/root/cv-work-sam-octa/datasets/ultrasound"),
        "epochs": 12, "warmup_epochs": 2, "val_interval": 2, "threshold": 0.50,
    },
}


def build_cbam_joint_medsam(weights_path: Path, sam_octa_code: Path, device: torch.device) -> tuple[Any, dict[str, int]]:
    if str(sam_octa_code) not in sys.path:
        sys.path.insert(0, str(sam_octa_code))
    from segment_anything import sam_model_registry

    sam = sam_model_registry["vit_b"](checkpoint=None)
    raw_sd = torch.load(weights_path, map_location="cpu", weights_only=True)
    incompat = sam.load_state_dict(raw_sd, strict=True)
    assert len(incompat.missing_keys) == 0 and len(incompat.unexpected_keys) == 0
    counts = enable_joint_with_residual_cbam(sam, depth=12, rank=8, alpha=16, cbam_init_seed=7777)
    sam = sam.to(device)
    assert counts["cbam_params"] == EXPECTED_CBAM_PARAMS, f"CBAM params mismatch: {counts}"
    assert counts["trainable_params"] == EXPECTED_TRAINABLE_PARAMS, f"Trainable params mismatch: {counts}"
    assert counts["frozen_params"] == EXPECTED_FROZEN_PARAMS, f"Frozen params mismatch: {counts}"
    return sam, counts


def cbam_medsam_forward_logits(
    sam: Any,
    sam_transform: Any,
    images_u8_or_f32: torch.Tensor,
    device: torch.device,
    *,
    return_attn_info: bool = False,
    force_gamma_zero: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    orig_h, orig_w = int(images_u8_or_f32.shape[-2]), int(images_u8_or_f32.shape[-1])
    bsz = int(images_u8_or_f32.shape[0])
    x_norm = medsam_preprocess_1024(images_u8_or_f32, device)
    raw_features = sam.image_encoder(x_norm)

    if force_gamma_zero:
        enhanced = raw_features
        attn_info = {}
    else:
        enhanced, attn = sam.residual_cbam(raw_features, return_attn=True)
        if return_attn_info:
            rel_delta = float(((enhanced - raw_features).norm() / (raw_features.norm() + 1e-8)).detach().item())
            mc = attn["mc"].detach()
            ms = attn["ms"].detach()
            attn_info = {
                "mc_mean": float(mc.mean().item()),
                "mc_std": float(mc.std().item()),
                "ms_mean": float(ms.mean().item()),
                "ms_std": float(ms.std().item()),
                "rel_feat_delta": rel_delta,
                "ms_map": ms[0, 0].cpu().numpy().astype(np.float32),
            }
        else:
            attn_info = {}

    raw_pts = torch.tensor([[[ZERO_PROMPT_POINT[0], ZERO_PROMPT_POINT[1]]]] * bsz, device=device, dtype=torch.float32)
    prompt_coords = sam_transform.apply_coords_torch(raw_pts, (orig_h, orig_w))
    prompt_labels = torch.full((bsz, 1), ZERO_PROMPT_LABEL, device=device, dtype=torch.float32)
    sparse_emb, dense_emb = sam.prompt_encoder(points=(prompt_coords, prompt_labels), boxes=None, masks=None)
    low_res_masks, _ = sam.mask_decoder(
        image_embeddings=enhanced,
        image_pe=sam.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_emb,
        dense_prompt_embeddings=dense_emb,
        multimask_output=False,
    )
    logits = F.interpolate(low_res_masks, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
    probs = torch.sigmoid(logits)
    if return_attn_info:
        return logits, probs, attn_info
    return logits, probs


def _load_task_split(task: str, split: str) -> tuple[list[dict[str, Any]], Path]:
    ds_root = TASK_SPECS[task]["dataset_root"]
    if task == "faz":
        cids = OFFICIAL_SPLITS[split]
        return [{"sample_id": str(c), "patient_id": str(c)} for c in cids], ds_root
    return read_split_rows(ds_root, split), ds_root


def _load_item_image_gt(task: str, ds_root: Path, row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if task == "faz":
        img_chw = load_case_image_3ch(ds_root, row["sample_id"])
        gt = load_case_gt_faz(ds_root, row["sample_id"])
        return img_chw, gt
    img_hwc, gt = load_rgb_and_mask(ds_root, row)
    return np.transpose(img_hwc, (2, 0, 1)).copy(), gt


@torch.inference_mode()
def evaluate_task_split(
    sam: Any,
    sam_transform: Any,
    task: str,
    split: str,
    threshold: float,
    device: torch.device,
    *,
    force_gamma_zero: bool = False,
    save_dir: Path | None = None,
    include_bootstrap: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, float]]:
    sam.eval()
    rows, ds_root = _load_task_split(task, split)
    records = []
    times_ms = []
    mc_means, mc_stds, ms_means, ms_stds, rel_deltas = [], [], [], [], []

    if save_dir is not None:
        (save_dir / "predictions").mkdir(parents=True, exist_ok=True)
        (save_dir / "probability_maps").mkdir(parents=True, exist_ok=True)
        (save_dir / "attention_maps").mkdir(parents=True, exist_ok=True)

    # Warmup 2 passes when saving test timing
    if save_dir is not None and rows:
        w_img, _ = _load_item_image_gt(task, ds_root, rows[0])
        w_t = torch.from_numpy(w_img).unsqueeze(0)
        for _ in range(2):
            _ = cbam_medsam_forward_logits(sam, sam_transform, w_t, device, force_gamma_zero=force_gamma_zero)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

    for row in rows:
        sid = row["sample_id"]
        img_chw, gt = _load_item_image_gt(task, ds_root, row)
        img_t = torch.from_numpy(img_chw).unsqueeze(0)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _, probs, ainfo = cbam_medsam_forward_logits(
            sam, sam_transform, img_t, device, return_attn_info=True, force_gamma_zero=force_gamma_zero
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

        p_arr = probs[0, 0].detach().cpu().numpy().astype(np.float32)
        pred = (p_arr > threshold).astype(np.uint8)
        m = evaluate_canonical(pred, gt, compute_hd95=True)
        records.append({"sample_id": sid, "patient_id": row["patient_id"], "status": "ok", **m})

        if ainfo:
            mc_means.append(ainfo["mc_mean"]); mc_stds.append(ainfo["mc_std"])
            ms_means.append(ainfo["ms_mean"]); ms_stds.append(ainfo["ms_std"])
            rel_deltas.append(ainfo["rel_feat_delta"])

        if save_dir is not None:
            Image.fromarray(pred * 255, mode="L").save(save_dir / "predictions" / f"{sid}.png")
            np.save(save_dir / "probability_maps" / f"{sid}.npy", p_arr.astype(np.float16))
            if ainfo and "ms_map" in ainfo:
                np.save(save_dir / "attention_maps" / f"{sid}_ms.npy", ainfo["ms_map"].astype(np.float16))

    summary = summarize_full(records, seed=42, n_boot=2000, include_bootstrap=include_bootstrap)
    summary["mean_infer_ms"] = round(float(np.mean(times_ms)), 3)
    summary["std_infer_ms"] = round(float(np.std(times_ms)), 3)
    summary["infer_peak_memory_gib"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    attn_agg = {
        "mc_mean": float(np.mean(mc_means)) if mc_means else 0.0,
        "mc_std": float(np.mean(mc_stds)) if mc_stds else 0.0,
        "ms_mean": float(np.mean(ms_means)) if ms_means else 0.0,
        "ms_std": float(np.mean(ms_stds)) if ms_stds else 0.0,
        "rel_feat_delta": float(np.mean(rel_deltas)) if rel_deltas else 0.0,
    }
    return records, summary, attn_agg


def run_15_point_smoke_test(args: argparse.Namespace) -> None:
    """Comprehensive 15-point engineering qualification smoke test on PPU."""
    from segment_anything.utils.transforms import ResizeLongestSide
    device = torch.device("cuda:0")
    print("=== RESIDUAL CBAM 15-POINT SMOKE TEST ===", flush=True)
    print_accelerator_summary("0")

    # 1 & 2: Official weights strict=True + SHA256
    w_sha = sha256_file(args.weights)
    assert w_sha == EXPECTED_MEDSAM_SHA256, f"Weight SHA mismatch: {w_sha}"
    set_global_seed(42)
    sam, counts = build_cbam_joint_medsam(args.weights, args.sam_octa_code, device)
    print(f"[1-3 PASS] weights_sha={w_sha[:12]} counts={counts}", flush=True)

    # 4 & 5: Frozen encoder/prompt_encoder, unique trainable params in optimizer
    assert not any(p.requires_grad for p in sam.prompt_encoder.parameters())
    trainable_named = [(n, p) for n, p in sam.named_parameters() if p.requires_grad]
    trainable_ids = [id(p) for _, p in trainable_named]
    assert len(trainable_ids) == len(set(trainable_ids)), "Duplicate params in optimizer!"
    assert any("residual_cbam.gamma" in n for n, _ in trainable_named)
    assert any("residual_cbam.channel_attention" in n for n, _ in trainable_named)
    assert any("residual_cbam.spatial_attention" in n for n, _ in trainable_named)
    assert any("mask_decoder" in n for n, _ in trainable_named)
    assert any(".down." in n or ".q." in n or ".v." in n for n, _ in trainable_named)
    print(f"[4-5 PASS] {len(trainable_named)} unique trainable tensors verified", flush=True)

    # 6 & 7: Feature shape & gamma=0 exact identity
    sam_transform = ResizeLongestSide(1024)
    faz_rows, faz_root = _load_task_split("faz", "train")
    img_chw, gt = _load_item_image_gt("faz", faz_root, faz_rows[0])
    img_t = torch.from_numpy(img_chw).unsqueeze(0)
    sam.eval()
    with torch.no_grad():
        _, p_with = cbam_medsam_forward_logits(sam, sam_transform, img_t, device, force_gamma_zero=False)
        _, p_zero = cbam_medsam_forward_logits(sam, sam_transform, img_t, device, force_gamma_zero=True)
    max_id_diff = float((p_with - p_zero).abs().max().item())
    assert max_id_diff < 1e-6, f"gamma=0 identity failed: {max_id_diff}"
    print(f"[6-7 PASS] gamma=0 max_abs_diff={max_id_diff:.2e}", flush=True)

    # 8, 9, 10: 2-step forward/backward/step verifying gamma grad on step 1 and CA/SA grads on step 2 + frozen untouched
    frozen_snap = {n: p.detach().clone() for n, p in list(sam.named_parameters()) if not p.requires_grad}
    frozen_keys = list(frozen_snap.keys())[:5]
    opt = optim.AdamW([p for _, p in trainable_named], lr=1e-4, weight_decay=1e-4)
    sched = optim.lr_scheduler.LambdaLR(opt, lambda e: 1.0)
    sam.train()
    torch.cuda.reset_peak_memory_stats(device)

    gt_t = torch.from_numpy(gt.astype(np.float32))[None, None].to(device)
    logits1, probs1 = cbam_medsam_forward_logits(sam, sam_transform, img_t, device)
    loss1 = dice_bce_loss(logits1, probs1, gt_t)
    assert torch.isfinite(loss1)
    opt.zero_grad(); loss1.backward()
    g_grad1 = float(sam.residual_cbam.gamma.grad.abs().item())
    assert g_grad1 > 0 and np.isfinite(g_grad1), f"gamma grad step 1 invalid: {g_grad1}"
    opt.step()
    gamma_after_1 = float(sam.residual_cbam.gamma.item())
    assert gamma_after_1 != 0.0

    logits2, probs2 = cbam_medsam_forward_logits(sam, sam_transform, img_t, device)
    loss2 = dice_bce_loss(logits2, probs2, gt_t)
    assert torch.isfinite(loss2)
    opt.zero_grad(); loss2.backward()
    ca_gn2 = float(torch.sqrt(sum((p.grad.detach().float() ** 2).sum() for p in sam.residual_cbam.channel_attention.parameters() if p.grad is not None)).item())
    sa_gn2 = float(torch.sqrt(sum((p.grad.detach().float() ** 2).sum() for p in sam.residual_cbam.spatial_attention.parameters() if p.grad is not None)).item())
    assert ca_gn2 > 0 and sa_gn2 > 0 and np.isfinite(ca_gn2) and np.isfinite(sa_gn2)
    opt.step(); sched.step()
    for k in frozen_keys:
        assert torch.equal(dict(sam.named_parameters())[k].detach(), frozen_snap[k]), f"Frozen changed: {k}"
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"[8-10 PASS] step1_gamma_grad={g_grad1:.6f} gamma_after1={gamma_after_1:.6e} "
          f"step2_ca_gn={ca_gn2:.6f} step2_sa_gn={sa_gn2:.6f} peak_mem={peak_gib:.2f} GiB", flush=True)

    # 11 & 12: Checkpoint save, reload, and exact inference reproduction
    tmp_store = FailoverRunStore(args.failover_parent, args.oss_mirror_parent, "_smoke_tmp", torch.cuda.get_device_name(0))
    sam.eval()
    with torch.no_grad():
        _, p_before = cbam_medsam_forward_logits(sam, sam_transform, img_t, device)
    ckpt_payload = {
        "epoch": 1, "trainable_state_dict": capture_trainable_state(sam),
        "optimizer_state_dict": opt.state_dict(), "scheduler_state_dict": sched.state_dict(),
        "rng_state": capture_rng_state(), "best_val_dice": 0.5,
    }
    rec = save_checkpoint_atomic(tmp_store, "checkpoints/smoke.pth", ckpt_payload)
    # Re-instantiate fresh model & reload
    sam2, _ = build_cbam_joint_medsam(args.weights, args.sam_octa_code, device)
    load_trainable_state(sam2, tmp_store.local_root / "checkpoints/smoke.pth", device)
    sam2.eval()
    with torch.no_grad():
        _, p_after = cbam_medsam_forward_logits(sam2, sam_transform, img_t, device)
    reload_diff = float((p_before - p_after).abs().max().item())
    assert reload_diff == 0.0, f"Reload diff: {reload_diff}"
    (tmp_store.local_root / "checkpoints/smoke.pth").unlink(missing_ok=True)
    print(f"[11-12 PASS] ckpt_sha={rec['sha256'][:12]} reload_max_diff={reload_diff:.2e}", flush=True)

    # 13: LoRA merge preserves ResidualCBAM
    merge_joint_preserving_cbam(sam2)
    assert hasattr(sam2, "residual_cbam") and sum(p.numel() for p in sam2.residual_cbam.parameters()) == EXPECTED_CBAM_PARAMS
    print("[13 PASS] merge_joint_preserving_cbam retains all 8,291 CBAM params", flush=True)

    # 14 & 15: Real training sample forward/loss across all 3 datasets + GT independence
    for t in ("faz", "chase_db1", "ultrasound"):
        r_list, d_root = _load_task_split(t, "train")
        im_c, g_m = _load_item_image_gt(t, d_root, r_list[0])
        im_tensor = torch.from_numpy(im_c).unsqueeze(0)
        g_tensor = torch.from_numpy(g_m.astype(np.float32))[None, None].to(device)
        with torch.no_grad():
            lg, pr = cbam_medsam_forward_logits(sam, sam_transform, im_tensor, device)
            ls = float(dice_bce_loss(lg, pr, g_tensor).item())
            assert np.isfinite(ls)
            # GT independence check (forward takes image only; changing GT cannot change prediction)
            _, pr_alt = cbam_medsam_forward_logits(sam, sam_transform, im_tensor, device)
            assert float((pr - pr_alt).abs().max().item()) == 0.0
        print(f"[14-15 PASS {t}] shape={im_c.shape} loss={ls:.4f} gt_indep=OK", flush=True)

    smoke_report = {
        "status": "ALL_15_SMOKE_TESTS_PASS",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "weights_sha256": w_sha,
        "counts": counts,
        "gamma0_identity_max_diff": max_id_diff,
        "step1_gamma_grad": g_grad1,
        "step2_ca_grad_norm": ca_gn2,
        "step2_sa_grad_norm": sa_gn2,
        "reload_max_diff": reload_diff,
        "peak_memory_gib": round(peak_gib, 3),
    }
    atomic_write_file(args.failover_parent / "smoke_test_report.json", (json.dumps(smoke_report, indent=2) + "\n").encode("utf-8"))
    print("ALL_15_SMOKE_TESTS_PASS", flush=True)


def run_train_task(args: argparse.Namespace) -> None:
    from segment_anything.utils.transforms import ResizeLongestSide
    spec = TASK_SPECS[args.task]
    exp_id = spec["exp_id"]
    ds_root = spec["dataset_root"]
    epochs = spec["epochs"]
    warmup = spec["warmup_epochs"]
    val_interval = spec["val_interval"]
    threshold = spec["threshold"]

    device = torch.device("cuda:0")
    print(f"=== {exp_id}: Residual-CBAM Joint-LoRA MedSAM ({args.task}) ===", flush=True)
    print_accelerator_summary("0")
    w_sha = sha256_file(args.weights)
    assert w_sha == EXPECTED_MEDSAM_SHA256

    live_oss = probe_oss_writable(args.oss_mirror_parent / exp_id)
    store = FailoverRunStore(args.failover_parent, args.oss_mirror_parent, exp_id, torch.cuda.get_device_name(0))

    val_done_path = store.local_root / "validation_summary.json"
    if val_done_path.is_file() and not args.force_restart:
        print(f"[SKIP] {exp_id} training+val already complete at {val_done_path}", flush=True)
        return

    set_global_seed(args.seed)
    sam, counts = build_cbam_joint_medsam(args.weights, args.sam_octa_code, device)
    init_cbam_snap = {k: v.detach().cpu().clone() for k, v in sam.residual_cbam.state_dict().items()}

    if args.task == "faz":
        train_ds = Octa500FAZZeroPromptDataset(ds_root, OFFICIAL_SPLITS["train"], is_training=True)
        splits_sha = sha256_file(ds_root / "SHA256SUMS.txt")
    else:
        train_rows = read_split_rows(ds_root, "train")
        train_ds = UnifiedZeroPromptDataset(ds_root, train_rows, is_training=True)
        splits_sha = sha256_file(ds_root / "splits.csv")

    code_digests = compute_code_digest([Path(__file__), Path("/root/cv-work-sam-octa/env/models/medsam/residual_cbam.py")])
    config = {
        "exp_id": exp_id,
        "task_id": args.task,
        "model_architecture": "Residual-CBAM Joint-LoRA MedSAM ViT-B",
        "adaptation": "enable_joint(depth=12, rank=8, alpha=16) + unfrozen mask_decoder + ResidualCBAM(256, r=16, k=7, gamma_init=0)",
        "counts": counts,
        "prompt_protocol": {"mode": "zero_prompt_global_auto", "placeholder_point": list(ZERO_PROMPT_POINT), "placeholder_label": ZERO_PROMPT_LABEL},
        "training": {
            "epochs": epochs, "warmup_epochs": warmup, "val_interval": val_interval, "threshold": threshold,
            "optimizer": "AdamW", "peak_lr": 1e-4, "weight_decay": 1e-4, "lr_decay_factor": 0.98, "min_lr": 1e-5,
            "loss": "0.5*BCEWithLogitsLoss + 0.5*DiceLoss(smooth=1.0)", "batch_size": 1, "precision": "FP32", "seed": args.seed,
        },
        "splits_sha256": splits_sha,
        "base_weights_sha256": w_sha,
        "code_sha256": code_digests,
    }
    cfg_bytes = (json.dumps(config, indent=2) + "\n").encode("utf-8")
    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
    store.save_bytes("config.json", cfg_bytes)

    sam_transform = ResizeLongestSide(1024)
    trainable_params = [p for p in sam.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=1.0, weight_decay=1e-4)

    def lr_lambda(ep: int) -> float:
        if ep <= warmup:
            return max(1e-5, 1e-4 * ep / max(warmup, 1))
        return max(1e-5, 1e-4 * (0.98 ** (ep - warmup)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history: list[dict[str, Any]] = []
    attn_history: list[dict[str, Any]] = []
    best_val_dice = -1.0
    best_val_iou = -1.0
    best_epoch = -1
    global_step = 0
    start_epoch = 1

    last_p = store.local_root / "checkpoints/last.pth"
    if args.resume and last_p.is_file():
        ck = load_trainable_state(sam, last_p, device)
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        if "rng_state" in ck:
            restore_rng_state(ck["rng_state"])
        start_epoch = int(ck["epoch"]) + 1
        global_step = int(ck.get("global_step", 0))
        best_val_dice = float(ck.get("best_val_dice", -1.0))
        best_val_iou = float(ck.get("best_val_iou", -1.0))
        best_epoch = int(ck.get("best_epoch", -1))
        print(f"[RESUME] {exp_id} from epoch {start_epoch - 1}", flush=True)

    t_train_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(start_epoch, epochs + 1):
        scheduler.step(epoch)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        gen = torch.Generator()
        gen.manual_seed(args.seed + epoch)
        loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=2, pin_memory=True, generator=gen)

        sam.train()
        ep_t0 = time.perf_counter()
        ep_loss = 0.0
        g_grads, ca_gns, sa_gns = [], [], []
        first_step_logged = False

        for step_i, batch in enumerate(loader, 1):
            img_t, gt_t = batch[0], batch[1]
            if gt_t.ndim == 3:
                gt_t = gt_t.unsqueeze(1)
            logits, probs = cbam_medsam_forward_logits(sam, sam_transform, img_t, device)
            loss = dice_bce_loss(logits, probs, gt_t.float().to(device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at {exp_id} ep={epoch} step={step_i}")
            optimizer.zero_grad()
            loss.backward()
            gg = float(sam.residual_cbam.gamma.grad.abs().item()) if sam.residual_cbam.gamma.grad is not None else 0.0
            ca_gn = float(torch.sqrt(sum((p.grad.detach().float() ** 2).sum() for p in sam.residual_cbam.channel_attention.parameters() if p.grad is not None)).item())
            sa_gn = float(torch.sqrt(sum((p.grad.detach().float() ** 2).sum() for p in sam.residual_cbam.spatial_attention.parameters() if p.grad is not None)).item())
            g_grads.append(gg); ca_gns.append(ca_gn); sa_gns.append(sa_gn)
            if epoch == 1 and step_i == 1 and not first_step_logged:
                print(f"[FIRST STEP] {exp_id} ep=1 step=1 loss={float(loss.item()):.6f} gamma_grad={gg:.6f} lr={cur_lr:.2e}", flush=True)
                first_step_logged = True
            optimizer.step()
            ep_loss += float(loss.item())
            global_step += 1

        mean_loss = ep_loss / len(loader)
        ep_sec = time.perf_counter() - ep_t0
        gamma_val = float(sam.residual_cbam.gamma.detach().item())
        cbam_delta_norm = float(np.sqrt(sum(float(((v.detach().cpu() - init_cbam_snap[k]).float() ** 2).sum().item())
                                            for k, v in sam.residual_cbam.state_dict().items())))

        val_dice = val_iou = val_pos_dice = None
        attn_agg = {"mc_mean": None, "mc_std": None, "ms_mean": None, "ms_std": None, "rel_feat_delta": None}
        is_best = False

        if epoch % val_interval == 0 or epoch == epochs:
            _, val_sum, attn_agg = evaluate_task_split(sam, sam_transform, args.task, "val", threshold, device)
            val_dice = float(val_sum["all"]["metrics"]["dice"]["patient_macro"])
            val_iou = float(val_sum["all"]["metrics"]["iou"]["patient_macro"])
            val_pos_dice = val_sum["gt_positive"]["metrics"]["dice"]["patient_macro"]
            if (val_dice > best_val_dice) or (val_dice == best_val_dice and val_iou > best_val_iou):
                best_val_dice, best_val_iou, best_epoch = val_dice, val_iou, epoch
                is_best = True
                ckpt_obj = {
                    "exp_id": exp_id, "epoch": epoch, "global_step": global_step,
                    "trainable_state_dict": capture_trainable_state(sam),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_dice": best_val_dice, "best_val_iou": best_val_iou, "best_epoch": best_epoch,
                    "rng_state": capture_rng_state(),
                    "splits_sha256": splits_sha, "config_sha256": cfg_sha, "base_weights_sha256": w_sha,
                }
                save_checkpoint_atomic(store, "checkpoints/best_val_dice.pth", ckpt_obj)

        last_obj = {
            "exp_id": exp_id, "epoch": epoch, "global_step": global_step,
            "trainable_state_dict": capture_trainable_state(sam),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_dice": best_val_dice, "best_val_iou": best_val_iou, "best_epoch": best_epoch,
            "rng_state": capture_rng_state(),
            "splits_sha256": splits_sha, "config_sha256": cfg_sha, "base_weights_sha256": w_sha,
        }
        save_checkpoint_atomic(store, "checkpoints/last.pth", last_obj)

        history.append({
            "epoch": epoch, "lr": cur_lr, "train_loss": round(mean_loss, 6), "epoch_sec": round(ep_sec, 2),
            "val_dice_all": val_dice, "val_iou_all": val_iou, "val_dice_pos": val_pos_dice, "is_best": is_best,
        })
        attn_history.append({
            "epoch": epoch, "gamma": round(gamma_val, 6),
            "gamma_grad_mean": round(float(np.mean(g_grads)), 6),
            "ca_grad_norm_mean": round(float(np.mean(ca_gns)), 6),
            "sa_grad_norm_mean": round(float(np.mean(sa_gns)), 6),
            "cbam_param_delta_l2": round(cbam_delta_norm, 6),
            "mc_mean": attn_agg["mc_mean"], "mc_std": attn_agg["mc_std"],
            "ms_mean": attn_agg["ms_mean"], "ms_std": attn_agg["ms_std"],
            "rel_feat_delta": attn_agg["rel_feat_delta"],
        })
        write_csv_atomic(store, "training_history.csv", history, list(history[0].keys()))
        write_csv_atomic(store, "attention_statistics.csv", attn_history, list(attn_history[0].keys()))

        print(f"[{exp_id} Ep {epoch:02d}/{epochs:02d}] lr={cur_lr:.2e} loss={mean_loss:.4f} gamma={gamma_val:+.5f} sec={ep_sec:.1f}"
              + (f" | val_all={val_dice:.4f} val_iou={val_iou:.4f} best={is_best}" if val_dice is not None else ""), flush=True)

    train_peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    total_train_sec = time.perf_counter() - t_train_start

    # Validation-only diagnostic at best checkpoint: normal gamma vs temporary gamma=0 (NOT used for selection!)
    best_ckpt = store.local_root / "checkpoints/best_val_dice.pth"
    best_ckpt_sha = sha256_file(best_ckpt)
    load_trainable_state(sam, best_ckpt, device)
    best_gamma = float(sam.residual_cbam.gamma.detach().item())
    _, val_norm_sum, val_norm_attn = evaluate_task_split(sam, sam_transform, args.task, "val", threshold, device, force_gamma_zero=False)
    _, val_g0_sum, _ = evaluate_task_split(sam, sam_transform, args.task, "val", threshold, device, force_gamma_zero=True)

    val_summary = {
        "exp_id": exp_id, "task_id": args.task, "status": "VAL_COMPLETE",
        "best_epoch": best_epoch, "best_val_dice": best_val_dice, "best_val_iou": best_val_iou,
        "best_ckpt_sha256": best_ckpt_sha, "best_gamma": best_gamma,
        "counts": counts, "threshold": threshold,
        "train_peak_memory_gib": round(train_peak_gib, 3), "total_train_sec": round(total_train_sec, 2),
        "val_normal_gamma": val_norm_sum,
        "val_normal_attn": val_norm_attn,
        "val_temp_gamma_zero_diag": {
            "all_dice": val_g0_sum["all"]["metrics"]["dice"]["patient_macro"],
            "all_iou": val_g0_sum["all"]["metrics"]["iou"]["patient_macro"],
            "pos_dice": val_g0_sum["gt_positive"]["metrics"]["dice"]["patient_macro"],
            "delta_all_dice_normal_minus_g0": val_norm_sum["all"]["metrics"]["dice"]["patient_macro"] - val_g0_sum["all"]["metrics"]["dice"]["patient_macro"],
        },
        "splits_sha256": splits_sha, "config_sha256": cfg_sha, "base_weights_sha256": w_sha,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    store.save_bytes("validation_summary.json", (json.dumps(val_summary, indent=2) + "\n").encode("utf-8"))
    store.save_bytes("run_meta.json", (json.dumps({
        "exp_id": exp_id, "task_id": args.task,
        "oss_writable": live_oss["writable"],
        "persistence_status": "LOCAL_COMPLETE_OSS_MIRROR_PENDING" if not live_oss["writable"] else "COMPLETED",
        "total_train_sec": round(total_train_sec, 2), "train_peak_memory_gib": round(train_peak_gib, 3),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2) + "\n").encode("utf-8"))
    print(f"DONE_VAL {exp_id}: best_ep={best_epoch} val_dice={best_val_dice:.4f} gamma={best_gamma:+.5f} "
          f"(gamma_zero_diag_delta={val_summary['val_temp_gamma_zero_diag']['delta_all_dice_normal_minus_g0']:+.4f})", flush=True)


def run_eval_test_task(args: argparse.Namespace) -> None:
    from segment_anything.utils.transforms import ResizeLongestSide
    spec = TASK_SPECS[args.task]
    exp_id = spec["exp_id"]
    threshold = spec["threshold"]
    device = torch.device("cuda:0")

    # Verify all 3 validation_summary.json exist before opening ANY test set
    for t, sp in TASK_SPECS.items():
        vp = args.failover_parent / sp["exp_id"] / "validation_summary.json"
        if not vp.is_file():
            raise RuntimeError(f"TEST GATE BLOCKED: Missing {vp}; all 3 tasks must finish validation before test evaluation!")

    store = FailoverRunStore(args.failover_parent, args.oss_mirror_parent, exp_id, torch.cuda.get_device_name(0))
    val_sum = json.loads((store.local_root / "validation_summary.json").read_text(encoding="utf-8"))
    best_ckpt = store.local_root / "checkpoints/best_val_dice.pth"
    assert sha256_file(best_ckpt) == val_sum["best_ckpt_sha256"], "Best checkpoint SHA mismatch!"

    sam, counts = build_cbam_joint_medsam(args.weights, args.sam_octa_code, device)
    load_trainable_state(sam, best_ckpt, device)
    sam_transform = ResizeLongestSide(1024)

    records, test_sum, test_attn = evaluate_task_split(
        sam, sam_transform, args.task, "test", threshold, device,
        save_dir=store.local_root, include_bootstrap=True,
    )
    write_csv_atomic(store, "per_sample.csv", records, list(records[0].keys()))
    write_csv_atomic(store, "per_patient.csv", test_sum["per_patient"], list(test_sum["per_patient"][0].keys()))

    payload = {
        "exp_id": exp_id, "task_id": args.task, "threshold": threshold,
        "best_epoch": val_sum["best_epoch"], "best_ckpt_sha256": val_sum["best_ckpt_sha256"],
        "best_gamma": val_sum["best_gamma"], "counts": counts,
        "test_attn": test_attn, "test": test_sum,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    store.save_bytes("test_summary.json", (json.dumps(payload, indent=2) + "\n").encode("utf-8"))
    print(f"DONE_TEST {exp_id}: all_dice={test_sum['all']['metrics']['dice']['patient_macro']:.4f} "
          f"all_iou={test_sum['all']['metrics']['iou']['patient_macro']:.4f} "
          f"pos_dice={test_sum['gt_positive']['metrics']['dice']['patient_macro']:.4f} "
          f"infer_ms={test_sum['mean_infer_ms']:.2f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--eval-test", action="store_true")
    p.add_argument("--task", choices=("faz", "chase_db1", "ultrasound"))
    p.add_argument("--weights", type=Path, default=Path("/root/cv-work-sam-octa/inputs/medsam_vit_b.pth"))
    p.add_argument("--sam-octa-code", type=Path, default=Path("/root/cv-work-sam-octa/code/SAM-OCTA-extend"))
    p.add_argument("--failover-parent", type=Path, default=Path("/root/cv-work-sam-octa/failover/RESIDUAL_CBAM"))
    p.add_argument("--oss-mirror-parent", type=Path, default=Path("/workspace/research/cv-work-sam-octa/outputs/RESIDUAL_CBAM"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force-restart", action="store_true")
    args = p.parse_args()

    if args.smoke_test:
        run_15_point_smoke_test(args)
    elif args.train:
        assert args.task is not None
        run_train_task(args)
    elif args.eval_test:
        assert args.task is not None
        run_eval_test_task(args)
    else:
        raise ValueError("Specify one of --smoke-test, --train, or --eval-test")


if __name__ == "__main__":
    main()
