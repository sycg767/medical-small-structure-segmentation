#!/usr/bin/env python3
"""Formal Experiment EXP-FAZ-002-MEDSAM: MedSAM ViT-B LoRA Zero-Prompt on OCTA-500 3M FAZ.

Apples-to-apples comparison against EXP-FAZ-001 (SAM-OCTA ViT-H LoRA) on the exact same
frozen OCTA-500 3M FAZ split (train=140, val=10, test=50):
  - Base weights: official project MedSAM ViT-B (`medsam_vit_b.pth`, SHA256 verified).
  - Native MedSAM preprocessing: resize to 1024x1024 + min-max normalize to [0, 1].
  - LoRA_Sam(r=4) on all 12 ViT-B Transformer blocks Q/V (147,456 trainable; 93,735,472 frozen).
  - Decoupled zero-prompt protocol: constant (-100, -100) label=0 (zero GT leakage).
  - Also records unfinetuned MedSAM zero-shot baseline (full-image box & zero-prompt) before training.
  - Same training recipe: 50 epochs, AdamW(peak_lr=1e-4, wd=1e-4), 10-epoch warmup + 0.98 decay,
    min_lr=1e-5, official DiceLoss, batch_size=1, FP32, seed=42, official albumentations(p=0.3).
  - Validation every 5 epochs at official threshold 0.80 -> freeze best -> val threshold sweep
    [0.30..0.90] -> ONE single test evaluation (50 cases) with 2000x Bootstrap 95% CI (seed=42).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from device_utils import print_accelerator_summary
from failover_io import FailoverRunStore, probe_oss_writable, sha256_file
from train_exp_faz_001 import (
    CANDIDATE_THRESHOLDS,
    EXPECTED_DATA_SHA256SUMS_SHA256,
    OFFICIAL_SPLITS,
    OFFICIAL_THRESHOLD,
    PROJECTION_LAYERS,
    ZERO_PROMPT_LABEL,
    ZERO_PROMPT_POINT,
    Octa500FAZZeroPromptDataset,
    compute_code_digest,
    evaluate_probs_at_threshold,
    export_test_threshold_bundle,
    get_lora_state_payload,
    load_case_gt_faz,
    load_case_image_3ch,
    load_lora_weights_only,
    make_optimizer_and_scheduler,
    restore_rng_state,
    save_checkpoint_atomic,
    set_global_seed,
    write_csv_atomic,
)

EXP_ID = "EXP-FAZ-002-MEDSAM"
EXP_NAME = "MedSAM ViT-B LoRA Zero-Prompt on OCTA-500 3M FAZ"
EXPECTED_MEDSAM_SIZE = 375049145
EXPECTED_MEDSAM_SHA256 = "34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74"
EXPECTED_TRAINABLE_PARAMS = 147456   # 12 blocks * 2 (q,v) * (768*4 + 4*768)
EXPECTED_FROZEN_PARAMS = 93735472    # SAM/MedSAM ViT-B base params


def verify_medsam_assets(dataset_root: Path, weights_path: Path) -> dict[str, Any]:
    sha_file = dataset_root / "SHA256SUMS.txt"
    ds_sha = sha256_file(sha_file)
    if ds_sha != EXPECTED_DATA_SHA256SUMS_SHA256:
        raise ValueError(f"Dataset SHA256SUMS mismatch: {ds_sha} != {EXPECTED_DATA_SHA256SUMS_SHA256}")
    w_size = weights_path.stat().st_size
    if w_size != EXPECTED_MEDSAM_SIZE:
        raise ValueError(f"MedSAM weights size mismatch: {w_size} != {EXPECTED_MEDSAM_SIZE}")
    w_sha = sha256_file(weights_path)
    if w_sha != EXPECTED_MEDSAM_SHA256:
        raise ValueError(f"MedSAM weights SHA256 mismatch: {w_sha} != {EXPECTED_MEDSAM_SHA256}")
    return {
        "dataset_sha256sums_sha256": ds_sha,
        "weights_size_bytes": w_size,
        "weights_sha256": w_sha,
        "splits_verified": {k: len(v) for k, v in OFFICIAL_SPLITS.items()},
    }


def build_lora_medsam_vit_b(weights_path: Path, sam_octa_code: Path, device: torch.device) -> tuple[Any, Any]:
    if str(sam_octa_code) not in sys.path:
        sys.path.insert(0, str(sam_octa_code))
    from segment_anything import sam_model_registry
    from sam_lora_image_encoder import LoRA_Sam
    from loss_functions import DiceLoss

    sam = sam_model_registry["vit_b"](checkpoint=None)
    raw_sd = torch.load(weights_path, map_location="cpu", weights_only=True)
    sam.load_state_dict(raw_sd, strict=True)
    lora_sam = LoRA_Sam(sam, r=4).to(device)

    n_train = sum(p.numel() for p in lora_sam.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in lora_sam.parameters() if not p.requires_grad)
    if n_train != EXPECTED_TRAINABLE_PARAMS:
        raise RuntimeError(f"Trainable param mismatch: {n_train} != {EXPECTED_TRAINABLE_PARAMS}")
    if n_frozen != EXPECTED_FROZEN_PARAMS:
        raise RuntimeError(f"Frozen param mismatch: {n_frozen} != {EXPECTED_FROZEN_PARAMS}")
    return lora_sam, DiceLoss()


def medsam_preprocess_1024(images_u8_or_f32: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Native MedSAM preprocessing: resize to 1024x1024 + per-image min-max normalize to [0, 1]."""
    x = images_u8_or_f32.to(device=device, dtype=torch.float32)
    x_1024 = F.interpolate(x, size=(1024, 1024), mode="bicubic", align_corners=False, antialias=True)
    x_1024 = x_1024.clamp(0.0, 255.0)
    # Per-sample min-max normalization matching models/medsam/adapter.py
    low = x_1024.amin(dim=(1, 2, 3), keepdim=True)
    high = x_1024.amax(dim=(1, 2, 3), keepdim=True)
    return (x_1024 - low) / (high - low).clamp(min=1e-8)


def medsam_zero_prompt_forward(
    lora_sam: Any,
    sam_transform: Any,
    images_u8_or_f32: torch.Tensor,
    device: torch.device,
    use_full_box: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure image-only MedSAM forward (zero-prompt (-100,-100) or full-image box for zero-shot check)."""
    orig_h, orig_w = int(images_u8_or_f32.shape[-2]), int(images_u8_or_f32.shape[-1])
    bsz = int(images_u8_or_f32.shape[0])
    x_norm = medsam_preprocess_1024(images_u8_or_f32, device)
    image_features = lora_sam.sam.image_encoder(x_norm)

    if use_full_box:
        boxes = torch.tensor([[[0.0, 0.0, 1024.0, 1024.0]]] * bsz, device=device, dtype=torch.float32)
        sparse_emb, dense_emb = lora_sam.sam.prompt_encoder(points=None, boxes=boxes, masks=None)
        prompt_coords = boxes
        prompt_labels = torch.ones((bsz, 1), device=device, dtype=torch.float32)
    else:
        raw_pts = torch.tensor(
            [[[ZERO_PROMPT_POINT[0], ZERO_PROMPT_POINT[1]]]] * bsz,
            device=device,
            dtype=torch.float32,
        )
        prompt_coords = sam_transform.apply_coords_torch(raw_pts, (orig_h, orig_w))
        prompt_labels = torch.full((bsz, 1), ZERO_PROMPT_LABEL, device=device, dtype=torch.float32)
        sparse_emb, dense_emb = lora_sam.sam.prompt_encoder(
            points=(prompt_coords, prompt_labels), boxes=None, masks=None
        )

    low_res_masks, _ = lora_sam.sam.mask_decoder(
        image_embeddings=image_features,
        image_pe=lora_sam.sam.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_emb,
        dense_prompt_embeddings=dense_emb,
        multimask_output=False,
    )
    probs = F.interpolate(torch.sigmoid(low_res_masks), size=(orig_h, orig_w), mode="bilinear", align_corners=False)
    return probs, prompt_coords, prompt_labels


@torch.no_grad()
def predict_medsam_probs(
    lora_sam: Any,
    sam_transform: Any,
    dataset_root: Path,
    case_ids: list[str],
    device: torch.device,
    use_full_box: bool = False,
) -> tuple[dict[str, np.ndarray], list[float]]:
    lora_sam.eval()
    probs_map: dict[str, np.ndarray] = {}
    times_ms: list[float] = []
    for cid in case_ids:
        img_t = torch.from_numpy(load_case_image_3ch(dataset_root, cid)).unsqueeze(0)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        probs, _, _ = medsam_zero_prompt_forward(lora_sam, sam_transform, img_t, device, use_full_box=use_full_box)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = probs[0, 0].detach().cpu().numpy().astype(np.float32)
        if arr.shape != (304, 304) or not np.isfinite(arr).all():
            raise RuntimeError(f"Invalid MedSAM prediction for {cid}")
        probs_map[cid] = arr
    return probs_map, times_ms


def run_experiment(args: argparse.Namespace) -> None:
    from segment_anything.utils.transforms import ResizeLongestSide

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("PPU/CUDA device is not available!")

    print(f"=== {EXP_ID}: {EXP_NAME} ===", flush=True)
    acc_info = print_accelerator_summary("0")
    asset_info = verify_medsam_assets(args.dataset_root, args.weights)
    live_oss_probe = probe_oss_writable(args.oss_mirror_parent / EXP_ID)
    print(f"[OSS PROBE] writable={live_oss_probe['writable']} error={live_oss_probe.get('error')}", flush=True)

    store = FailoverRunStore(
        local_failover_root=args.failover_parent,
        oss_mirror_root=args.oss_mirror_parent,
        run_id=EXP_ID,
        device_name=torch.cuda.get_device_name(0),
        simulate_oss_failure=False,
    )

    code_digests = compute_code_digest([
        Path(__file__),
        args.sam_octa_code / "sam_lora_image_encoder.py",
        args.sam_octa_code / "loss_functions.py",
    ])
    config = {
        "exp_id": EXP_ID,
        "exp_name": EXP_NAME,
        "model_type": "medsam_vit_b",
        "preprocessing": "native_medsam_bicubic_1024_minmax_0_1",
        "lora_rank": 4,
        "lora_blocks": "all_12_blocks_qv",
        "frozen_components": ["image_encoder_base", "prompt_encoder", "mask_decoder"],
        "expected_trainable_params": EXPECTED_TRAINABLE_PARAMS,
        "expected_frozen_params": EXPECTED_FROZEN_PARAMS,
        "projection_channels": list(PROJECTION_LAYERS),
        "input_resolution_original": [304, 304],
        "input_resolution_sam": [1024, 1024],
        "prompt_protocol": {
            "mode": "zero_prompt_global_auto",
            "is_local": False,
            "prompt_positive_num": 0,
            "prompt_negative_num": 0,
            "placeholder_point_original_space": list(ZERO_PROMPT_POINT),
            "placeholder_label": ZERO_PROMPT_LABEL,
        },
        "training": {
            "epochs": args.epochs,
            "optimizer": "AdamW",
            "peak_lr": args.lr,
            "weight_decay": args.weight_decay,
            "warmup_epochs": args.epochs // 5,
            "lr_decay_factor": 0.98,
            "min_lr": args.min_lr,
            "loss": "official_DiceLoss",
            "batch_size": 1,
            "grad_accum": 1,
            "seed": args.seed,
            "precision": "FP32",
            "val_interval": args.val_interval,
        },
        "selection": {
            "primary_threshold": OFFICIAL_THRESHOLD,
            "tie_break_order": ["val_dice_desc", "val_iou_desc", "epoch_asc"],
            "candidate_thresholds_val_sweep": CANDIDATE_THRESHOLDS,
            "bootstrap_seed": 42,
            "bootstrap_iterations": 2000,
        },
        "splits": {k: {"count": len(v), "first": v[0], "last": v[-1]} for k, v in OFFICIAL_SPLITS.items()},
        "assets": asset_info,
        "code_sha256": code_digests,
    }
    config_bytes = (json.dumps(config, indent=2) + "\n").encode("utf-8")
    config_sha = hashlib.sha256(config_bytes).hexdigest()
    store.save_bytes("config.json", config_bytes)

    meta_hashes = {
        "dataset_sha256sums_sha256": asset_info["dataset_sha256sums_sha256"],
        "config_sha256": config_sha,
        "base_weights_sha256": asset_info["weights_sha256"],
        "code_sha256": code_digests,
    }

    set_global_seed(args.seed)
    lora_sam, loss_fn = build_lora_medsam_vit_b(args.weights, args.sam_octa_code, device)
    sam_transform = ResizeLongestSide(1024)

    # Step 0: Record unfinetuned MedSAM zero-shot baseline on val (before any training)
    print("[ZERO_SHOT] Evaluating unfinetuned MedSAM ViT-B on val (10 cases)...", flush=True)
    zs_val_pt, _ = predict_medsam_probs(lora_sam, sam_transform, args.dataset_root, OFFICIAL_SPLITS["val"], device, use_full_box=False)
    zs_val_box, _ = predict_medsam_probs(lora_sam, sam_transform, args.dataset_root, OFFICIAL_SPLITS["val"], device, use_full_box=True)
    zero_shot = {
        "val_zero_prompt_thr050": evaluate_probs_at_threshold(zs_val_pt, args.dataset_root, OFFICIAL_SPLITS["val"], 0.50)[1],
        "val_zero_prompt_thr080": evaluate_probs_at_threshold(zs_val_pt, args.dataset_root, OFFICIAL_SPLITS["val"], 0.80)[1],
        "val_full_box_thr050": evaluate_probs_at_threshold(zs_val_box, args.dataset_root, OFFICIAL_SPLITS["val"], 0.50)[1],
        "val_full_box_thr080": evaluate_probs_at_threshold(zs_val_box, args.dataset_root, OFFICIAL_SPLITS["val"], 0.80)[1],
    }
    store.save_bytes("zero_shot_val_baseline.json", (json.dumps(zero_shot, indent=2) + "\n").encode("utf-8"))
    print(
        f"[ZERO_SHOT] val zero-prompt dice@0.5={zero_shot['val_zero_prompt_thr050']['dice']['mean']:.4f}, "
        f"val full-box dice@0.5={zero_shot['val_full_box_thr050']['dice']['mean']:.4f}",
        flush=True,
    )

    optimizer, scheduler = make_optimizer_and_scheduler(
        lora_sam, epochs=args.epochs, peak_lr=args.lr, weight_decay=args.weight_decay, min_lr=args.min_lr
    )
    train_ds = Octa500FAZZeroPromptDataset(args.dataset_root, OFFICIAL_SPLITS["train"], is_training=True)

    run_meta = {
        "exp_id": EXP_ID,
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "accelerator": acc_info,
        "torch_version": torch.__version__,
        "live_oss_probe": live_oss_probe,
        "oss_failover_status": "RUNNING_LOCAL_FAILOVER" if not live_oss_probe["writable"] else "NORMAL",
        "config_sha256": config_sha,
        "code_sha256": code_digests,
        "status": "RUNNING",
    }
    store.save_bytes("run_meta.json", (json.dumps(run_meta, indent=2) + "\n").encode("utf-8"))

    global_step = 0
    best_val = {"epoch": -1, "val_dice": -1.0, "val_iou": -1.0, "ckpt_relpath": None, "ckpt_sha256": None}
    history_rows: list[dict[str, Any]] = []
    hist_fields = [
        "epoch", "lr", "train_loss_mean", "train_loss_first_step", "first_step_grad_norm",
        "epoch_sec", "val_dice_080", "val_iou_080", "val_hd95_080", "is_best", "peak_mem_gib",
    ]

    t_train_start = time.time()
    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        lr_now = float(optimizer.param_groups[0]["lr"])
        gen = torch.Generator()
        gen.manual_seed(args.seed + epoch)
        train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, generator=gen, num_workers=0)

        lora_sam.train()
        ep_losses: list[float] = []
        first_step_loss = None
        first_step_gn = None

        for step_idx, (img_t, gt_t, cid_tuple) in enumerate(train_loader, start=1):
            gt_t = gt_t.to(device=device, dtype=torch.float32)
            optimizer.zero_grad()
            probs, _, _ = medsam_zero_prompt_forward(lora_sam, sam_transform, img_t, device, use_full_box=False)
            loss = loss_fn(probs, gt_t)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch={epoch} step={step_idx}: {loss}")
            loss.backward()

            if step_idx == 1:
                gn = float(np.sqrt(sum(
                    float(p.grad.norm().item()) ** 2
                    for p in lora_sam.parameters()
                    if p.requires_grad and p.grad is not None
                )))
                first_step_loss = float(loss.item())
                first_step_gn = gn
                if epoch == 1:
                    print(
                        f"[FIRST_STEP] epoch=1 step=1 case={cid_tuple[0]} "
                        f"loss={first_step_loss:.6f} grad_norm={first_step_gn:.6f} lr={lr_now:.2e} "
                        f"peak_mem={torch.cuda.max_memory_allocated(device)/(1024**3):.2f}GiB",
                        flush=True,
                    )

            optimizer.step()
            global_step += 1
            ep_losses.append(float(loss.item()))

        scheduler.step()
        ep_sec = time.time() - t_ep
        mean_loss = float(np.mean(ep_losses))
        peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)

        val_dice = None
        val_iou = None
        val_hd95 = None
        is_best = False

        if epoch % args.val_interval == 0 or epoch == args.epochs:
            val_probs, _ = predict_medsam_probs(lora_sam, sam_transform, args.dataset_root, OFFICIAL_SPLITS["val"], device)
            _, val_sum = evaluate_probs_at_threshold(val_probs, args.dataset_root, OFFICIAL_SPLITS["val"], OFFICIAL_THRESHOLD)
            val_dice = float(val_sum["dice"]["mean"])
            val_iou = float(val_sum["iou"]["mean"])
            val_hd95 = val_sum["hd95"]["mean"]

            if (val_dice > best_val["val_dice"]) or (val_dice == best_val["val_dice"] and val_iou > best_val["val_iou"]):
                is_best = True
                best_val = {
                    "epoch": epoch,
                    "val_dice": val_dice,
                    "val_iou": val_iou,
                    "val_hd95": val_hd95,
                    "ckpt_relpath": "checkpoints/best_val_dice.pth",
                    "ckpt_sha256": None,
                }
                best_rec = save_checkpoint_atomic(
                    store,
                    "checkpoints/best_val_dice.pth",
                    get_lora_state_payload(lora_sam, optimizer, scheduler, epoch, global_step, best_val, meta_hashes),
                )
                best_val["ckpt_sha256"] = best_rec["sha256"]

            save_checkpoint_atomic(
                store,
                f"checkpoints/epoch_{epoch:04d}.pth",
                get_lora_state_payload(lora_sam, optimizer, scheduler, epoch, global_step, best_val, meta_hashes),
            )

        save_checkpoint_atomic(
            store,
            "checkpoints/last.pth",
            get_lora_state_payload(lora_sam, optimizer, scheduler, epoch, global_step, best_val, meta_hashes),
        )

        history_rows.append({
            "epoch": epoch,
            "lr": f"{lr_now:.8e}",
            "train_loss_mean": round(mean_loss, 6),
            "train_loss_first_step": round(first_step_loss, 6) if first_step_loss is not None else "",
            "first_step_grad_norm": round(first_step_gn, 6) if first_step_gn is not None else "",
            "epoch_sec": round(ep_sec, 2),
            "val_dice_080": round(val_dice, 6) if val_dice is not None else "",
            "val_iou_080": round(val_iou, 6) if val_iou is not None else "",
            "val_hd95_080": round(val_hd95, 4) if val_hd95 is not None else "",
            "is_best": int(is_best),
            "peak_mem_gib": peak_gib,
        })
        write_csv_atomic(store, "training_history.csv", history_rows, hist_fields)

        val_msg = f" | val_dice={val_dice:.4f} val_iou={val_iou:.4f}{'*BEST*' if is_best else ''}" if val_dice is not None else ""
        print(
            f"[EPOCH {epoch:02d}/{args.epochs}] lr={lr_now:.2e} train_loss={mean_loss:.4f} "
            f"time={ep_sec:.1f}s mem={peak_gib:.2f}GiB{val_msg}",
            flush=True,
        )

    total_train_sec = time.time() - t_train_start
    best_ckpt_path = store.local_root / "checkpoints" / "best_val_dice.pth"
    best_ckpt_sha = sha256_file(best_ckpt_path)
    load_lora_weights_only(lora_sam, best_ckpt_path, device)

    val_probs_best, _ = predict_medsam_probs(lora_sam, sam_transform, args.dataset_root, OFFICIAL_SPLITS["val"], device)
    sweep_rows = []
    best_thr, best_thr_dice, best_thr_iou = OFFICIAL_THRESHOLD, -1.0, -1.0
    for thr in CANDIDATE_THRESHOLDS:
        _, s = evaluate_probs_at_threshold(val_probs_best, args.dataset_root, OFFICIAL_SPLITS["val"], thr)
        d, iou = float(s["dice"]["mean"]), float(s["iou"]["mean"])
        sweep_rows.append({
            "threshold": thr, "val_dice_mean": d, "val_dice_std": s["dice"]["std"],
            "val_iou_mean": iou, "val_iou_std": s["iou"]["std"],
            "val_precision_mean": s["precision"]["mean"], "val_recall_mean": s["recall"]["mean"],
            "val_hd95_mean": s["hd95"]["mean"],
        })
        if (d > best_thr_dice) or (d == best_thr_dice and iou > best_thr_iou) or (
            d == best_thr_dice and iou == best_thr_iou and abs(thr - OFFICIAL_THRESHOLD) < abs(best_thr - OFFICIAL_THRESHOLD)
        ):
            best_thr, best_thr_dice, best_thr_iou = thr, d, iou

    write_csv_atomic(
        store, "val_threshold_analysis.csv", sweep_rows,
        ["threshold", "val_dice_mean", "val_dice_std", "val_iou_mean", "val_iou_std", "val_precision_mean", "val_recall_mean", "val_hd95_mean"],
    )
    store.save_bytes("val_threshold_analysis.json", (json.dumps({
        "best_val_checkpoint_epoch": best_val["epoch"],
        "best_val_checkpoint_sha256": best_ckpt_sha,
        "official_threshold": OFFICIAL_THRESHOLD,
        "val_calibrated_threshold": best_thr,
        "val_calibrated_dice": best_thr_dice,
        "val_calibrated_iou": best_thr_iou,
        "sweep": sweep_rows,
    }, indent=2) + "\n").encode("utf-8"))

    print("[TEST] Opening test set (50 cases) ONCE with frozen best MedSAM LoRA checkpoint...", flush=True)
    test_probs, test_times_ms = predict_medsam_probs(lora_sam, sam_transform, args.dataset_root, OFFICIAL_SPLITS["test"], device)

    pm_dir = store.local_root / "probability_maps"
    pm_dir.mkdir(parents=True, exist_ok=True)
    for cid, arr in test_probs.items():
        tmp_p = pm_dir / f"{cid}.npy.partial"
        with tmp_p.open("wb") as f:
            np.save(f, arr)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_p, pm_dir / f"{cid}.npy")

    peak_mem_final = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
    common_meta = {
        "exp_id": EXP_ID,
        "exp_name": EXP_NAME,
        "best_val_checkpoint_epoch": best_val["epoch"],
        "best_val_checkpoint_sha256": best_ckpt_sha,
        "best_val_dice_080": best_val["val_dice"],
        "best_val_iou_080": best_val["val_iou"],
        "trainable_params": EXPECTED_TRAINABLE_PARAMS,
        "frozen_params": EXPECTED_FROZEN_PARAMS,
        "total_params": EXPECTED_TRAINABLE_PARAMS + EXPECTED_FROZEN_PARAMS,
        "peak_memory_gib": peak_mem_final,
        "total_train_sec": round(total_train_sec, 2),
        "dataset_sha256sums_sha256": asset_info["dataset_sha256sums_sha256"],
        "base_weights_sha256": asset_info["weights_sha256"],
        "config_sha256": config_sha,
    }
    sum_off = export_test_threshold_bundle(
        store, args.dataset_root, test_probs, test_times_ms, OFFICIAL_SPLITS["test"],
        threshold=OFFICIAL_THRESHOLD, subdir="", extra_meta={**common_meta, "threshold_source": "official_0.80"},
    )
    sum_cal = export_test_threshold_bundle(
        store, args.dataset_root, test_probs, test_times_ms, OFFICIAL_SPLITS["test"],
        threshold=best_thr, subdir="val_calibrated", extra_meta={**common_meta, "threshold_source": f"val_calibrated_{best_thr:.2f}"},
    )

    manifest_path, f_manifest = store.finalize_manifest()
    run_meta.update({
        "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "COMPLETED",
        "total_train_sec": round(total_train_sec, 2),
        "peak_memory_gib": peak_mem_final,
        "best_val_epoch": best_val["epoch"],
        "best_val_dice_080": best_val["val_dice"],
        "test_dice_official_080": sum_off["metrics_case_level"]["dice"]["mean"],
        "test_iou_official_080": sum_off["metrics_case_level"]["iou"]["mean"],
        "test_hd95_official_080": sum_off["metrics_case_level"]["hd95"]["mean"],
        "val_calibrated_threshold": best_thr,
        "test_dice_val_calibrated": sum_cal["metrics_case_level"]["dice"]["mean"],
        "test_iou_val_calibrated": sum_cal["metrics_case_level"]["iou"]["mean"],
        "oss_failover_status": f_manifest["oss_failover_status"],
        "failover_manifest_path": str(manifest_path),
    })
    store.save_bytes("run_meta.json", (json.dumps(run_meta, indent=2) + "\n").encode("utf-8"))
    store.finalize_manifest()
    print(
        f"\n=== {EXP_ID} COMPLETED ===\n"
        f"  [Official thr=0.80] test Dice={sum_off['metrics_case_level']['dice']['mean']:.4f}, "
        f"IoU={sum_off['metrics_case_level']['iou']['mean']:.4f}, HD95={sum_off['metrics_case_level']['hd95']['mean']}\n"
        f"  [Val-cal  thr={best_thr:.2f}] test Dice={sum_cal['metrics_case_level']['dice']['mean']:.4f}, "
        f"IoU={sum_cal['metrics_case_level']['iou']['mean']:.4f}, HD95={sum_cal['metrics_case_level']['hd95']['mean']}\n"
        f"  OSS status: {f_manifest['oss_failover_status']}",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=f"{EXP_ID}: {EXP_NAME}")
    p.add_argument("--dataset-root", type=Path, default=Path("/root/cv-work-sam-octa/datasets/OCTA-500/OCTA_3M"))
    p.add_argument("--weights", type=Path, default=Path("/root/cv-work-sam-octa/inputs/medsam_vit_b.pth"))
    p.add_argument("--sam-octa-code", type=Path, default=Path("/root/cv-work-sam-octa/code/SAM-OCTA-extend"))
    p.add_argument("--failover-parent", type=Path, default=Path("/root/cv-work-sam-octa/failover/FAZ_3M"))
    p.add_argument("--oss-mirror-parent", type=Path, default=Path("/workspace/research/cv-work-sam-octa/outputs/FAZ_3M"))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--val-interval", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
