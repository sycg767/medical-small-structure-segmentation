#!/usr/bin/env python3
"""Strict Controlled-Variable Ablation Trainer anchored identically to EXP-FAZ-003-MEDSAM-JOINT.

Modes:
  - decoder_only -> EXP-FAZ-007-DECODER-ONLY (Mask Decoder unfrozen, NO LoRA, pure DiceLoss, 80ep)
  - lora_r8      -> EXP-FAZ-008-LORA-R8      (12-block LowRankQV r=8 alpha=16, Decoder frozen, pure DiceLoss, 80ep)
  - joint_dice   -> EXP-FAZ-009-JOINT-DICE   (12-block LowRankQV r=8 alpha=16 + Decoder unfrozen, pure DiceLoss, 80ep)

Shares 100% identical data loading, preprocessing, augmentation, shuffle seed, AdamW+LambdaLR schedule,
upsample->sigmoid order, validation selection, and canonical evaluation with EXP-FAZ-003-MEDSAM-JOINT.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import socket
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from device_utils import print_accelerator_summary
from eval_exp_faz_004_medsam_baseline import evaluate_prob_dict
from failover_io import FailoverRunStore, probe_oss_writable, sha256_file
from models.medsam.lora import LowRankQV, enable_joint
from train_exp_faz_001 import (
    CANDIDATE_THRESHOLDS,
    OFFICIAL_SPLITS,
    OFFICIAL_THRESHOLD,
    PROJECTION_LAYERS,
    ZERO_PROMPT_LABEL,
    ZERO_PROMPT_POINT,
    Octa500FAZZeroPromptDataset,
    capture_rng_state,
    compute_code_digest,
    export_test_threshold_bundle,
    load_case_gt_faz,
    load_case_image_3ch,
    restore_rng_state,
    save_checkpoint_atomic,
    set_global_seed,
    write_csv_atomic,
)
from train_exp_faz_002_medsam import verify_medsam_assets
from train_exp_faz_003_medsam_joint import (
    capture_trainable_state,
    joint_medsam_forward_logits,
    load_trainable_state,
    predict_joint_probs,
)

MODE_SPECS = {
    "decoder_only": {
        "exp_id": "EXP-FAZ-007-DECODER-ONLY",
        "exp_name": "MedSAM Decoder-Only Fine-Tuning (Pure Dice Loss, 80ep)",
        "use_lora": False,
        "train_decoder": True,
        "expected_trainable_min": 4000000,
    },
    "lora_r8": {
        "exp_id": "EXP-FAZ-008-LORA-R8",
        "exp_name": "MedSAM LoRA-Only Rank-8 (12 blocks, alpha=16, Pure Dice Loss, 80ep)",
        "use_lora": True,
        "train_decoder": False,
        "expected_trainable_exact": 294912,
    },
    "joint_dice": {
        "exp_id": "EXP-FAZ-009-JOINT-DICE",
        "exp_name": "MedSAM Joint LoRA (r=8, alpha=16) + Unfrozen Mask Decoder (Pure Dice Loss, 80ep)",
        "use_lora": True,
        "train_decoder": True,
        "expected_trainable_exact": 4353252,
    },
}


def build_ablation_model(mode: str, weights_path: Path, sam_octa_code: Path, device: torch.device) -> tuple[Any, int, int]:
    if str(sam_octa_code) not in sys.path:
        sys.path.insert(0, str(sam_octa_code))
    from segment_anything import sam_model_registry

    sam = sam_model_registry["vit_b"](checkpoint=None)
    raw_sd = torch.load(weights_path, map_location="cpu", weights_only=True)
    sam.load_state_dict(raw_sd, strict=True)

    spec = MODE_SPECS[mode]
    if spec["use_lora"] and spec["train_decoder"]:
        enable_joint(sam, depth=12, rank=8, alpha=16)
    elif spec["use_lora"] and not spec["train_decoder"]:
        sam.requires_grad_(False)
        for blk in sam.image_encoder.blocks:
            blk.attn.qkv = LowRankQV(blk.attn.qkv, rank=8, alpha=16)
    elif not spec["use_lora"] and spec["train_decoder"]:
        sam.requires_grad_(False)
        sam.mask_decoder.requires_grad_(True)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    sam = sam.to(device)
    n_train = sum(p.numel() for p in sam.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in sam.parameters() if not p.requires_grad)
    if "expected_trainable_exact" in spec:
        assert n_train == spec["expected_trainable_exact"], f"{mode} trainable={n_train} != {spec['expected_trainable_exact']}"
    if "expected_trainable_min" in spec:
        assert n_train >= spec["expected_trainable_min"], f"{mode} trainable={n_train} too small"
    return sam, n_train, n_frozen


def pure_dice_loss(probs: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    inter = (probs * target).sum()
    denom = probs.sum() + target.sum()
    return 1.0 - (2.0 * inter + smooth) / (denom + smooth)


def run_preflight_all_modes(dataset_root: Path, weights_path: Path, sam_octa_code: Path, device: torch.device) -> None:
    from segment_anything.utils.transforms import ResizeLongestSide
    sam_transform = ResizeLongestSide(1024)
    img_t = torch.from_numpy(load_case_image_3ch(dataset_root, "10301")).unsqueeze(0)
    gt_t = torch.from_numpy(load_case_gt_faz(dataset_root, "10301").astype(np.float32))[None, None].to(device)

    for mode in ("decoder_only", "lora_r8", "joint_dice"):
        set_global_seed(42)
        sam, n_train, n_frozen = build_ablation_model(mode, weights_path, sam_octa_code, device)
        trainable = [p for p in sam.parameters() if p.requires_grad]
        frozen_probe = next(p for p in sam.parameters() if not p.requires_grad)
        frozen_before = frozen_probe.detach().clone()

        opt = optim.AdamW(trainable, lr=1e-4, weight_decay=1e-4)
        sam.train()
        opt.zero_grad()
        _, probs = joint_medsam_forward_logits(sam, sam_transform, img_t, device)
        loss = pure_dice_loss(probs, gt_t)
        assert torch.isfinite(loss), f"Non-finite loss in {mode}"
        loss.backward()
        gn = float(np.sqrt(sum(float(p.grad.norm().item()) ** 2 for p in trainable if p.grad is not None)))
        assert np.isfinite(gn) and gn > 0.0, f"Invalid grad norm in {mode}: {gn}"
        opt.step()
        assert float((frozen_probe.detach() - frozen_before).abs().max().item()) == 0.0

        # Checkpoint save + reload verification
        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "test.pth"
            torch.save({"trainable_state_dict": capture_trainable_state(sam)}, cp)
            sam.eval()
            with torch.no_grad():
                _, ref = joint_medsam_forward_logits(sam, sam_transform, img_t, device)
            load_trainable_state(sam, cp, device)
            with torch.no_grad():
                _, rel = joint_medsam_forward_logits(sam, sam_transform, img_t, device)
            assert float((ref - rel).abs().max().item()) < 1e-6

        print(
            f"[PREFLIGHT {mode:12s}] PASS | trainable={n_train:,} frozen={n_frozen:,} "
            f"loss={loss.item():.4f} grad_norm={gn:.4f} mem={torch.cuda.max_memory_allocated(device)/(1024**3):.2f}GiB",
            flush=True,
        )
        del sam, opt
        torch.cuda.empty_cache()


def run_ablation_experiment(args: argparse.Namespace) -> None:
    from segment_anything.utils.transforms import ResizeLongestSide

    spec = MODE_SPECS[args.mode]
    exp_id = spec["exp_id"]
    exp_name = spec["exp_name"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    assert torch.cuda.is_available()

    print(f"\n=== {exp_id}: {exp_name} ===", flush=True)
    acc_info = print_accelerator_summary("0")
    asset_info = verify_medsam_assets(args.dataset_root, args.weights)
    live_oss = probe_oss_writable(args.oss_mirror_parent / exp_id)
    store = FailoverRunStore(args.failover_parent, args.oss_mirror_parent, exp_id, torch.cuda.get_device_name(0))

    set_global_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    sam, n_train, n_frozen = build_ablation_model(args.mode, args.weights, args.sam_octa_code, device)
    print(f"[MODEL] {exp_id}: trainable={n_train:,}, frozen={n_frozen:,}, total={n_train+n_frozen:,}", flush=True)

    code_digests = compute_code_digest([Path(__file__)])
    config = {
        "exp_id": exp_id,
        "exp_name": exp_name,
        "ablation_mode": args.mode,
        "anchor_experiment": "EXP-FAZ-003-MEDSAM-JOINT",
        "use_lora": spec["use_lora"],
        "lora_rank": 8 if spec["use_lora"] else 0,
        "lora_alpha": 16 if spec["use_lora"] else 0,
        "train_decoder": spec["train_decoder"],
        "trainable_params": n_train,
        "frozen_params": n_frozen,
        "total_params": n_train + n_frozen,
        "preprocessing": "native_medsam_bicubic_1024_minmax_0_1",
        "postprocessing": "bilinear_304_then_sigmoid (exact EXP-FAZ-003 anchor)",
        "projection_channels": list(PROJECTION_LAYERS),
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
            "warmup_epochs": args.warmup_epochs,
            "lr_decay_factor": 0.98,
            "min_lr": args.min_lr,
            "loss": "pure_DiceLoss",
            "batch_size": 1,
            "grad_accum": 1,
            "seed": args.seed,
            "precision": "FP32",
            "val_interval": args.val_interval,
        },
        "splits": {k: {"count": len(v), "first": v[0], "last": v[-1]} for k, v in OFFICIAL_SPLITS.items()},
        "assets": asset_info,
        "code_sha256": code_digests,
    }
    cfg_bytes = (json.dumps(config, indent=2) + "\n").encode("utf-8")
    config_sha = hashlib.sha256(cfg_bytes).hexdigest()
    store.save_bytes("config.json", cfg_bytes)

    meta_hashes = {
        "dataset_sha256sums_sha256": asset_info["dataset_sha256sums_sha256"],
        "config_sha256": config_sha,
        "base_weights_sha256": asset_info["weights_sha256"],
        "code_sha256": code_digests,
    }

    sam_transform = ResizeLongestSide(1024)
    trainable_params = [p for p in sam.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=1.0, weight_decay=args.weight_decay)

    def lr_lambda(x: int) -> float:
        if x <= args.warmup_epochs:
            return max(args.min_lr, args.lr * x / args.warmup_epochs)
        return max(args.min_lr, args.lr * (0.98 ** (x - args.warmup_epochs)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    train_ds = Octa500FAZZeroPromptDataset(args.dataset_root, OFFICIAL_SPLITS["train"], is_training=True)

    run_meta = {
        "exp_id": exp_id,
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "accelerator": acc_info,
        "torch_version": torch.__version__,
        "live_oss_probe": live_oss,
        "oss_failover_status": "RUNNING_LOCAL_FAILOVER" if not live_oss["writable"] else "NORMAL",
        "config_sha256": config_sha,
        "status": "RUNNING",
    }
    store.save_bytes("run_meta.json", (json.dumps(run_meta, indent=2) + "\n").encode("utf-8"))

    start_epoch = 1
    global_step = 0
    best_val = {"epoch": -1, "val_dice": -1.0, "val_iou": -1.0, "ckpt_relpath": None, "ckpt_sha256": None}
    history_rows: list[dict[str, Any]] = []
    hist_fields = [
        "epoch", "lr", "train_loss_mean", "train_loss_first_step", "first_step_grad_norm",
        "epoch_sec", "val_dice_080", "val_iou_080", "val_hd95_080", "is_best", "peak_mem_gib",
    ]

    if args.resume and Path(args.resume).is_file():
        ckpt = load_trainable_state(sam, Path(args.resume), device)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        best_val = ckpt["best_val_metrics"]
        if ckpt.get("rng_state"):
            restore_rng_state(ckpt["rng_state"])
        hp = store.local_root / "training_history.csv"
        if hp.is_file():
            with hp.open("r", encoding="utf-8") as f:
                history_rows = list(csv.DictReader(f))

    t_train_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        t_ep = time.time()
        lr_now = float(optimizer.param_groups[0]["lr"])
        gen = torch.Generator()
        gen.manual_seed(args.seed + epoch)
        train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, generator=gen, num_workers=0)

        sam.train()
        ep_losses: list[float] = []
        first_loss, first_gn = None, None

        for step_idx, (img_t, gt_t, cid_tuple) in enumerate(train_loader, start=1):
            gt_t = gt_t.to(device=device, dtype=torch.float32)
            optimizer.zero_grad()
            _, probs = joint_medsam_forward_logits(sam, sam_transform, img_t, device)
            loss = pure_dice_loss(probs, gt_t)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch={epoch} step={step_idx}: {loss}")
            loss.backward()

            if step_idx == 1:
                gn = float(np.sqrt(sum(float(p.grad.norm().item()) ** 2 for p in trainable_params if p.grad is not None)))
                first_loss, first_gn = float(loss.item()), gn
                if epoch == 1:
                    print(
                        f"[FIRST_STEP] {exp_id} epoch=1 step=1 case={cid_tuple[0]} "
                        f"loss={first_loss:.6f} grad_norm={first_gn:.6f} lr={lr_now:.2e} "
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

        val_dice, val_iou, val_hd95, is_best = None, None, None, False
        if epoch % args.val_interval == 0 or epoch == args.epochs:
            val_probs, _ = predict_joint_probs(sam, sam_transform, args.dataset_root, OFFICIAL_SPLITS["val"], device)
            _, val_sum = evaluate_prob_dict(val_probs, args.dataset_root, OFFICIAL_SPLITS["val"], OFFICIAL_THRESHOLD)
            val_dice = float(val_sum["dice"]["mean"])
            val_iou = float(val_sum["iou"]["mean"])
            val_hd95 = val_sum["hd95"]["mean"]

            if (val_dice > best_val["val_dice"]) or (val_dice == best_val["val_dice"] and val_iou > best_val["val_iou"]):
                is_best = True
                best_val = {
                    "epoch": epoch, "val_dice": val_dice, "val_iou": val_iou, "val_hd95": val_hd95,
                    "ckpt_relpath": "checkpoints/best_val_dice.pth", "ckpt_sha256": None,
                }
                rec = save_checkpoint_atomic(store, "checkpoints/best_val_dice.pth", {
                    "exp_id": exp_id, "trainable_state_dict": capture_trainable_state(sam),
                    "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
                    "epoch": epoch, "global_step": global_step, "best_val_metrics": best_val,
                    "rng_state": capture_rng_state(), **meta_hashes,
                })
                best_val["ckpt_sha256"] = rec["sha256"]

            if epoch % 20 == 0 or epoch == args.epochs:
                save_checkpoint_atomic(store, f"checkpoints/epoch_{epoch:04d}.pth", {
                    "exp_id": exp_id, "trainable_state_dict": capture_trainable_state(sam),
                    "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
                    "epoch": epoch, "global_step": global_step, "best_val_metrics": best_val,
                    "rng_state": capture_rng_state(), **meta_hashes,
                })

        save_checkpoint_atomic(store, "checkpoints/last.pth", {
            "exp_id": exp_id, "trainable_state_dict": capture_trainable_state(sam),
            "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
            "epoch": epoch, "global_step": global_step, "best_val_metrics": best_val,
            "rng_state": capture_rng_state(), **meta_hashes,
        })

        history_rows.append({
            "epoch": epoch, "lr": f"{lr_now:.8e}", "train_loss_mean": round(mean_loss, 6),
            "train_loss_first_step": round(first_loss, 6) if first_loss is not None else "",
            "first_step_grad_norm": round(first_gn, 6) if first_gn is not None else "",
            "epoch_sec": round(ep_sec, 2),
            "val_dice_080": round(val_dice, 6) if val_dice is not None else "",
            "val_iou_080": round(val_iou, 6) if val_iou is not None else "",
            "val_hd95_080": round(val_hd95, 4) if val_hd95 is not None else "",
            "is_best": int(is_best), "peak_mem_gib": peak_gib,
        })
        write_csv_atomic(store, "training_history.csv", history_rows, hist_fields)

        vmsg = f" | val_dice={val_dice:.4f} val_iou={val_iou:.4f}{'*BEST*' if is_best else ''}" if val_dice is not None else ""
        print(f"[{exp_id} EP {epoch:02d}/{args.epochs}] lr={lr_now:.2e} loss={mean_loss:.4f} {ep_sec:.1f}s{vmsg}", flush=True)

    total_train_sec = time.time() - t_train_start
    train_peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)

    best_ckpt_path = store.local_root / "checkpoints" / "best_val_dice.pth"
    best_ckpt_sha = sha256_file(best_ckpt_path)
    load_trainable_state(sam, best_ckpt_path, device)

    # Measure inference peak memory cleanly
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    print(f"[TEST] Opening 50-case test set ONCE for {exp_id} (best epoch={best_val['epoch']})...", flush=True)
    test_probs, test_times_ms = predict_joint_probs(sam, sam_transform, args.dataset_root, OFFICIAL_SPLITS["test"], device)
    infer_peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)

    pm_dir = store.local_root / "probability_maps"
    pm_dir.mkdir(parents=True, exist_ok=True)
    for cid, arr in test_probs.items():
        tmp = pm_dir / f"{cid}.npy.partial"
        with tmp.open("wb") as f:
            np.save(f, arr); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, pm_dir / f"{cid}.npy")

    common_meta = {
        "exp_id": exp_id, "exp_name": exp_name,
        "best_val_checkpoint_epoch": best_val["epoch"], "best_val_checkpoint_sha256": best_ckpt_sha,
        "best_val_dice_080": best_val["val_dice"], "best_val_iou_080": best_val["val_iou"],
        "trainable_params": n_train, "frozen_params": n_frozen, "total_params": n_train + n_frozen,
        "train_peak_memory_gib": train_peak_gib, "infer_peak_memory_gib": infer_peak_gib,
        "total_train_sec": round(total_train_sec, 2),
        "dataset_sha256sums_sha256": asset_info["dataset_sha256sums_sha256"],
        "base_weights_sha256": asset_info["weights_sha256"], "config_sha256": config_sha,
    }
    sum_080 = export_test_threshold_bundle(
        store, args.dataset_root, test_probs, test_times_ms, OFFICIAL_SPLITS["test"],
        threshold=0.80, subdir="", extra_meta={**common_meta, "threshold_source": "official_0.80"},
    )
    sum_050 = export_test_threshold_bundle(
        store, args.dataset_root, test_probs, test_times_ms, OFFICIAL_SPLITS["test"],
        threshold=0.50, subdir="thr_050_sensitivity", extra_meta={**common_meta, "threshold_source": "sensitivity_0.50"},
    )

    mpath, fman = store.finalize_manifest()
    run_meta.update({
        "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "COMPLETED", "total_train_sec": round(total_train_sec, 2),
        "train_peak_memory_gib": train_peak_gib, "infer_peak_memory_gib": infer_peak_gib,
        "best_val_epoch": best_val["epoch"], "best_val_dice_080": best_val["val_dice"],
        "test_dice_080": sum_080["metrics_case_level"]["dice"]["mean"],
        "test_iou_080": sum_080["metrics_case_level"]["iou"]["mean"],
        "test_hd95_080": sum_080["metrics_case_level"]["hd95"]["mean"],
        "test_dice_050": sum_050["metrics_case_level"]["dice"]["mean"],
        "oss_failover_status": fman["oss_failover_status"], "failover_manifest_path": str(mpath),
    })
    store.save_bytes("run_meta.json", (json.dumps(run_meta, indent=2) + "\n").encode("utf-8"))
    store.finalize_manifest()

    print(
        f"=== {exp_id} COMPLETED === thr=0.80 Dice={sum_080['metrics_case_level']['dice']['mean']:.4f} "
        f"IoU={sum_080['metrics_case_level']['iou']['mean']:.4f} HD95={sum_080['metrics_case_level']['hd95']['mean']} | "
        f"thr=0.50 Dice={sum_050['metrics_case_level']['dice']['mean']:.4f} | OSS={fman['oss_failover_status']}",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Strict Ablation Runner (EXP-FAZ-007/008/009).")
    p.add_argument("--mode", choices=["decoder_only", "lora_r8", "joint_dice"], default="decoder_only")
    p.add_argument("--dataset-root", type=Path, default=Path("/root/cv-work-sam-octa/datasets/OCTA-500/OCTA_3M"))
    p.add_argument("--weights", type=Path, default=Path("/root/cv-work-sam-octa/inputs/medsam_vit_b.pth"))
    p.add_argument("--sam-octa-code", type=Path, default=Path("/root/cv-work-sam-octa/code/SAM-OCTA-extend"))
    p.add_argument("--failover-parent", type=Path, default=Path("/root/cv-work-sam-octa/failover/FAZ_3M"))
    p.add_argument("--oss-mirror-parent", type=Path, default=Path("/workspace/research/cv-work-sam-octa/outputs/FAZ_3M"))
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--val-interval", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--preflight-only", action="store_true")
    args = p.parse_args()

    if args.preflight_only:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        run_preflight_all_modes(args.dataset_root, args.weights, args.sam_octa_code, device)
        return
    run_ablation_experiment(args)


if __name__ == "__main__":
    main()
