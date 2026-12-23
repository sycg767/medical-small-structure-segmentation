#!/usr/bin/env python3
"""Formal Experiment EXP-FAZ-003-MEDSAM-JOINT:
MedSAM ViT-B Joint LoRA (all 12 blocks, r=8, alpha=16) + Unfrozen Mask Decoder + (0.5 BCE + 0.5 Dice), 80 epochs.

Reuses the project's own `models.medsam.lora.enable_joint` (LowRankQV + mask_decoder) on the exact same
frozen OCTA-500 3M FAZ split (train=140, val=10, test=50) and decoupled zero-prompt protocol.
"""

from __future__ import annotations

import argparse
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
import torch.optim as optim
from torch.utils.data import DataLoader

from device_utils import print_accelerator_summary
from failover_io import FailoverRunStore, probe_oss_writable, sha256_file
from models.medsam.lora import enable_joint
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
    evaluate_probs_at_threshold,
    export_test_threshold_bundle,
    load_case_image_3ch,
    save_checkpoint_atomic,
    set_global_seed,
    write_csv_atomic,
)
from train_exp_faz_002_medsam import (
    medsam_preprocess_1024,
    verify_medsam_assets,
)

EXP_ID = "EXP-FAZ-003-MEDSAM-JOINT"
EXP_NAME = "MedSAM ViT-B Joint LoRA (r=8, 12 blocks) + Unfrozen Mask Decoder + Dice+BCE (80ep)"


def build_joint_medsam(weights_path: Path, sam_octa_code: Path, device: torch.device) -> tuple[Any, int, int]:
    if str(sam_octa_code) not in sys.path:
        sys.path.insert(0, str(sam_octa_code))
    from segment_anything import sam_model_registry

    sam = sam_model_registry["vit_b"](checkpoint=None)
    raw_sd = torch.load(weights_path, map_location="cpu", weights_only=True)
    sam.load_state_dict(raw_sd, strict=True)
    enable_joint(sam, depth=12, rank=8, alpha=16)
    sam = sam.to(device)

    n_train = sum(p.numel() for p in sam.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in sam.parameters() if not p.requires_grad)
    return sam, n_train, n_frozen


def joint_medsam_forward_logits(
    sam: Any,
    sam_transform: Any,
    images_u8_or_f32: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure image-only zero-prompt MedSAM forward returning (upsampled_logits, upsampled_probs)."""
    orig_h, orig_w = int(images_u8_or_f32.shape[-2]), int(images_u8_or_f32.shape[-1])
    bsz = int(images_u8_or_f32.shape[0])
    x_norm = medsam_preprocess_1024(images_u8_or_f32, device)
    image_features = sam.image_encoder(x_norm)

    raw_pts = torch.tensor(
        [[[ZERO_PROMPT_POINT[0], ZERO_PROMPT_POINT[1]]]] * bsz,
        device=device,
        dtype=torch.float32,
    )
    prompt_coords = sam_transform.apply_coords_torch(raw_pts, (orig_h, orig_w))
    prompt_labels = torch.full((bsz, 1), ZERO_PROMPT_LABEL, device=device, dtype=torch.float32)
    sparse_emb, dense_emb = sam.prompt_encoder(
        points=(prompt_coords, prompt_labels), boxes=None, masks=None
    )
    low_res_masks, _ = sam.mask_decoder(
        image_embeddings=image_features,
        image_pe=sam.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_emb,
        dense_prompt_embeddings=dense_emb,
        multimask_output=False,
    )
    logits = F.interpolate(low_res_masks, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
    probs = torch.sigmoid(logits)
    return logits, probs


def dice_bce_loss(logits: torch.Tensor, probs: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    inter = (probs * target).sum()
    denom = probs.sum() + target.sum()
    dice = 1.0 - (2.0 * inter + smooth) / (denom + smooth)
    return 0.5 * bce + 0.5 * dice


def capture_trainable_state(sam: Any) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in sam.state_dict().items() if k in {n for n, p in sam.named_parameters() if p.requires_grad}}


def load_trainable_state(sam: Any, ckpt_path: Path, device: torch.device) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    trainable_sd = ckpt["trainable_state_dict"]
    sd = sam.state_dict()
    for k, v in trainable_sd.items():
        sd[k] = v.to(device)
    sam.load_state_dict(sd, strict=True)
    return ckpt


@torch.no_grad()
def predict_joint_probs(
    sam: Any,
    sam_transform: Any,
    dataset_root: Path,
    case_ids: list[str],
    device: torch.device,
) -> tuple[dict[str, np.ndarray], list[float]]:
    sam.eval()
    probs_map: dict[str, np.ndarray] = {}
    times_ms: list[float] = []
    for cid in case_ids:
        img_t = torch.from_numpy(load_case_image_3ch(dataset_root, cid)).unsqueeze(0)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _, probs = joint_medsam_forward_logits(sam, sam_transform, img_t, device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = probs[0, 0].detach().cpu().numpy().astype(np.float32)
        if arr.shape != (304, 304) or not np.isfinite(arr).all():
            raise RuntimeError(f"Invalid prediction for {cid}")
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

    set_global_seed(args.seed)
    sam, n_train, n_frozen = build_joint_medsam(args.weights, args.sam_octa_code, device)
    print(f"[MODEL] MedSAM ViT-B Joint: trainable={n_train:,}, frozen={n_frozen:,}, total={n_train+n_frozen:,}", flush=True)

    code_digests = compute_code_digest([Path(__file__)])
    config = {
        "exp_id": EXP_ID,
        "exp_name": EXP_NAME,
        "model_type": "medsam_vit_b_joint",
        "preprocessing": "native_medsam_bicubic_1024_minmax_0_1",
        "adaptation": "models.medsam.lora.enable_joint(depth=12, rank=8, alpha=16) + unfrozen mask_decoder",
        "trainable_params": n_train,
        "frozen_params": n_frozen,
        "total_params": n_train + n_frozen,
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
            "loss": "0.5*BCEWithLogitsLoss + 0.5*DiceLoss",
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
        "exp_id": EXP_ID,
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "accelerator": acc_info,
        "torch_version": torch.__version__,
        "live_oss_probe": live_oss_probe,
        "oss_failover_status": "RUNNING_LOCAL_FAILOVER" if not live_oss_probe["writable"] else "NORMAL",
        "config_sha256": config_sha,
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

        sam.train()
        ep_losses: list[float] = []
        first_step_loss = None
        first_step_gn = None

        for step_idx, (img_t, gt_t, cid_tuple) in enumerate(train_loader, start=1):
            gt_t = gt_t.to(device=device, dtype=torch.float32)
            optimizer.zero_grad()
            logits, probs = joint_medsam_forward_logits(sam, sam_transform, img_t, device)
            loss = dice_bce_loss(logits, probs, gt_t)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch={epoch} step={step_idx}: {loss}")
            loss.backward()

            if step_idx == 1:
                gn = float(np.sqrt(sum(
                    float(p.grad.norm().item()) ** 2
                    for p in trainable_params
                    if p.grad is not None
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
            val_probs, _ = predict_joint_probs(sam, sam_transform, args.dataset_root, OFFICIAL_SPLITS["val"], device)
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
                payload = {
                    "exp_id": EXP_ID,
                    "trainable_state_dict": capture_trainable_state(sam),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "epoch": epoch,
                    "global_step": global_step,
                    "best_val_metrics": best_val,
                    "rng_state": capture_rng_state(),
                    **meta_hashes,
                }
                best_rec = save_checkpoint_atomic(store, "checkpoints/best_val_dice.pth", payload)
                best_val["ckpt_sha256"] = best_rec["sha256"]

            if epoch % 10 == 0 or epoch == args.epochs:
                save_checkpoint_atomic(
                    store,
                    f"checkpoints/epoch_{epoch:04d}.pth",
                    {
                        "exp_id": EXP_ID,
                        "trainable_state_dict": capture_trainable_state(sam),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "epoch": epoch,
                        "global_step": global_step,
                        "best_val_metrics": best_val,
                        "rng_state": capture_rng_state(),
                        **meta_hashes,
                    },
                )

        save_checkpoint_atomic(
            store,
            "checkpoints/last.pth",
            {
                "exp_id": EXP_ID,
                "trainable_state_dict": capture_trainable_state(sam),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": epoch,
                "global_step": global_step,
                "best_val_metrics": best_val,
                "rng_state": capture_rng_state(),
                **meta_hashes,
            },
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
    load_trainable_state(sam, best_ckpt_path, device)

    val_probs_best, _ = predict_joint_probs(sam, sam_transform, args.dataset_root, OFFICIAL_SPLITS["val"], device)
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

    print("[TEST] Opening test set (50 cases) ONCE with frozen best Joint MedSAM checkpoint...", flush=True)
    test_probs, test_times_ms = predict_joint_probs(sam, sam_transform, args.dataset_root, OFFICIAL_SPLITS["test"], device)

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
        "trainable_params": n_train,
        "frozen_params": n_frozen,
        "total_params": n_train + n_frozen,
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
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--val-interval", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
