#!/usr/bin/env python3
"""Unified Zero-Prompt Joint-LoRA MedSAM Training & Evaluation (CHASE_DB1 & Ultrasound).

Uses the EXACT same model architecture, zero-prompt protocol, loss function, and optimizer
as EXP-FAZ-003-MEDSAM-JOINT (OCTA-500 3M FAZ):
  - Base: Official MedSAM ViT-B (strict=True, SHA256 verified)
  - Adaptation: models.medsam.lora.enable_joint(depth=12, rank=8, alpha=16) + unfrozen Mask Decoder
    (exact 4,353,252 trainable params, 89,677,132 frozen params)
  - Prompt: Zero-prompt global auto mode (placeholder (-100, -100), label=0.0; NO BoxLocalizer, NO multi-scale)
  - Loss: 0.5 * BCEWithLogitsLoss + 0.5 * DiceLoss (smooth=1.0, safe for empty negative masks)
  - Optimizer: AdamW (Peak LR=1e-4, WD=1e-4, linear warmup + 0.98 decay, Min LR=1e-5, FP32, Seed=42)
  - Selection: Patient-macro validation Dice (tie-break: val IoU desc, epoch asc); test split strictly isolated.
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

import albumentations as A
import numpy as np
import torch
import torch.optim as optim
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
from torch.utils.data import DataLoader, Dataset

CODE_DIR = Path("/root/cv-work-sam-octa/code")
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from device_utils import print_accelerator_summary
from failover_io import FailoverRunStore, probe_oss_writable, sha256_file
from train_exp_faz_001 import (
    ZERO_PROMPT_LABEL,
    ZERO_PROMPT_POINT,
    capture_rng_state,
    compute_code_digest,
    save_checkpoint_atomic,
    set_global_seed,
    write_csv_atomic,
)
from train_exp_faz_003_medsam_joint import (
    build_joint_medsam,
    capture_trainable_state,
    dice_bce_loss,
    joint_medsam_forward_logits,
    load_trainable_state,
)

EXPECTED_MEDSAM_SHA256 = "34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74"
EXPECTED_TRAINABLE = 4353252
EXPECTED_FROZEN = 89677132


def read_split_rows(dataset_root: Path, split: str) -> list[dict[str, str]]:
    with (dataset_root / "splits.csv").open(newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


def load_rgb_and_mask(dataset_root: Path, row: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(dataset_root / row["image_path"]) as im:
        img = np.asarray(im.convert("RGB"), dtype=np.uint8)
    with Image.open(dataset_root / row["mask_path"]) as mk:
        gt = (np.asarray(mk.convert("L")) > 0).astype(np.uint8)
    return img, gt


class UnifiedZeroPromptDataset(Dataset):
    def __init__(self, dataset_root: Path, rows: list[dict[str, str]], is_training: bool = True):
        self.dataset_root = dataset_root
        self.rows = rows
        self.is_training = is_training
        self.transform = A.Compose([
            A.RandomBrightnessContrast(p=0.3),
            A.CLAHE(p=0.3),
            A.VerticalFlip(p=0.3),
            A.HorizontalFlip(p=0.3),
            A.AdvancedBlur(p=0.3),
        ]) if is_training else None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        img, gt = load_rgb_and_mask(self.dataset_root, row)
        if self.transform is not None:
            aug = self.transform(image=img, mask=gt)
            img, gt = aug["image"], aug["mask"]
        img_chw = np.transpose(img, (2, 0, 1)).copy()  # (3, H, W) uint8
        gt_f = gt.astype(np.float32)[None, :, :].copy()  # (1, H, W)
        return torch.from_numpy(img_chw), torch.from_numpy(gt_f), row["sample_id"]


def _hd95(p: np.ndarray, g: np.ndarray) -> float:
    st = generate_binary_structure(2, 1)
    p_e = p & ~binary_erosion(p, structure=st, border_value=0)
    g_e = g & ~binary_erosion(g, structure=st, border_value=0)
    d_pg = distance_transform_edt(~g_e)[p_e]
    d_gp = distance_transform_edt(~p_e)[g_e]
    return float(max(np.percentile(d_pg, 95, method="linear"), np.percentile(d_gp, 95, method="linear")))


def evaluate_canonical(pred: np.ndarray, gt: np.ndarray) -> dict[str, Any]:
    p, g = pred.astype(bool), gt.astype(bool)
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & ~g))
    fn = int(np.count_nonzero(~p & g))
    tn = int(p.size - tp - fp - fn)
    gp, pp = tp + fn > 0, tp + fp > 0
    both = gp and pp
    case = "both_nonempty" if both else "gt_only" if gp else "pred_only" if pp else "both_empty"
    return {
        "dice": 2 * tp / (2 * tp + fp + fn) if (gp or pp) else 1.0,
        "iou": tp / (tp + fp + fn) if (gp or pp) else 1.0,
        "precision": tp / (tp + fp) if pp else None,
        "recall": tp / (tp + fn) if gp else None,
        "hd95": _hd95(p, g) if both else None,
        "hd95_unit": "px",
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "gt_positive": gp, "pred_positive": pp, "empty_case": case,
    }


def summarize_patient_macro(rows: list[dict[str, Any]], seed: int = 42, n_boot: int = 2000) -> dict[str, Any]:
    def _group(sub: list[dict[str, Any]]) -> dict[str, Any]:
        counts = Counter(r["empty_case"] for r in sub)
        patients = sorted({r["patient_id"] for r in sub})
        out: dict[str, Any] = {
            "n_images": len(sub),
            "n_patients": len(patients),
            "n_gt_positive_images": sum(1 for r in sub if r["gt_positive"]),
            "n_complete_misses": counts["gt_only"],
            "n_negative_false_positives": counts["pred_only"],
            "empty_cases": {k: counts[k] for k in ("both_empty", "gt_only", "pred_only", "both_nonempty")},
            "metrics": {},
        }
        rng = np.random.default_rng(seed)
        for key in ("dice", "iou", "precision", "recall", "hd95"):
            by_p = defaultdict(list)
            vals = []
            for r in sub:
                v = r[key]
                if v is not None:
                    by_p[r["patient_id"]].append(float(v))
                    vals.append(float(v))
            if by_p:
                p_means = np.array([float(np.mean(by_p[p])) for p in sorted(by_p)], dtype=np.float64)
                n_p = len(p_means)
                boot = np.array([p_means[rng.integers(0, n_p, size=n_p)].mean() for _ in range(n_boot)], dtype=np.float64)
                out["metrics"][key] = {
                    "patient_macro": float(p_means.mean()),
                    "patient_std": float(p_means.std(ddof=1)) if n_p > 1 else 0.0,
                    "ci95_lo": float(np.percentile(boot, 2.5)),
                    "ci95_hi": float(np.percentile(boot, 97.5)),
                    "image_macro": float(np.mean(vals)),
                    "n_valid_images": len(vals),
                    "n_valid_patients": n_p,
                    "valid_image_fraction": len(vals) / len(sub) if sub else None,
                }
            else:
                out["metrics"][key] = {
                    "patient_macro": None, "patient_std": None, "ci95_lo": None, "ci95_hi": None,
                    "image_macro": None, "n_valid_images": 0, "n_valid_patients": 0, "valid_image_fraction": 0.0,
                }
        return out

    return {
        "hd95_unit": "px",
        "all": _group(rows),
        "gt_positive": _group([r for r in rows if r["gt_positive"]]),
    }


@torch.inference_mode()
def eval_split(sam, sam_transform, dataset_root: Path, rows: list[dict[str, str]], threshold: float, device: torch.device, save_pred_dir: Path | None = None):
    sam.eval()
    records = []
    times_ms = []
    if save_pred_dir is not None:
        save_pred_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        img, gt = load_rgb_and_mask(dataset_root, row)
        img_t = torch.from_numpy(np.transpose(img, (2, 0, 1)).copy()).unsqueeze(0)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _, probs = joint_medsam_forward_logits(sam, sam_transform, img_t, device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        p_arr = probs[0, 0].detach().cpu().numpy().astype(np.float32)
        pred = (p_arr > threshold).astype(np.uint8)
        if save_pred_dir is not None:
            Image.fromarray(pred * 255, mode="L").save(save_pred_dir / f"{row['sample_id']}.png")
        m = evaluate_canonical(pred, gt)
        records.append({"sample_id": row["sample_id"], "patient_id": row["patient_id"], "status": "ok", **m})
    summary = summarize_patient_macro(records, seed=42, n_boot=2000)
    summary["mean_infer_ms"] = float(np.mean(times_ms))
    summary["std_infer_ms"] = float(np.std(times_ms))
    return records, summary


def run_preflight(args: argparse.Namespace) -> None:
    from segment_anything.utils.transforms import ResizeLongestSide
    device = torch.device("cuda:0")
    assert sha256_file(args.weights) == EXPECTED_MEDSAM_SHA256, "MedSAM weights SHA mismatch!"
    set_global_seed(args.seed)
    sam, n_train, n_frozen = build_joint_medsam(args.weights, args.sam_octa_code, device)
    assert n_train == EXPECTED_TRAINABLE and n_frozen == EXPECTED_FROZEN, f"Param mismatch: {n_train}/{n_frozen}"

    # Verify frozen parameter snapshot
    frozen_names = [n for n, p in sam.named_parameters() if not p.requires_grad][:5]
    frozen_before = {n: p.detach().clone() for n, p in sam.named_parameters() if n in frozen_names}

    train_rows = read_split_rows(args.dataset_root, "train")
    ds = UnifiedZeroPromptDataset(args.dataset_root, train_rows[:2], is_training=True)
    img_t, gt_t, sid = ds[0]
    sam_transform = ResizeLongestSide(1024)
    opt = optim.AdamW([p for p in sam.parameters() if p.requires_grad], lr=1e-4, weight_decay=1e-4)
    sam.train()
    torch.cuda.reset_peak_memory_stats(device)
    logits, probs = joint_medsam_forward_logits(sam, sam_transform, img_t.unsqueeze(0), device)
    loss = dice_bce_loss(logits, probs, gt_t.unsqueeze(0).to(device))
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    opt.zero_grad()
    loss.backward()
    grad_norm = float(torch.sqrt(sum((p.grad.detach().float() ** 2).sum() for p in sam.parameters() if p.grad is not None)).item())
    assert grad_norm > 0 and np.isfinite(grad_norm), f"Bad grad norm: {grad_norm}"
    opt.step()
    for n in frozen_names:
        cur = dict(sam.named_parameters())[n].detach()
        assert torch.equal(cur, frozen_before[n]), f"Frozen param changed: {n}"
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"[PREFLIGHT PASS {args.task}] sid={sid} shape={tuple(img_t.shape)} trainable={n_train:,} "
          f"loss={float(loss.item()):.4f} grad_norm={grad_norm:.4f} peak_mem={peak_gib:.2f} GiB", flush=True)


def run_train(args: argparse.Namespace) -> None:
    from segment_anything.utils.transforms import ResizeLongestSide
    device = torch.device("cuda:0")
    exp_id = f"EXP-UNIFIED-{args.task.upper()}"
    print(f"=== {exp_id}: Unified Zero-Prompt Joint-LoRA MedSAM ({args.task}) ===", flush=True)
    print_accelerator_summary("0")
    w_sha = sha256_file(args.weights)
    assert w_sha == EXPECTED_MEDSAM_SHA256, f"MedSAM weights SHA mismatch: {w_sha}"
    splits_sha = sha256_file(args.dataset_root / "splits.csv")

    live_oss = probe_oss_writable(args.oss_mirror_parent / exp_id)
    print(f"[OSS PROBE] writable={live_oss['writable']} error={live_oss.get('error')}", flush=True)
    store = FailoverRunStore(args.failover_parent, args.oss_mirror_parent, exp_id, torch.cuda.get_device_name(0))

    set_global_seed(args.seed)
    sam, n_train, n_frozen = build_joint_medsam(args.weights, args.sam_octa_code, device)
    assert n_train == EXPECTED_TRAINABLE and n_frozen == EXPECTED_FROZEN

    train_rows = read_split_rows(args.dataset_root, "train")
    val_rows = read_split_rows(args.dataset_root, "val")
    test_rows = read_split_rows(args.dataset_root, "test")

    code_digests = compute_code_digest([Path(__file__), CODE_DIR / "train_exp_faz_003_medsam_joint.py"])
    config = {
        "exp_id": exp_id,
        "task_id": args.task,
        "model_architecture": "Unified Zero-Prompt Joint-LoRA MedSAM ViT-B (identical to EXP-FAZ-003)",
        "adaptation": "enable_joint(depth=12, rank=8, alpha=16) + unfrozen mask_decoder",
        "trainable_params": n_train,
        "frozen_params": n_frozen,
        "total_params": n_train + n_frozen,
        "prompt_protocol": {
            "mode": "zero_prompt_global_auto",
            "placeholder_point": list(ZERO_PROMPT_POINT),
            "placeholder_label": ZERO_PROMPT_LABEL,
            "uses_external_localizer": False,
            "uses_multiscale_patches": False,
        },
        "training": {
            "epochs": args.epochs,
            "warmup_epochs": args.warmup_epochs,
            "val_interval": args.val_interval,
            "optimizer": "AdamW",
            "peak_lr": args.lr,
            "weight_decay": args.weight_decay,
            "lr_decay_factor": 0.98,
            "min_lr": args.min_lr,
            "loss": "0.5*BCEWithLogitsLoss + 0.5*DiceLoss(smooth=1.0)",
            "batch_size": 1,
            "precision": "FP32",
            "seed": args.seed,
            "threshold": args.threshold,
        },
        "splits": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows), "splits_sha256": splits_sha},
        "base_weights_sha256": w_sha,
        "code_sha256": code_digests,
    }
    cfg_bytes = (json.dumps(config, indent=2) + "\n").encode("utf-8")
    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
    store.save_bytes("config.json", cfg_bytes)

    sam_transform = ResizeLongestSide(1024)
    trainable_params = [p for p in sam.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=1.0, weight_decay=args.weight_decay)

    def lr_lambda(ep: int) -> float:
        if ep <= args.warmup_epochs:
            return max(args.min_lr, args.lr * ep / max(args.warmup_epochs, 1))
        return max(args.min_lr, args.lr * (0.98 ** (ep - args.warmup_epochs)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    train_ds = UnifiedZeroPromptDataset(args.dataset_root, train_rows, is_training=True)

    history: list[dict[str, Any]] = []
    best_val_dice = -1.0
    best_val_iou = -1.0
    best_epoch = -1
    global_step = 0
    t_train_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, args.epochs + 1):
        scheduler.step(epoch)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        gen = torch.Generator()
        gen.manual_seed(args.seed + epoch)
        loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=2, pin_memory=True, generator=gen)

        sam.train()
        ep_loss = 0.0
        ep_t0 = time.perf_counter()
        first_step_logged = False
        for step_idx, (img_t, gt_t, _) in enumerate(loader, 1):
            logits, probs = joint_medsam_forward_logits(sam, sam_transform, img_t, device)
            loss = dice_bce_loss(logits, probs, gt_t.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch} step {step_idx}: {loss}")
            optimizer.zero_grad()
            loss.backward()
            if epoch == 1 and not first_step_logged:
                gn = float(torch.sqrt(sum((p.grad.detach().float() ** 2).sum() for p in trainable_params if p.grad is not None)).item())
                print(f"[FIRST STEP] epoch=1 step=1 loss={float(loss.item()):.6f} grad_norm={gn:.6f} lr={cur_lr:.6e}", flush=True)
                first_step_logged = True
            optimizer.step()
            ep_loss += float(loss.item())
            global_step += 1

        mean_loss = ep_loss / len(loader)
        ep_sec = time.perf_counter() - ep_t0

        val_dice = None
        val_iou = None
        val_pos_dice = None
        is_best = False
        if epoch % args.val_interval == 0 or epoch == args.epochs:
            _, val_sum = eval_split(sam, sam_transform, args.dataset_root, val_rows, args.threshold, device)
            val_dice = float(val_sum["all"]["metrics"]["dice"]["patient_macro"])
            val_iou = float(val_sum["all"]["metrics"]["iou"]["patient_macro"])
            val_pos_dice = val_sum["gt_positive"]["metrics"]["dice"]["patient_macro"]
            if (val_dice > best_val_dice) or (val_dice == best_val_dice and val_iou > best_val_iou):
                best_val_dice, best_val_iou, best_epoch = val_dice, val_iou, epoch
                is_best = True
                ckpt_obj = {
                    "epoch": epoch, "global_step": global_step,
                    "trainable_state_dict": capture_trainable_state(sam),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_dice": best_val_dice, "best_val_iou": best_val_iou, "best_epoch": best_epoch,
                    "rng_state": capture_rng_state(),
                    "splits_sha256": splits_sha, "config_sha256": cfg_sha, "base_weights_sha256": w_sha,
                }
                save_checkpoint_atomic(store, "checkpoints/best_val_dice.pth", ckpt_obj)

        history.append({
            "epoch": epoch, "lr": cur_lr, "train_loss": mean_loss, "epoch_sec": round(ep_sec, 2),
            "val_dice_all": val_dice, "val_iou_all": val_iou, "val_dice_pos": val_pos_dice, "is_best": is_best,
        })
        write_csv_atomic(store, "training_history.csv", history, list(history[0].keys()))
        print(f"[Epoch {epoch:02d}/{args.epochs:02d}] lr={cur_lr:.2e} loss={mean_loss:.4f} sec={ep_sec:.1f}"
              + (f" | val_all_dice={val_dice:.4f} val_pos_dice={val_pos_dice:.4f} best={is_best}" if val_dice is not None else ""), flush=True)

        # Save last checkpoint every val_interval or final epoch
        if epoch % args.val_interval == 0 or epoch == args.epochs:
            last_obj = {
                "epoch": epoch, "global_step": global_step,
                "trainable_state_dict": capture_trainable_state(sam),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_dice": best_val_dice, "best_val_iou": best_val_iou, "best_epoch": best_epoch,
                "rng_state": capture_rng_state(),
                "splits_sha256": splits_sha, "config_sha256": cfg_sha, "base_weights_sha256": w_sha,
            }
            save_checkpoint_atomic(store, "checkpoints/last.pth", last_obj)

    train_peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    total_train_sec = time.perf_counter() - t_train_start

    # Formal Test Evaluation using FROZEN best validation checkpoint
    best_ckpt = store.local_root / "checkpoints" / "best_val_dice.pth"
    best_ckpt_sha = sha256_file(best_ckpt)
    load_trainable_state(sam, best_ckpt, device)
    torch.cuda.reset_peak_memory_stats(device)
    test_records, test_sum = eval_split(
        sam, sam_transform, args.dataset_root, test_rows, args.threshold, device,
        save_pred_dir=store.local_root / "predictions",
    )
    infer_peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    write_csv_atomic(store, "per_sample.csv", test_records, list(test_records[0].keys()))

    summary = {
        "exp_id": exp_id,
        "task_id": args.task,
        "model_architecture": "Unified Zero-Prompt Joint-LoRA MedSAM ViT-B",
        "threshold": args.threshold,
        "best_val_epoch": best_epoch,
        "best_val_dice_all": best_val_dice,
        "best_val_iou_all": best_val_iou,
        "best_ckpt_sha256": best_ckpt_sha,
        "trainable_params": n_train,
        "frozen_params": n_frozen,
        "total_params": n_train + n_frozen,
        "train_peak_memory_gib": round(train_peak_gib, 3),
        "infer_peak_memory_gib": round(infer_peak_gib, 3),
        "total_train_sec": round(total_train_sec, 2),
        "splits_sha256": splits_sha,
        "base_weights_sha256": w_sha,
        "config_sha256": cfg_sha,
        "test": test_sum,
    }
    store.save_bytes("summary.json", (json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    run_meta = {
        "exp_id": exp_id, "task_id": args.task, "status": "LOCAL_COMPLETE_OSS_MIRROR_PENDING" if not live_oss["writable"] else "COMPLETED",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_train_sec": round(total_train_sec, 2),
        "train_peak_memory_gib": round(train_peak_gib, 3),
        "infer_peak_memory_gib": round(infer_peak_gib, 3),
    }
    store.save_bytes("run_meta.json", (json.dumps(run_meta, indent=2) + "\n").encode("utf-8"))
    print(f"DONE {exp_id}: best_ep={best_epoch} | test_all_dice={test_sum['all']['metrics']['dice']['patient_macro']:.4f} "
          f"| test_pos_dice={test_sum['gt_positive']['metrics']['dice']['patient_macro']:.4f} "
          f"| test_all_iou={test_sum['all']['metrics']['iou']['patient_macro']:.4f} "
          f"| hd95={test_sum['all']['metrics']['hd95']['patient_macro']:.2f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=("chase_db1", "ultrasound"), required=True)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("/root/cv-work-sam-octa/inputs/medsam_vit_b.pth"))
    p.add_argument("--sam-octa-code", type=Path, default=Path("/root/cv-work-sam-octa/code/SAM-OCTA-extend"))
    p.add_argument("--failover-parent", type=Path, default=Path("/root/cv-work-sam-octa/failover/UNIFIED_JOINT_LORA"))
    p.add_argument("--oss-mirror-parent", type=Path, default=Path("/workspace/research/cv-work-sam-octa/outputs/UNIFIED_JOINT_LORA"))
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--val-interval", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--threshold", type=float, default=0.50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--preflight-only", action="store_true")
    args = p.parse_args()
    if args.preflight_only:
        run_preflight(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
