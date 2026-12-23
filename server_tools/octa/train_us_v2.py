#!/usr/bin/env python3
"""Stages 2-5: Ultrasound Joint-LoRA MedSAM Optimization Training (EXP-US-V2-002 .. 005).

Modes:
  - neg_weight -> EXP-US-V2-002-NEGATIVE-WEIGHT (0.25x loss on GT-negative images)
  - balanced   -> EXP-US-V2-003-BALANCED-SAMPLING (60:40 Pos:Neg controlled patient-balanced sampling)
  - tversky    -> EXP-US-V2-004-TVERSKY (alpha=0.3 FP, beta=0.7 FN Tversky on GT-positive images)
  - combined   -> EXP-US-V2-005-COMBINED (60:40 sampling + Pos BCE+Tversky + Neg 0.5x BCE+Dice)

Strictly keeps test split untouched during training and validation.
Saves per-epoch checkpoints, every-500-step recovery checkpoints, and full validation threshold sweeps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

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
    restore_rng_state,
    save_checkpoint_atomic,
    set_global_seed,
    write_csv_atomic,
)
from train_exp_faz_003_medsam_joint import (
    build_joint_medsam,
    capture_trainable_state,
    joint_medsam_forward_logits,
    load_trainable_state,
)
from train_unified_joint_lora import (
    EXPECTED_FROZEN,
    EXPECTED_TRAINABLE,
    UnifiedZeroPromptDataset,
    load_rgb_and_mask,
    read_split_rows,
)
from us_v2_common import (
    EXPECTED_MEDSAM_SHA256,
    EXPECTED_SPLITS_SHA256,
    REF_VAL_ALL_DICE,
    build_stratified_epoch_indices,
    compute_us_v2_loss,
    evaluate_prob_dict_fast,
    scan_validation_thresholds,
    select_best_candidate,
)

MODE_TO_EXP = {
    "neg_weight": ("EXP-US-V2-002-NEGATIVE-WEIGHT", "Negative Loss Reweighting (0.25x neg)"),
    "balanced": ("EXP-US-V2-003-BALANCED-SAMPLING", "Positive-Negative Balanced Training (60:40)"),
    "tversky": ("EXP-US-V2-004-TVERSKY", "Recall-Oriented Tversky Loss (alpha=0.3, beta=0.7)"),
    "combined": ("EXP-US-V2-005-COMBINED", "Combined (60:40 + Pos Tversky + Neg 0.5x)"),
}


def _make_epoch_indices(rows: list[dict[str, str]], mode: str, epoch: int, seed: int) -> tuple[list[int], dict[str, Any]]:
    if mode in ("balanced", "combined"):
        return build_stratified_epoch_indices(rows, epoch=epoch, seed=seed, pos_ratio=0.60, total_samples=len(rows))
    rng = np.random.default_rng(seed + epoch)
    indices = rng.permutation(len(rows)).tolist()
    n_pos = sum(1 for i in indices if rows[i].get("has_foreground") == "1")
    return indices, {
        "epoch": epoch,
        "total_drawn": len(indices),
        "n_pos_drawn": n_pos,
        "n_neg_drawn": len(indices) - n_pos,
        "actual_pos_ratio": round(n_pos / len(indices), 6),
        "unique_samples": len(indices),
        "unique_coverage_ratio": 1.0,
        "max_repeat_count": 1,
        "n_patients_covered": len({rows[i]["patient_id"] for i in indices}),
    }


@torch.inference_mode()
def infer_val_prob_maps(sam, sam_transform, dataset_root: Path, val_rows: list[dict[str, str]], device: torch.device):
    sam.eval()
    probs_map: dict[str, np.ndarray] = {}
    gt_map: dict[str, np.ndarray] = {}
    times_ms = []
    for r in val_rows:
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
    return probs_map, gt_map, float(np.mean(times_ms))


def run_preflight(args: argparse.Namespace) -> None:
    from segment_anything.utils.transforms import ResizeLongestSide
    device = torch.device("cuda:0")
    assert sha256_file(args.weights) == EXPECTED_MEDSAM_SHA256
    assert sha256_file(args.dataset_root / "splits.csv") == EXPECTED_SPLITS_SHA256
    set_global_seed(args.seed)
    sam, n_train, n_frozen = build_joint_medsam(args.weights, args.sam_octa_code, device)
    assert n_train == EXPECTED_TRAINABLE and n_frozen == EXPECTED_FROZEN

    train_rows = read_split_rows(args.dataset_root, "train")
    pos_idx = next(i for i, r in enumerate(train_rows) if r.get("has_foreground") == "1")
    neg_idx = next(i for i, r in enumerate(train_rows) if r.get("has_foreground") != "1")
    ds = UnifiedZeroPromptDataset(args.dataset_root, train_rows, is_training=True)
    sam_transform = ResizeLongestSide(1024)

    frozen_names = [n for n, p in sam.named_parameters() if not p.requires_grad][:5]
    frozen_before = {n: p.detach().clone() for n, p in sam.named_parameters() if n in frozen_names}
    opt = optim.AdamW([p for p in sam.parameters() if p.requires_grad], lr=1e-4, weight_decay=1e-4)

    sam.train()
    torch.cuda.reset_peak_memory_stats(device)
    losses_out = {}
    for tag, idx, is_pos in (("pos", pos_idx, True), ("neg", neg_idx, False)):
        img_t, gt_t, sid = ds[idx]
        logits, probs = joint_medsam_forward_logits(sam, sam_transform, img_t.unsqueeze(0), device)
        assert tuple(probs.shape[-2:]) == (420, 580), f"Bad output shape: {probs.shape}"
        loss = compute_us_v2_loss(args.mode, logits, probs, gt_t.unsqueeze(0).to(device), is_positive=is_pos)
        assert torch.isfinite(loss), f"Non-finite {tag} loss: {loss}"
        opt.zero_grad()
        loss.backward()
        gn = float(torch.sqrt(sum((p.grad.detach().float() ** 2).sum() for p in sam.parameters() if p.grad is not None)).item())
        assert np.isfinite(gn) and gn > 0, f"Bad grad norm {tag}: {gn}"
        opt.step()
        losses_out[tag] = (sid, round(float(loss.item()), 4), round(gn, 4))

    for n in frozen_names:
        assert torch.equal(dict(sam.named_parameters())[n].detach(), frozen_before[n]), f"Frozen param changed: {n}"

    # Verify checkpoint atomic save & reload
    tmp_store = FailoverRunStore(args.failover_parent, args.oss_mirror_parent, "_preflight_tmp", torch.cuda.get_device_name(0))
    payload = {"trainable_state_dict": capture_trainable_state(sam), "optimizer_state_dict": opt.state_dict()}
    rec = save_checkpoint_atomic(tmp_store, "checkpoints/preflight_test.pth", payload)
    load_trainable_state(sam, tmp_store.local_root / "checkpoints/preflight_test.pth", device)
    (tmp_store.local_root / "checkpoints/preflight_test.pth").unlink(missing_ok=True)

    # Verify epoch 1 sampler
    idxs, sstats = _make_epoch_indices(train_rows, args.mode, epoch=1, seed=args.seed)
    assert len(idxs) == 3908
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"[PREFLIGHT PASS {args.mode}] trainable={n_train:,} pos={losses_out['pos']} neg={losses_out['neg']} "
          f"sampler_pos_ratio={sstats['actual_pos_ratio']:.3f} ckpt_sha={rec['sha256'][:12]} peak_mem={peak_gib:.2f} GiB", flush=True)


def run_train(args: argparse.Namespace) -> None:
    from segment_anything.utils.transforms import ResizeLongestSide
    device = torch.device("cuda:0")
    exp_id, exp_name = MODE_TO_EXP[args.mode]
    print(f"=== {exp_id}: {exp_name} ===", flush=True)
    print_accelerator_summary("0")

    w_sha = sha256_file(args.weights)
    splits_sha = sha256_file(args.dataset_root / "splits.csv")
    assert w_sha == EXPECTED_MEDSAM_SHA256
    assert splits_sha == EXPECTED_SPLITS_SHA256

    live_oss = probe_oss_writable(args.oss_mirror_parent / exp_id)
    store = FailoverRunStore(args.failover_parent, args.oss_mirror_parent, exp_id, torch.cuda.get_device_name(0))

    # Skip if already completed cleanly
    done_marker = store.local_root / "val_complete_summary.json"
    if done_marker.is_file() and not args.force_restart:
        print(f"[SKIP] {exp_id} already completed at {done_marker}", flush=True)
        return

    set_global_seed(args.seed)
    sam, n_train, n_frozen = build_joint_medsam(args.weights, args.sam_octa_code, device)
    assert n_train == EXPECTED_TRAINABLE and n_frozen == EXPECTED_FROZEN

    train_rows = read_split_rows(args.dataset_root, "train")
    val_rows = read_split_rows(args.dataset_root, "val")
    assert len(train_rows) == 3908 and len(val_rows) == 837

    code_digests = compute_code_digest([Path(__file__), CODE_DIR / "us_v2_common.py", CODE_DIR / "train_exp_faz_003_medsam_joint.py"])
    config = {
        "exp_id": exp_id,
        "exp_name": exp_name,
        "mode": args.mode,
        "task_id": "ultrasound",
        "model_architecture": "Unified Zero-Prompt Joint-LoRA MedSAM ViT-B",
        "adaptation": "enable_joint(depth=12, rank=8, alpha=16) + unfrozen mask_decoder",
        "trainable_params": n_train,
        "frozen_params": n_frozen,
        "total_params": n_train + n_frozen,
        "prompt_protocol": {
            "mode": "zero_prompt_global_auto",
            "placeholder_point": list(ZERO_PROMPT_POINT),
            "placeholder_label": ZERO_PROMPT_LABEL,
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
            "batch_size": 1,
            "grad_accum": 1,
            "precision": "FP32",
            "seed": args.seed,
            "step_ckpt_interval": 500,
        },
        "splits": {"train": len(train_rows), "val": len(val_rows), "splits_sha256": splits_sha},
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
    val_candidates: list[dict[str, Any]] = []
    seen_train_indices: set[int] = set()
    start_epoch = 1
    resume_step_in_epoch = 0
    global_step = 0

    # Auto-resume from latest step or epoch checkpoint if present
    step_ckpt_p = store.local_root / "checkpoints" / "step_latest.pth"
    last_ckpt_p = store.local_root / "checkpoints" / "last.pth"
    resume_p = None
    if args.resume:
        if step_ckpt_p.is_file() and last_ckpt_p.is_file():
            s_ck = torch.load(step_ckpt_p, map_location="cpu", weights_only=False)
            l_ck = torch.load(last_ckpt_p, map_location="cpu", weights_only=False)
            resume_p = step_ckpt_p if s_ck.get("global_step", 0) > l_ck.get("global_step", 0) else last_ckpt_p
        elif step_ckpt_p.is_file():
            resume_p = step_ckpt_p
        elif last_ckpt_p.is_file():
            resume_p = last_ckpt_p

    if resume_p is not None:
        ck = load_trainable_state(sam, resume_p, device)
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        if "rng_state" in ck:
            restore_rng_state(ck["rng_state"])
        global_step = int(ck.get("global_step", 0))
        if ck.get("is_mid_epoch", False):
            start_epoch = int(ck["epoch"])
            resume_step_in_epoch = int(ck["step_in_epoch"])
        else:
            start_epoch = int(ck["epoch"]) + 1
            resume_step_in_epoch = 0
        seen_train_indices = set(ck.get("seen_train_indices", []))
        if (store.local_root / "val_candidates.json").is_file():
            val_candidates = json.loads((store.local_root / "val_candidates.json").read_text(encoding="utf-8"))
        print(f"[RESUME] Loaded {resume_p.name} -> start_epoch={start_epoch}, step_in_epoch={resume_step_in_epoch}, global_step={global_step}", flush=True)

    t_train_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(start_epoch, args.epochs + 1):
        scheduler.step(epoch)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        ep_indices, sampler_stats = _make_epoch_indices(train_rows, args.mode, epoch=epoch, seed=args.seed)
        seen_train_indices.update(ep_indices)

        # Support mid-epoch resume cleanly
        skip_n = resume_step_in_epoch if epoch == start_epoch else 0
        active_indices = ep_indices[skip_n:]
        sub_ds = Subset(train_ds, active_indices)
        loader = DataLoader(sub_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

        sam.train()
        ep_t0 = time.perf_counter()
        pos_losses, neg_losses = [], []
        pos_areas, neg_areas = [], []
        grad_norms = []
        first_step_logged = False

        for local_i, (img_t, gt_t, _) in enumerate(loader, 1):
            step_in_ep = skip_n + local_i
            is_pos = bool(gt_t.sum().item() > 0)
            logits, probs = joint_medsam_forward_logits(sam, sam_transform, img_t, device)
            loss = compute_us_v2_loss(args.mode, logits, probs, gt_t.to(device), is_positive=is_pos)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={epoch} step={step_in_ep}: {loss}")
            optimizer.zero_grad()
            loss.backward()
            gn = float(torch.sqrt(sum((p.grad.detach().float() ** 2).sum() for p in trainable_params if p.grad is not None)).item())
            if not np.isfinite(gn):
                raise RuntimeError(f"Non-finite grad_norm at ep={epoch} step={step_in_ep}")
            if epoch == 1 and step_in_ep == 1 and not first_step_logged:
                print(f"[FIRST STEP] exp={exp_id} ep=1 step=1 is_pos={is_pos} loss={float(loss.item()):.6f} grad_norm={gn:.6f} lr={cur_lr:.6e}", flush=True)
                first_step_logged = True
            optimizer.step()
            global_step += 1

            pred_area = int((probs.detach() > 0.50).sum().item())
            if is_pos:
                pos_losses.append(float(loss.item()))
                pos_areas.append(pred_area)
            else:
                neg_losses.append(float(loss.item()))
                neg_areas.append(pred_area)
            grad_norms.append(gn)

            if step_in_ep % 500 == 0:
                step_payload = {
                    "exp_id": exp_id, "epoch": epoch, "step_in_epoch": step_in_ep, "is_mid_epoch": True,
                    "global_step": global_step,
                    "trainable_state_dict": capture_trainable_state(sam),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "rng_state": capture_rng_state(),
                    "sampler_stats": sampler_stats,
                    "seen_train_indices": sorted(seen_train_indices),
                    "splits_sha256": splits_sha, "config_sha256": cfg_sha, "base_weights_sha256": w_sha,
                }
                save_checkpoint_atomic(store, "checkpoints/step_latest.pth", step_payload)

        resume_step_in_epoch = 0
        ep_sec = time.perf_counter() - ep_t0
        mean_pos_loss = float(np.mean(pos_losses)) if pos_losses else None
        mean_neg_loss = float(np.mean(neg_losses)) if neg_losses else None
        mean_all_loss = float(np.mean(pos_losses + neg_losses)) if (pos_losses or neg_losses) else None

        # Always save end-of-epoch recovery checkpoint
        ep_ckpt_payload = {
            "exp_id": exp_id, "epoch": epoch, "step_in_epoch": len(ep_indices), "is_mid_epoch": False,
            "global_step": global_step,
            "trainable_state_dict": capture_trainable_state(sam),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "rng_state": capture_rng_state(),
            "sampler_stats": sampler_stats,
            "seen_train_indices": sorted(seen_train_indices),
            "splits_sha256": splits_sha, "config_sha256": cfg_sha, "base_weights_sha256": w_sha,
        }
        save_checkpoint_atomic(store, "checkpoints/last.pth", ep_ckpt_payload)

        val_all_50 = val_pos_50 = val_cal_all = val_cal_pos = None
        if epoch % args.val_interval == 0 or epoch == args.epochs:
            ep_ck_rec = save_checkpoint_atomic(store, f"checkpoints/epoch_{epoch:02d}.pth", ep_ckpt_payload)
            probs_map, gt_map, val_infer_ms = infer_val_prob_maps(sam, sam_transform, args.dataset_root, val_rows, device)
            _, val_50_sum = evaluate_prob_dict_fast(probs_map, gt_map, val_rows, t_seg=0.50, t_presence=None, compute_hd95=True, include_bootstrap=False)
            val_all_50 = val_50_sum["all"]["metrics"]["dice"]["patient_macro"]
            val_pos_50 = val_50_sum["gt_positive"]["metrics"]["dice"]["patient_macro"]

            scan = scan_validation_thresholds(probs_map, gt_map, val_rows, compute_hd95_for_single=False)
            all_cands = scan["single"] + scan["dual"]
            for c in all_cands:
                c["exp_id"] = exp_id
                c["epoch"] = epoch
                c["ckpt_relpath"] = f"checkpoints/epoch_{epoch:02d}.pth"
                c["ckpt_sha256"] = ep_ck_rec["sha256"]
            sel_ep = select_best_candidate(all_cands, d_all_ref=REF_VAL_ALL_DICE, max_drop=0.015)
            val_cal_all = sel_ep["selected"]["all_dice"]
            val_cal_pos = sel_ep["selected"]["pos_dice"]

            val_candidates.append({
                "exp_id": exp_id,
                "epoch": epoch,
                "ckpt_relpath": f"checkpoints/epoch_{epoch:02d}.pth",
                "ckpt_sha256": ep_ck_rec["sha256"],
                "val_infer_ms": round(val_infer_ms, 2),
                "fixed_050": {
                    "exp_id": exp_id, "epoch": epoch, "scheme": "single", "t_presence": None, "t_seg": 0.50,
                    "ckpt_relpath": f"checkpoints/epoch_{epoch:02d}.pth", "ckpt_sha256": ep_ck_rec["sha256"],
                    "all_dice": val_all_50,
                    "pos_dice": val_pos_50,
                    "all_iou": val_50_sum["all"]["metrics"]["iou"]["patient_macro"],
                    "pos_iou": val_50_sum["gt_positive"]["metrics"]["iou"]["patient_macro"],
                    "recall": val_50_sum["all"]["metrics"]["recall"]["patient_macro"],
                    "hd95": val_50_sum["all"]["metrics"]["hd95"]["patient_macro"],
                    "pos_empty_rate": val_50_sum["rates"]["pos_empty_rate"],
                    "neg_fp_rate": val_50_sum["rates"]["neg_fp_rate"],
                },
                "best_calibrated": sel_ep,
                "single_sweep": [{k: v for k, v in r.items() if k != "per_patient"} for r in scan["single"]],
                "dual_sweep": scan["dual"],
            })
            store.save_bytes("val_candidates.json", (json.dumps(val_candidates, indent=2) + "\n").encode("utf-8"))

        history.append({
            "epoch": epoch, "lr": cur_lr, "epoch_sec": round(ep_sec, 2),
            "n_pos_train": len(pos_losses), "n_neg_train": len(neg_losses),
            "train_loss_all": round(mean_all_loss, 6) if mean_all_loss is not None else None,
            "train_loss_pos": round(mean_pos_loss, 6) if mean_pos_loss is not None else None,
            "train_loss_neg": round(mean_neg_loss, 6) if mean_neg_loss is not None else None,
            "mean_pos_pred_area": round(float(np.mean(pos_areas)), 1) if pos_areas else 0.0,
            "mean_neg_pred_area": round(float(np.mean(neg_areas)), 1) if neg_areas else 0.0,
            "mean_grad_norm": round(float(np.mean(grad_norms)), 4) if grad_norms else 0.0,
            "unique_epoch_coverage": sampler_stats["unique_coverage_ratio"],
            "cumulative_train_coverage": round(len(seen_train_indices) / len(train_rows), 6),
            "max_repeat_count": sampler_stats["max_repeat_count"],
            "val_all_dice_050": val_all_50,
            "val_pos_dice_050": val_pos_50,
            "val_cal_all_dice": val_cal_all,
            "val_cal_pos_dice": val_cal_pos,
        })
        write_csv_atomic(store, "training_history.csv", history, list(history[0].keys()))
        print(f"[{exp_id} Ep {epoch:02d}/{args.epochs:02d}] lr={cur_lr:.2e} loss={mean_all_loss:.4f} "
              f"(pos={mean_pos_loss:.4f}, neg={mean_neg_loss:.4f}) gn={np.mean(grad_norms):.3f} sec={ep_sec:.1f}"
              + (f" | val50 all={val_all_50:.4f} pos={val_pos_50:.4f} | valCal all={val_cal_all:.4f} pos={val_cal_pos:.4f}" if val_all_50 is not None else ""),
              flush=True)

    train_peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    total_train_sec = time.perf_counter() - t_train_start

    # Summarize best fixed-0.50 and best calibrated candidate across all val epochs
    fixed_cands = [v["fixed_050"] for v in val_candidates]
    cal_cands = [v["best_calibrated"]["selected"] for v in val_candidates]
    sel_fixed = select_best_candidate(fixed_cands, d_all_ref=REF_VAL_ALL_DICE, max_drop=0.015)
    sel_cal = select_best_candidate(cal_cands, d_all_ref=REF_VAL_ALL_DICE, max_drop=0.015)

    val_complete = {
        "exp_id": exp_id,
        "exp_name": exp_name,
        "mode": args.mode,
        "status": "VAL_COMPLETE",
        "trainable_params": n_train,
        "frozen_params": n_frozen,
        "total_params": n_train + n_frozen,
        "train_peak_memory_gib": round(train_peak_gib, 3),
        "total_train_sec": round(total_train_sec, 2),
        "cumulative_train_coverage": round(len(seen_train_indices) / len(train_rows), 6),
        "selection_fixed_050": sel_fixed,
        "selection_calibrated": sel_cal,
        "config_sha256": cfg_sha,
        "base_weights_sha256": w_sha,
        "splits_sha256": splits_sha,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    store.save_bytes("val_complete_summary.json", (json.dumps(val_complete, indent=2) + "\n").encode("utf-8"))
    store.save_bytes("run_meta.json", (json.dumps({
        "exp_id": exp_id,
        "oss_writable": live_oss["writable"],
        "persistence_status": "LOCAL_COMPLETE_OSS_MIRROR_PENDING" if not live_oss["writable"] else "COMPLETED",
        "total_train_sec": round(total_train_sec, 2),
        "train_peak_memory_gib": round(train_peak_gib, 3),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2) + "\n").encode("utf-8"))
    print(f"DONE_VAL {exp_id}: fixed50(ep={sel_fixed['selected']['epoch']} all={sel_fixed['selected']['all_dice']:.4f} pos={sel_fixed['selected']['pos_dice']:.4f}) "
          f"| cal(ep={sel_cal['selected']['epoch']} {sel_cal['selected']['scheme']} Tp={sel_cal['selected']['t_presence']} Ts={sel_cal['selected']['t_seg']} "
          f"all={sel_cal['selected']['all_dice']:.4f} pos={sel_cal['selected']['pos_dice']:.4f})", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=tuple(MODE_TO_EXP.keys()), required=True)
    p.add_argument("--dataset-root", type=Path, default=Path("/root/cv-work-sam-octa/datasets/ultrasound"))
    p.add_argument("--weights", type=Path, default=Path("/root/cv-work-sam-octa/inputs/medsam_vit_b.pth"))
    p.add_argument("--sam-octa-code", type=Path, default=Path("/root/cv-work-sam-octa/code/SAM-OCTA-extend"))
    p.add_argument("--failover-parent", type=Path, default=Path("/root/cv-work-sam-octa/failover/ULTRASOUND_OPT_V2"))
    p.add_argument("--oss-mirror-parent", type=Path, default=Path("/workspace/research/cv-work-sam-octa/outputs/ULTRASOUND_OPT_V2"))
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--val-interval", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force-restart", action="store_true")
    p.add_argument("--preflight-only", action="store_true")
    args = p.parse_args()
    if args.preflight_only:
        run_preflight(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
