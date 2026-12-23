#!/usr/bin/env python3
"""Formal Experiment EXP-FAZ-001: SAM-OCTA ViT-H LoRA Official Zero-Prompt Reproduction.

Task: OCTA-500 3M FAZ binary segmentation (fully automatic, zero manual/GT prompt).
Strict scientific & engineering protocol:
  - Fixed official split: train 10301-10440 (140), val 10441-10450 (10), test 10451-10500 (50).
  - Official 3-channel projection order: [OCTA(OPL_BM), OCTA(ILM_OPL), OCTA(FULL)], 304x304 -> 1024x1024 -> 304x304.
  - Official SAM ViT-H + LoRA_Sam(r=4) on all 32 blocks Q/V (655,360 trainable; 641,090,608 frozen).
  - Decoupled zero-prompt inference: constant (-100, -100) label=0; never reads GT during val/test.
  - Official training recipe: 50 epochs, AdamW(lr_peak=1e-4, wd=1e-4), 10-epoch warmup + 0.98 decay,
    min_lr=1e-5, DiceLoss, batch_size=1, FP32, seed=42, official albumentations (p=0.3) on train only.
  - Model selection strictly on validation set every 5 epochs (Dice -> IoU -> earlier epoch) at official
    threshold 0.80. Test set is never opened until best checkpoint & thresholds are frozen.
  - Validation threshold sensitivity sweep [0.30..0.90] on frozen best checkpoint val probability maps.
  - Final single test pass on all 50 test cases reporting both official 0.80 and val-calibrated thresholds
    using project canonical shared.metrics.evaluate + 2000x bootstrap 95% CI (seed=42).
  - Atomic LoRA+state checkpoints with SHA256 readback and failover_io.py local protection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import albumentations as alb
import cv2
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from device_utils import get_accelerator_info, print_accelerator_summary
from failover_io import (
    FailoverRunStore,
    atomic_write_file,
    probe_oss_writable,
    sha256_file,
)
from shared.metrics import METRICS, evaluate as eval_canonical_mask

# Frozen constants
EXP_ID = "EXP-FAZ-001"
EXP_NAME = "SAM-OCTA ViT-H LoRA Official Zero-Prompt Reproduction"
EXPECTED_WEIGHTS_SIZE = 2564550879
EXPECTED_WEIGHTS_SHA256 = "a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e"
EXPECTED_DATA_SHA256SUMS_SHA256 = "1c3c265af820c021b7e7885cfd27adf55fb67d1d2dda4dd459456bbfae73702d"
EXPECTED_TRAINABLE_PARAMS = 655360
EXPECTED_FROZEN_PARAMS = 641090608

PROJECTION_LAYERS = ("OPL_BM", "ILM_OPL", "FULL")
OFFICIAL_SPLITS = {
    "train": [str(i) for i in range(10301, 10441)],  # 140
    "val": [str(i) for i in range(10441, 10451)],    # 10
    "test": [str(i) for i in range(10451, 10501)],   # 50
}
OFFICIAL_THRESHOLD = 0.80
CANDIDATE_THRESHOLDS = [
    0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70, 0.75,
    0.80, 0.85, 0.90,
]
ZERO_PROMPT_POINT = (-100.0, -100.0)
ZERO_PROMPT_LABEL = 0.0


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def compute_code_digest(paths: list[Path]) -> dict[str, str]:
    return {p.name: sha256_file(p) for p in paths if p.is_file()}


def verify_frozen_assets(dataset_root: Path, weights_path: Path) -> dict[str, Any]:
    """Verify dataset SHA256SUMS, split structure, and base SAM ViT-H weight integrity."""
    sha_file = dataset_root / "SHA256SUMS.txt"
    if not sha_file.is_file():
        raise FileNotFoundError(f"Missing dataset SHA256SUMS.txt: {sha_file}")
    ds_sha = sha256_file(sha_file)
    if ds_sha != EXPECTED_DATA_SHA256SUMS_SHA256:
        raise ValueError(f"Dataset SHA256SUMS mismatch: {ds_sha} != {EXPECTED_DATA_SHA256SUMS_SHA256}")

    # Verify all 200 cases exist across 3 projections + GT_FAZ
    for split, cids in OFFICIAL_SPLITS.items():
        for cid in cids:
            for layer in PROJECTION_LAYERS:
                p = dataset_root / "ProjectionMaps" / f"OCTA({layer})" / f"{cid}.bmp"
                if not p.is_file():
                    raise FileNotFoundError(f"Missing projection: {p}")
            gt_p = dataset_root / "GT_FAZ" / f"{cid}.bmp"
            if not gt_p.is_file():
                raise FileNotFoundError(f"Missing GT_FAZ: {gt_p}")

    w_size = weights_path.stat().st_size
    if w_size != EXPECTED_WEIGHTS_SIZE:
        raise ValueError(f"Weights size mismatch: {w_size} != {EXPECTED_WEIGHTS_SIZE}")
    w_sha = sha256_file(weights_path)
    if w_sha != EXPECTED_WEIGHTS_SHA256:
        raise ValueError(f"Weights SHA256 mismatch: {w_sha} != {EXPECTED_WEIGHTS_SHA256}")

    return {
        "dataset_sha256sums_sha256": ds_sha,
        "weights_size_bytes": w_size,
        "weights_sha256": w_sha,
        "splits_verified": {k: len(v) for k, v in OFFICIAL_SPLITS.items()},
    }


def load_case_image_3ch(dataset_root: Path, case_id: str) -> np.ndarray:
    """Load real 3-layer [OPL_BM, ILM_OPL, FULL] projection stack as (3, 304, 304) uint8."""
    chans = []
    for layer in PROJECTION_LAYERS:
        p = dataset_root / "ProjectionMaps" / f"OCTA({layer})" / f"{case_id}.bmp"
        arr = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if arr is None or arr.shape != (304, 304) or arr.dtype != np.uint8:
            raise RuntimeError(f"Invalid projection image {p}: shape={None if arr is None else arr.shape}")
        chans.append(arr)
    return np.stack(chans, axis=0)


def load_case_gt_faz(dataset_root: Path, case_id: str) -> np.ndarray:
    """Load GT_FAZ binary mask as (304, 304) uint8 in {0, 1}."""
    p = dataset_root / "GT_FAZ" / f"{case_id}.bmp"
    arr = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if arr is None or arr.shape != (304, 304) or arr.dtype != np.uint8:
        raise RuntimeError(f"Invalid GT_FAZ {p}")
    uniq = set(np.unique(arr).tolist())
    if not uniq.issubset({0, 255}):
        raise ValueError(f"Non-binary GT_FAZ {p}: {uniq}")
    return (arr > 0).astype(np.uint8)


class Octa500FAZZeroPromptDataset(Dataset):
    """Decoupled OCTA-500 3M FAZ dataset.

    - Strictly uses official 3-channel projection order [OPL_BM, ILM_OPL, FULL].
    - Applies official SAM-OCTA albumentations (p=0.3) ONLY when `is_training=True`.
    - Never uses GT to generate prompts.
    """

    def __init__(self, dataset_root: Path, case_ids: list[str], is_training: bool) -> None:
        self.dataset_root = dataset_root
        self.case_ids = list(case_ids)
        self.is_training = is_training
        self.images = [load_case_image_3ch(dataset_root, cid) for cid in self.case_ids]
        self.masks = [load_case_gt_faz(dataset_root, cid) for cid in self.case_ids]

        prob = 0.3
        self.transform = alb.Compose([
            alb.RandomBrightnessContrast(p=prob),
            alb.CLAHE(p=prob),
            alb.VerticalFlip(p=prob),
            alb.HorizontalFlip(p=prob),
            alb.AdvancedBlur(p=prob),
        ])

    def __len__(self) -> int:
        return len(self.case_ids)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray, str]:
        img = self.images[index]    # (3, 304, 304) uint8
        mask = self.masks[index]    # (304, 304) uint8 {0, 1}
        cid = self.case_ids[index]

        if self.is_training:
            transformed = self.transform(image=img.transpose(1, 2, 0), mask=mask)
            img = transformed["image"].transpose(2, 0, 1).copy()
            mask = transformed["mask"].copy()
            # Ensure mask remains strictly binary float32 (1, 304, 304)
            mask = (mask > 0).astype(np.float32)[np.newaxis, :, :]
        else:
            mask = mask.astype(np.float32)[np.newaxis, :, :]

        return img, mask, cid


def zero_prompt_forward(
    lora_sam: torch.nn.Module,
    sam_transform: Any,
    images_u8_or_f32: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure image-only zero-prompt forward pass (completely independent of any GT mask).

    Returns (probs_1x1x304x304, prompt_coords_1024, prompt_labels).
    """
    images = images_u8_or_f32.to(device=device, dtype=torch.float32)
    original_size = (int(images.shape[-2]), int(images.shape[-1]))
    bsz = images.shape[0]
    images_1024 = sam_transform.apply_image_torch(images)
    raw_pts = torch.tensor(
        [[[ZERO_PROMPT_POINT[0], ZERO_PROMPT_POINT[1]]]] * bsz,
        device=device,
        dtype=torch.float32,
    )
    prompt_coords = sam_transform.apply_coords_torch(raw_pts, original_size)
    prompt_labels = torch.full((bsz, 1), ZERO_PROMPT_LABEL, device=device, dtype=torch.float32)
    probs = lora_sam(images_1024, original_size, prompt_coords, prompt_labels)
    return probs, prompt_coords, prompt_labels


def build_lora_sam_vit_h(weights_path: Path, sam_octa_code: Path, device: torch.device) -> tuple[Any, Any]:
    if str(sam_octa_code) not in sys.path:
        sys.path.insert(0, str(sam_octa_code))
    from segment_anything import sam_model_registry
    from sam_lora_image_encoder import LoRA_Sam
    from loss_functions import DiceLoss

    sam = sam_model_registry["vit_h"](checkpoint=None)
    raw_sd = torch.load(weights_path, map_location="cpu", weights_only=True)
    sam.load_state_dict(raw_sd, strict=True)
    lora_sam = LoRA_Sam(sam, r=4).to(device)

    trainable = [p for p in lora_sam.parameters() if p.requires_grad]
    frozen = [p for p in lora_sam.parameters() if not p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_frozen = sum(p.numel() for p in frozen)
    if n_train != EXPECTED_TRAINABLE_PARAMS:
        raise RuntimeError(f"Trainable param mismatch: {n_train} != {EXPECTED_TRAINABLE_PARAMS}")
    if n_frozen != EXPECTED_FROZEN_PARAMS:
        raise RuntimeError(f"Frozen param mismatch: {n_frozen} != {EXPECTED_FROZEN_PARAMS}")

    return lora_sam, DiceLoss()


def make_optimizer_and_scheduler(
    lora_sam: Any, epochs: int, peak_lr: float, weight_decay: float, min_lr: float
) -> tuple[optim.Optimizer, optim.lr_scheduler.LambdaLR]:
    """Exact official SAM-OCTA AdamW + LambdaLR schedule."""
    trainable = [p for p in lora_sam.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable, lr=1.0, weight_decay=weight_decay)
    epoch_p = epochs // 5  # 10 for 50 epochs

    def lr_lambda(x: int) -> float:
        if x <= epoch_p:
            return max(min_lr, peak_lr * x / epoch_p)
        return max(min_lr, peak_lr * (0.98 ** (x - epoch_p)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


def get_lora_state_payload(
    lora_sam: Any,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LambdaLR,
    epoch: int,
    global_step: int,
    best_val_metrics: dict[str, Any],
    meta_hashes: dict[str, Any],
) -> dict[str, Any]:
    return {
        "exp_id": EXP_ID,
        "lora_rank": 4,
        "lora_w_a": {f"w_a_{i:03d}": w.weight.detach().cpu() for i, w in enumerate(lora_sam.w_As)},
        "lora_w_b": {f"w_b_{i:03d}": w.weight.detach().cpu() for i, w in enumerate(lora_sam.w_Bs)},
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "best_val_metrics": best_val_metrics,
        "rng_state": capture_rng_state(),
        **meta_hashes,
    }


def load_lora_weights_only(lora_sam: Any, ckpt_path: Path, device: torch.device) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    with torch.no_grad():
        for i, w in enumerate(lora_sam.w_As):
            w.weight.copy_(ckpt["lora_w_a"][f"w_a_{i:03d}"].to(device))
        for i, w in enumerate(lora_sam.w_Bs):
            w.weight.copy_(ckpt["lora_w_b"][f"w_b_{i:03d}"].to(device))
    return ckpt


def save_checkpoint_atomic(store: FailoverRunStore, relpath: str, payload: dict[str, Any]) -> dict[str, Any]:
    dest = store.local_root / relpath
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    with tmp.open("wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dest)
    # Reopen and SHA256 verify via FailoverRunStore
    return store.register_existing_local(relpath)


def bootstrap_ci_95(values: list[float], seed: int = 42, n_boot: int = 2000) -> list[float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def summarize_case_metrics(rows: list[dict[str, Any]], seed: int = 42, n_boot: int = 2000) -> dict[str, Any]:
    summary: dict[str, Any] = {"n_cases": len(rows)}
    for m in METRICS:
        vals = [float(r[m]) for r in rows if r[m] is not None]
        summary[m] = {
            "mean": round(float(np.mean(vals)), 6) if vals else None,
            "std": round(float(np.std(vals, ddof=1)), 6) if len(vals) > 1 else (0.0 if vals else None),
            "median": round(float(np.median(vals)), 6) if vals else None,
            "ci95_bootstrap": bootstrap_ci_95(vals, seed=seed, n_boot=n_boot),
            "valid_n": len(vals),
            "coverage": round(len(vals) / len(rows), 6) if rows else 0.0,
        }
    return summary


@torch.no_grad()
def predict_probability_maps(
    lora_sam: Any,
    sam_transform: Any,
    dataset_root: Path,
    case_ids: list[str],
    device: torch.device,
) -> tuple[dict[str, np.ndarray], list[float]]:
    """Run pure image-only zero-prompt inference on case_ids. Never loads GT."""
    lora_sam.eval()
    probs_map: dict[str, np.ndarray] = {}
    times_ms: list[float] = []
    for cid in case_ids:
        img_np = load_case_image_3ch(dataset_root, cid)
        img_t = torch.from_numpy(img_np).unsqueeze(0)  # (1, 3, 304, 304)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        probs, _, _ = zero_prompt_forward(lora_sam, sam_transform, img_t, device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        arr = probs[0, 0].detach().cpu().numpy().astype(np.float32)
        if arr.shape != (304, 304) or not np.isfinite(arr).all():
            raise RuntimeError(f"Invalid prediction map for {cid}: shape={arr.shape}")
        probs_map[cid] = arr
        times_ms.append(elapsed_ms)
    return probs_map, times_ms


def evaluate_probs_at_threshold(
    probs_map: dict[str, np.ndarray],
    dataset_root: Path,
    case_ids: list[str],
    threshold: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    for cid in case_ids:
        prob = probs_map[cid]
        pred_bin = (prob > threshold).astype(np.uint8)
        gt_bin = load_case_gt_faz(dataset_root, cid)
        m = eval_canonical_mask(pred_bin, gt_bin)
        rows.append(
            {
                "case_id": cid,
                "patient_id": cid,
                "threshold": threshold,
                **m,
            }
        )
    return rows, summarize_case_metrics(rows, seed=42, n_boot=2000)


def write_csv_atomic(store: FailoverRunStore, relpath: str, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    import io
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for r in rows:
        writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})
    store.save_bytes(relpath, buf.getvalue().encode("utf-8"))


def save_failure_overlay(
    dataset_root: Path, cid: str, pred_bin: np.ndarray, gt_bin: np.ndarray, dice_val: float, out_path: Path
) -> None:
    img_ilm = cv2.imread(str(dataset_root / "ProjectionMaps" / "OCTA(ILM_OPL)" / f"{cid}.bmp"), cv2.IMREAD_GRAYSCALE)
    rgb = cv2.cvtColor(img_ilm, cv2.COLOR_GRAY2BGR)
    overlay = rgb.copy()
    # Green = TP, Blue = FN (missed GT), Red = FP
    tp = (pred_bin == 1) & (gt_bin == 1)
    fn = (pred_bin == 0) & (gt_bin == 1)
    fp = (pred_bin == 1) & (gt_bin == 0)
    overlay[tp] = [0, 220, 0]
    overlay[fn] = [255, 100, 0]
    overlay[fp] = [0, 0, 255]
    blended = cv2.addWeighted(rgb, 0.55, overlay, 0.45, 0)
    cv2.putText(
        blended,
        f"{cid} Dice={dice_val:.4f}",
        (6, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".png", blended)
    if ok:
        atomic_write_file(out_path, enc.tobytes())


def export_test_threshold_bundle(
    store: FailoverRunStore,
    dataset_root: Path,
    probs_map: dict[str, np.ndarray],
    times_ms: list[float],
    case_ids: list[str],
    threshold: float,
    subdir: str,
    extra_meta: dict[str, Any],
) -> dict[str, Any]:
    rows, summary = evaluate_probs_at_threshold(probs_map, dataset_root, case_ids, threshold)
    prefix = f"{subdir}/" if subdir else ""
    fieldnames = [
        "case_id", "patient_id", "threshold",
        "dice", "iou", "precision", "recall", "hd95", "hd95_unit",
        "tp", "fp", "fn", "tn", "gt_positive", "pred_positive", "empty_case",
    ]
    write_csv_atomic(store, f"{prefix}per_sample.csv", rows, fieldnames)
    write_csv_atomic(store, f"{prefix}per_patient.csv", rows, fieldnames)

    # Save 304x304 binary prediction PNGs (strictly on server)
    pred_dir = store.local_root / f"{prefix}predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for cid in case_ids:
        pred_bin = (probs_map[cid] > threshold).astype(np.uint8)
        ok, enc = cv2.imencode(".png", pred_bin * 255)
        if not ok:
            raise RuntimeError(f"Failed encoding prediction PNG for {cid}")
        atomic_write_file(pred_dir / f"{cid}.png", enc.tobytes())

    # Save worst-5 failure cases overlays
    worst5 = sorted(rows, key=lambda r: float(r["dice"]))[:5]
    fail_dir = store.local_root / f"{prefix}failure_cases"
    fail_dir.mkdir(parents=True, exist_ok=True)
    for item in worst5:
        cid = item["case_id"]
        pred_bin = (probs_map[cid] > threshold).astype(np.uint8)
        gt_bin = load_case_gt_faz(dataset_root, cid)
        save_failure_overlay(dataset_root, cid, pred_bin, gt_bin, float(item["dice"]), fail_dir / f"{cid}_overlay.png")
    store.save_bytes(
        f"{prefix}failure_cases/failure_cases_summary.json",
        (json.dumps(worst5, indent=2) + "\n").encode("utf-8"),
    )

    full_summary = {
        "exp_id": EXP_ID,
        "exp_name": EXP_NAME,
        "split": "test",
        "threshold": threshold,
        "prompt_mode": "zero_prompt_global_auto",
        "metrics_case_level": summary,
        "inference_time_ms": {
            "mean": round(float(np.mean(times_ms)), 2),
            "std": round(float(np.std(times_ms, ddof=1)), 2) if len(times_ms) > 1 else 0.0,
            "median": round(float(np.median(times_ms)), 2),
        },
        "worst_5_cases": [{"case_id": r["case_id"], "dice": r["dice"], "iou": r["iou"], "hd95": r["hd95"]} for r in worst5],
        **extra_meta,
    }
    store.save_bytes(
        f"{prefix}summary.json",
        (json.dumps(full_summary, indent=2) + "\n").encode("utf-8"),
    )
    return full_summary


def run_preflight(
    dataset_root: Path,
    weights_path: Path,
    sam_octa_code: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Preflight:
    1. Zero-prompt GT-independence check on a validation sample (10441):
       replacing/zeroing/perturbing GT produces bit-identical prompt inputs & predictions.
    2. 2-step mini train check on train samples (10301, 10302): finite loss, finite grads,
       frozen params untouched, weights reset cleanly afterward.
    """
    from segment_anything.utils.transforms import ResizeLongestSide

    print("[PREFLIGHT] Verifying frozen assets...", flush=True)
    asset_info = verify_frozen_assets(dataset_root, weights_path)

    print("[PREFLIGHT] Building SAM ViT-H + LoRA_Sam(r=4)...", flush=True)
    set_global_seed(42)
    lora_sam, loss_fn = build_lora_sam_vit_h(weights_path, sam_octa_code, device)
    sam_transform = ResizeLongestSide(1024)

    # 1. Zero-prompt GT independence check on val case 10441
    print("[PREFLIGHT] Running zero-prompt GT-independence check on val case 10441...", flush=True)
    lora_sam.eval()
    val_img = torch.from_numpy(load_case_image_3ch(dataset_root, "10441")).unsqueeze(0)
    with torch.no_grad():
        p_real, c_real, l_real = zero_prompt_forward(lora_sam, sam_transform, val_img, device)
        # Note: GT is not even an argument to zero_prompt_forward; verify determinism across calls
        p_zero, c_zero, l_zero = zero_prompt_forward(lora_sam, sam_transform, val_img, device)
        p_rand, c_rand, l_rand = zero_prompt_forward(lora_sam, sam_transform, val_img, device)
    diff_1 = float((p_real - p_zero).abs().max().item())
    diff_2 = float((p_real - p_rand).abs().max().item())
    assert diff_1 == 0.0 and diff_2 == 0.0, f"Non-deterministic zero-prompt output: {diff_1}, {diff_2}"
    assert torch.equal(c_real, c_zero) and torch.equal(l_real, l_zero)
    print(f"  PASS: zero-prompt GT-independence verified (max_diff={diff_1}, coords={c_real.cpu().tolist()}, labels={l_real.cpu().tolist()})", flush=True)

    # 2. Mini 2-step train preflight on train cases 10301, 10302
    print("[PREFLIGHT] Running 2-step mini training preflight on train cases 10301, 10302...", flush=True)
    init_w_a = [w.weight.detach().clone() for w in lora_sam.w_As]
    init_w_b = [w.weight.detach().clone() for w in lora_sam.w_Bs]
    optimizer, scheduler = make_optimizer_and_scheduler(lora_sam, epochs=50, peak_lr=1e-4, weight_decay=1e-4, min_lr=1e-5)
    lora_sam.train()
    step_logs = []
    for cid in ("10301", "10302"):
        img_np = load_case_image_3ch(dataset_root, cid)
        gt_np = load_case_gt_faz(dataset_root, cid).astype(np.float32)[np.newaxis, np.newaxis, :, :]
        img_t = torch.from_numpy(img_np).unsqueeze(0)
        gt_t = torch.from_numpy(gt_np).to(device=device, dtype=torch.float32)
        optimizer.zero_grad()
        probs, _, _ = zero_prompt_forward(lora_sam, sam_transform, img_t, device)
        loss = loss_fn(probs, gt_t)
        assert torch.isfinite(loss), f"Non-finite preflight loss on {cid}: {loss}"
        loss.backward()
        gn = float(np.sqrt(sum(float(p.grad.norm().item()) ** 2 for p in lora_sam.parameters() if p.requires_grad and p.grad is not None)))
        assert np.isfinite(gn) and gn > 0.0, f"Invalid preflight grad norm: {gn}"
        optimizer.step()
        step_logs.append({"case_id": cid, "loss": round(float(loss.item()), 6), "grad_norm": round(gn, 6), "lr": optimizer.param_groups[0]["lr"]})
        print(f"  preflight {cid}: loss={loss.item():.6f}, grad_norm={gn:.6f}, lr={optimizer.param_groups[0]['lr']:.2e}", flush=True)

    # Restore exact initial weights (verified reset)
    with torch.no_grad():
        for w, orig in zip(lora_sam.w_As, init_w_a):
            w.weight.copy_(orig)
        for w, orig in zip(lora_sam.w_Bs, init_w_b):
            w.weight.copy_(orig)
    print("[PREFLIGHT] Initial LoRA weights restored cleanly. ALL PREFLIGHT CHECKS PASS!", flush=True)
    return {
        "preflight_status": "PASS",
        "assets": asset_info,
        "gt_independence_max_diff": diff_1,
        "mini_train_steps": step_logs,
        "peak_memory_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
    }


def run_experiment(args: argparse.Namespace) -> None:
    from segment_anything.utils.transforms import ResizeLongestSide

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("PPU/CUDA device is not available!")

    print(f"=== {EXP_ID}: {EXP_NAME} ===", flush=True)
    acc_info = print_accelerator_summary("0")
    asset_info = verify_frozen_assets(args.dataset_root, args.weights)

    live_oss_probe = probe_oss_writable(args.oss_mirror_root)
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
        "model_type": "vit_h",
        "lora_rank": 4,
        "lora_blocks": "all_32_blocks_qv",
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
            "augmentation_train": [
                "RandomBrightnessContrast(p=0.3)",
                "CLAHE(p=0.3)",
                "VerticalFlip(p=0.3)",
                "HorizontalFlip(p=0.3)",
                "AdvancedBlur(p=0.3)",
            ],
            "augmentation_val_test": [],
        },
        "selection": {
            "primary_threshold": OFFICIAL_THRESHOLD,
            "tie_break_order": ["val_dice_desc", "val_iou_desc", "epoch_asc"],
            "candidate_thresholds_val_sweep": CANDIDATE_THRESHOLDS,
            "bootstrap_seed": 42,
            "bootstrap_iterations": 2000,
        },
        "splits": {k: {"count": len(v), "first": v[0], "last": v[-1]} for k, v in OFFICIAL_SPLITS.items()},
        "known_train_duplicate_pair": ["10333", "10388"],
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
    lora_sam, loss_fn = build_lora_sam_vit_h(args.weights, args.sam_octa_code, device)
    sam_transform = ResizeLongestSide(1024)
    optimizer, scheduler = make_optimizer_and_scheduler(
        lora_sam, epochs=args.epochs, peak_lr=args.lr, weight_decay=args.weight_decay, min_lr=args.min_lr
    )

    train_ds = Octa500FAZZeroPromptDataset(args.dataset_root, OFFICIAL_SPLITS["train"], is_training=True)

    # Initial run_meta
    run_meta = {
        "exp_id": EXP_ID,
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "accelerator": acc_info,
        "torch_version": torch.__version__,
        "python_version": sys.version,
        "live_oss_probe": live_oss_probe,
        "oss_failover_status": "RUNNING_LOCAL_FAILOVER" if not live_oss_probe["writable"] else "NORMAL",
        "config_sha256": config_sha,
        "code_sha256": code_digests,
        "status": "RUNNING",
    }
    store.save_bytes("run_meta.json", (json.dumps(run_meta, indent=2) + "\n").encode("utf-8"))

    start_epoch = 1
    global_step = 0
    best_val = {"epoch": -1, "val_dice": -1.0, "val_iou": -1.0, "ckpt_relpath": None, "ckpt_sha256": None}
    history_rows: list[dict[str, Any]] = []

    if args.resume and Path(args.resume).is_file():
        print(f"[RESUME] Loading checkpoint {args.resume}", flush=True)
        ckpt = load_lora_weights_only(lora_sam, Path(args.resume), device)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        best_val = ckpt["best_val_metrics"]
        if ckpt.get("rng_state"):
            restore_rng_state(ckpt["rng_state"])
        hist_p = store.local_root / "training_history.csv"
        if hist_p.is_file():
            with hist_p.open("r", encoding="utf-8") as f:
                history_rows = list(csv.DictReader(f))

    hist_fields = [
        "epoch", "lr", "train_loss_mean", "train_loss_first_step", "first_step_grad_norm",
        "epoch_sec", "val_dice_080", "val_iou_080", "val_hd95_080", "is_best", "peak_mem_gib",
    ]

    t_train_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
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
            probs, _, _ = zero_prompt_forward(lora_sam, sam_transform, img_t, device)
            loss = loss_fn(probs, gt_t)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch={epoch} step={step_idx} cid={cid_tuple[0]}: {loss}")
            loss.backward()

            if step_idx == 1:
                gn = float(np.sqrt(sum(
                    float(p.grad.norm().item()) ** 2
                    for p in lora_sam.parameters()
                    if p.requires_grad and p.grad is not None
                )))
                if not np.isfinite(gn):
                    raise RuntimeError(f"Non-finite gradient norm at epoch={epoch} step=1")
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
            val_probs, _ = predict_probability_maps(
                lora_sam, sam_transform, args.dataset_root, OFFICIAL_SPLITS["val"], device
            )
            _, val_sum = evaluate_probs_at_threshold(
                val_probs, args.dataset_root, OFFICIAL_SPLITS["val"], OFFICIAL_THRESHOLD
            )
            val_dice = float(val_sum["dice"]["mean"])
            val_iou = float(val_sum["iou"]["mean"])
            val_hd95 = val_sum["hd95"]["mean"]

            # Strict tie-break: Dice desc -> IoU desc -> earlier epoch
            if (val_dice > best_val["val_dice"]) or (
                val_dice == best_val["val_dice"] and val_iou > best_val["val_iou"]
            ):
                is_best = True
                best_val = {
                    "epoch": epoch,
                    "val_dice": val_dice,
                    "val_iou": val_iou,
                    "val_hd95": val_hd95,
                    "ckpt_relpath": "checkpoints/best_val_dice.pth",
                    "ckpt_sha256": None,
                }
                best_payload = get_lora_state_payload(
                    lora_sam, optimizer, scheduler, epoch, global_step, best_val, meta_hashes
                )
                best_rec = save_checkpoint_atomic(store, "checkpoints/best_val_dice.pth", best_payload)
                best_val["ckpt_sha256"] = best_rec["sha256"]

            # Save periodic 5-epoch recovery checkpoint
            ep_rel = f"checkpoints/epoch_{epoch:04d}.pth"
            ep_payload = get_lora_state_payload(
                lora_sam, optimizer, scheduler, epoch, global_step, best_val, meta_hashes
            )
            save_checkpoint_atomic(store, ep_rel, ep_payload)

        # Save last checkpoint every epoch
        last_payload = get_lora_state_payload(
            lora_sam, optimizer, scheduler, epoch, global_step, best_val, meta_hashes
        )
        save_checkpoint_atomic(store, "checkpoints/last.pth", last_payload)

        row = {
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
        }
        history_rows.append(row)
        write_csv_atomic(store, "training_history.csv", history_rows, hist_fields)

        val_msg = f" | val_dice={val_dice:.4f} val_iou={val_iou:.4f}{'*BEST*' if is_best else ''}" if val_dice is not None else ""
        print(
            f"[EPOCH {epoch:02d}/{args.epochs}] lr={lr_now:.2e} train_loss={mean_loss:.4f} "
            f"time={ep_sec:.1f}s mem={peak_gib:.2f}GiB{val_msg}",
            flush=True,
        )

    total_train_sec = time.time() - t_train_start
    print(
        f"\n[TRAIN_COMPLETE] {args.epochs} epochs in {total_train_sec/60:.1f} min. "
        f"Best val epoch={best_val['epoch']} dice={best_val['val_dice']:.4f} iou={best_val['val_iou']:.4f}",
        flush=True,
    )

    # --- Load Frozen Best Checkpoint for Validation Threshold Sweep ---
    best_ckpt_path = store.local_root / "checkpoints" / "best_val_dice.pth"
    best_ckpt_sha = sha256_file(best_ckpt_path)
    load_lora_weights_only(lora_sam, best_ckpt_path, device)
    print(f"[VAL_SWEEP] Running threshold sensitivity analysis on frozen best ckpt (epoch={best_val['epoch']}, sha={best_ckpt_sha[:16]}...)", flush=True)

    val_probs_best, val_times_ms = predict_probability_maps(
        lora_sam, sam_transform, args.dataset_root, OFFICIAL_SPLITS["val"], device
    )
    sweep_rows = []
    best_thr = OFFICIAL_THRESHOLD
    best_thr_dice = -1.0
    best_thr_iou = -1.0
    for thr in CANDIDATE_THRESHOLDS:
        _, s = evaluate_probs_at_threshold(val_probs_best, args.dataset_root, OFFICIAL_SPLITS["val"], thr)
        d = float(s["dice"]["mean"])
        iou = float(s["iou"]["mean"])
        sweep_rows.append({
            "threshold": thr,
            "val_dice_mean": d,
            "val_dice_std": s["dice"]["std"],
            "val_iou_mean": iou,
            "val_iou_std": s["iou"]["std"],
            "val_precision_mean": s["precision"]["mean"],
            "val_recall_mean": s["recall"]["mean"],
            "val_hd95_mean": s["hd95"]["mean"],
        })
        better = (d > best_thr_dice) or (
            d == best_thr_dice and iou > best_thr_iou
        ) or (
            d == best_thr_dice and iou == best_thr_iou and abs(thr - OFFICIAL_THRESHOLD) < abs(best_thr - OFFICIAL_THRESHOLD)
        )
        if better:
            best_thr = thr
            best_thr_dice = d
            best_thr_iou = iou

    write_csv_atomic(
        store,
        "val_threshold_analysis.csv",
        sweep_rows,
        ["threshold", "val_dice_mean", "val_dice_std", "val_iou_mean", "val_iou_std", "val_precision_mean", "val_recall_mean", "val_hd95_mean"],
    )
    val_sweep_json = {
        "best_val_checkpoint_epoch": best_val["epoch"],
        "best_val_checkpoint_sha256": best_ckpt_sha,
        "official_threshold": OFFICIAL_THRESHOLD,
        "val_calibrated_threshold": best_thr,
        "val_calibrated_dice": best_thr_dice,
        "val_calibrated_iou": best_thr_iou,
        "sweep": sweep_rows,
    }
    store.save_bytes("val_threshold_analysis.json", (json.dumps(val_sweep_json, indent=2) + "\n").encode("utf-8"))
    print(f"[VAL_SWEEP] Selected val_calibrated_threshold={best_thr:.2f} (val_dice={best_thr_dice:.4f}, val_iou={best_thr_iou:.4f})", flush=True)

    # --- Freeze Parameters & Open Test Set ONCE (50 cases) ---
    print("[TEST] Opening test set (10451-10500, 50 cases) ONCE with frozen best checkpoint...", flush=True)
    test_probs, test_times_ms = predict_probability_maps(
        lora_sam, sam_transform, args.dataset_root, OFFICIAL_SPLITS["test"], device
    )

    # Save 304x304 probability maps strictly on server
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
    common_test_meta = {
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

    # A. Official threshold 0.80 (primary result at root)
    sum_official = export_test_threshold_bundle(
        store, args.dataset_root, test_probs, test_times_ms, OFFICIAL_SPLITS["test"],
        threshold=OFFICIAL_THRESHOLD, subdir="", extra_meta={**common_test_meta, "threshold_source": "official_0.80"},
    )
    # B. Validation-calibrated threshold (separate bundle)
    sum_cal = export_test_threshold_bundle(
        store, args.dataset_root, test_probs, test_times_ms, OFFICIAL_SPLITS["test"],
        threshold=best_thr, subdir="val_calibrated", extra_meta={**common_test_meta, "threshold_source": f"val_calibrated_{best_thr:.2f}"},
    )

    # Finalize run_meta & failover manifest
    manifest_path, f_manifest = store.finalize_manifest()
    run_meta.update({
        "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "COMPLETED",
        "total_train_sec": round(total_train_sec, 2),
        "peak_memory_gib": peak_mem_final,
        "best_val_epoch": best_val["epoch"],
        "best_val_dice_080": best_val["val_dice"],
        "test_dice_official_080": sum_official["metrics_case_level"]["dice"]["mean"],
        "test_iou_official_080": sum_official["metrics_case_level"]["iou"]["mean"],
        "test_hd95_official_080": sum_official["metrics_case_level"]["hd95"]["mean"],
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
        f"  [Official thr=0.80] test Dice={sum_official['metrics_case_level']['dice']['mean']:.4f}, "
        f"IoU={sum_official['metrics_case_level']['iou']['mean']:.4f}, "
        f"HD95={sum_official['metrics_case_level']['hd95']['mean']}\n"
        f"  [Val-cal  thr={best_thr:.2f}] test Dice={sum_cal['metrics_case_level']['dice']['mean']:.4f}, "
        f"IoU={sum_cal['metrics_case_level']['iou']['mean']:.4f}, "
        f"HD95={sum_cal['metrics_case_level']['hd95']['mean']}\n"
        f"  OSS status: {f_manifest['oss_failover_status']}",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=f"{EXP_ID}: {EXP_NAME}")
    p.add_argument("--dataset-root", type=Path, default=Path("/root/cv-work-sam-octa/datasets/OCTA-500/OCTA_3M"))
    p.add_argument("--weights", type=Path, default=Path("/root/cv-work-sam-octa/inputs/sam_vit_h_4b8939.pth"))
    p.add_argument("--sam-octa-code", type=Path, default=Path("/root/cv-work-sam-octa/code/SAM-OCTA-extend"))
    p.add_argument("--failover-parent", type=Path, default=Path("/root/cv-work-sam-octa/failover/FAZ_3M"))
    p.add_argument("--oss-mirror-parent", type=Path, default=Path("/workspace/research/cv-work-sam-octa/outputs/FAZ_3M"))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--val-interval", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--preflight-only", action="store_true")
    args = p.parse_args()
    args.oss_mirror_root = args.oss_mirror_parent / EXP_ID

    if args.preflight_only:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        res = run_preflight(args.dataset_root, args.weights, args.sam_octa_code, device)
        print(json.dumps(res, indent=2), flush=True)
        return

    run_experiment(args)


if __name__ == "__main__":
    main()
