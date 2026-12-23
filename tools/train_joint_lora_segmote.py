"""Per-task training & validation-calibrated evaluation for MedSAM + Joint-LoRA (12 blocks) + SegMoTE.

Combines:
  - 12-block Joint Q/V LoRA (r=8, alpha=16) on MedSAM ViT-B image encoder
  - SegMoTE (CVPR 2026 Oral): PPT (AttnPoolTokens) + MoTE (4-expert token routing + CV^2 balance)
    + Early ViT Block-2 high-resolution feature fusion
  - Validation-calibrated threshold & empty-frame gating (for tasks with negative slices)
  - Zero-shot external validation on DRIVE (using the CHASE_DB1 checkpoint)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models.medsam.segmote import MedSAMSegMoTE
from shared.aggregate import summarize
from shared.dataset import load_sample, read_samples
from shared.metrics import evaluate
from shared.paths import ROOT

OCTA_SPLITS = {
    "train": [str(i) for i in range(10301, 10441)],
    "val": [str(i) for i in range(10441, 10451)],
    "test": [str(i) for i in range(10451, 10501)],
}
OCTA_CHANNELS = ("OCTA(OPL_BM)", "OCTA(ILM_OPL)", "OCTA(FULL)")

TASK_SPECS: dict[str, dict[str, Any]] = {
    "chase_db1": {
        "epochs": 45,
        "steps_per_epoch": 16,
        "batch_size": 2,
        "train_size": 768,
        "val_every": 5,
        "lr": 2e-4,
        "lora_lr": 1e-4,
        "has_negatives": False,
        "thresholds": [0.4, 0.5, 0.6],
    },
    "octa500_faz": {
        "epochs": 45,
        "steps_per_epoch": 35,
        "batch_size": 4,
        "train_size": 304,
        "val_every": 5,
        "lr": 2e-4,
        "lora_lr": 1e-4,
        "has_negatives": False,
        "thresholds": [0.5, 0.6, 0.7, 0.8],
    },
    "duke_dme": {
        "epochs": 45,
        "steps_per_epoch": 20,
        "batch_size": 4,
        "train_size": 512,
        "val_every": 5,
        "lr": 2e-4,
        "lora_lr": 1e-4,
        "has_negatives": True,
        "thresholds": [0.4, 0.5, 0.6, 0.7],
    },
    "ultrasound": {
        "epochs": 12,
        "steps_per_epoch": 200,
        "batch_size": 4,
        "train_size": 512,
        "val_every": 3,
        "lr": 2e-4,
        "lora_lr": 1e-4,
        "has_negatives": True,
        "thresholds": [0.5, 0.6, 0.7, 0.8],
    },
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_torch_save(obj: Any, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    data = json.dumps(obj, indent=2, ensure_ascii=False).encode("utf-8")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def task_dir(data_root: Path, task_id: str) -> Path:
    mapping = {
        "chase_db1": ["CHASE_DB1", "chase_db1"],
        "duke_dme": ["Duke_DME", "duke_dme"],
        "octa500_faz": ["OCTA_500_3M", "OCTA-500/OCTA_3M", "octa500_faz"],
        "ultrasound": ["ultrasound", "Ultrasound_Nerve"],
    }
    for rel in mapping[task_id]:
        p = data_root / rel
        if p.is_dir():
            return p
    raise FileNotFoundError(f"Cannot locate dataset directory for {task_id} under {data_root}")


def load_task_index(data_root: Path, task_id: str, split: str) -> list[dict[str, Any]]:
    d = task_dir(data_root, task_id)
    if task_id == "octa500_faz":
        return [{"task_id": task_id, "sample_id": cid, "patient_id": cid, "has_foreground": True, "dir": d} for cid in OCTA_SPLITS[split]]
    rows = read_samples(d, split)
    return [
        {
            "task_id": task_id,
            "sample_id": r["sample_id"],
            "patient_id": r["patient_id"],
            "has_foreground": r["has_foreground"] == "1",
            "row": r,
            "dir": d,
        }
        for r in rows
    ]


def read_item_arrays(item: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if item["task_id"] == "octa500_faz":
        d = item["dir"]
        cid = item["sample_id"]
        chans = []
        for ch in OCTA_CHANNELS:
            with Image.open(d / "ProjectionMaps" / ch / f"{cid}.bmp") as im:
                chans.append(np.asarray(im.convert("L"), dtype=np.uint8))
        image = np.stack(chans, axis=-1)
        with Image.open(d / "GT_FAZ" / f"{cid}.bmp") as im:
            mask = (np.asarray(im.convert("L"), dtype=np.uint8) > 0).astype(np.uint8)
        return image, mask
    return load_sample(item["dir"], item["row"])


def augment_pair(image: np.ndarray, mask: np.ndarray, task_id: str) -> tuple[np.ndarray, np.ndarray]:
    if random.random() < 0.5:
        image = np.ascontiguousarray(image[:, ::-1, :])
        mask = np.ascontiguousarray(mask[:, ::-1])
    if task_id in ("chase_db1", "octa500_faz"):
        if random.random() < 0.5:
            image = np.ascontiguousarray(image[::-1, :, :])
            mask = np.ascontiguousarray(mask[::-1, :])
        k = random.randint(0, 3)
        if k > 0:
            image = np.ascontiguousarray(np.rot90(image, k))
            mask = np.ascontiguousarray(np.rot90(mask, k))
    if random.random() < 0.5:
        alpha = random.uniform(0.88, 1.12)
        beta = random.uniform(-10.0, 10.0)
        image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return image, mask


def resize_for_batch(image: np.ndarray, mask: np.ndarray, train_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    img_t = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).unsqueeze(0).float()
    msk_t = torch.from_numpy(np.array(mask, copy=True)).unsqueeze(0).unsqueeze(0).float()
    if image.shape[0] != train_size or image.shape[1] != train_size:
        img_t = F.interpolate(img_t, size=(train_size, train_size), mode="bilinear", align_corners=False)
        msk_t = F.interpolate(msk_t, size=(train_size, train_size), mode="nearest")
    return img_t[0], msk_t[0]


def seg_loss(logits: torch.Tensor, targets: torch.Tensor, has_fg: list[bool]) -> torch.Tensor:
    losses = []
    for i in range(logits.shape[0]):
        lg = logits[i : i + 1].float()
        tg = targets[i : i + 1].float()
        bce = F.binary_cross_entropy_with_logits(lg, tg)
        if has_fg[i] and tg.sum() > 0:
            prob = torch.sigmoid(lg)
            inter = (prob * tg).sum()
            dice = 1.0 - (2.0 * inter + 1.0) / (prob.sum() + tg.sum() + 1.0)
            losses.append(0.5 * bce + 0.5 * dice)
        else:
            losses.append(0.6 * bce)
    return torch.stack(losses).mean()


@torch.no_grad()
def infer_probs_dataset(
    model: MedSAMSegMoTE,
    items: list[dict[str, Any]],
    device: torch.device,
    use_bf16: bool = True,
) -> tuple[list[dict[str, Any]], float]:
    model.eval()
    outputs = []
    times_ms = []
    for item in items:
        image, gt = read_item_arrays(item)
        h, w = image.shape[:2]
        x = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).unsqueeze(0).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            out = model(x, out_size=(h, w))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        prob = torch.sigmoid(out["logits"][0, 0].float()).cpu().numpy().astype(np.float32)
        outputs.append({
            "sample_id": item["sample_id"],
            "patient_id": item["patient_id"],
            "prob": prob,
            "gt": gt,
            "moe_idx": int(out["moe_idx"][0].item()),
        })
    return outputs, round(float(np.mean(times_ms)), 2) if times_ms else 0.0


def apply_gate_and_eval(
    preds_list: list[dict[str, Any]],
    threshold: float,
    min_area: int = 0,
    min_peak: float = 0.0,
) -> dict[str, Any]:
    records = []
    for rec in preds_list:
        prob = rec["prob"]
        peak = float(prob.max())
        mask = (prob > threshold).astype(np.uint8)
        if peak < min_peak or int(mask.sum()) < min_area:
            mask = np.zeros_like(mask, dtype=np.uint8)
        m = evaluate(mask, rec["gt"])
        records.append({
            "status": "ok",
            "sample_id": rec["sample_id"],
            "patient_id": rec["patient_id"],
            **m,
        })
    return summarize(records)


def calibrate_gate_on_val(
    val_preds: list[dict[str, Any]],
    thresholds: list[float],
    has_negatives: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    best_score = -1.0
    best_gate = {"threshold": thresholds[0], "min_area": 0, "min_peak": 0.0}
    best_agg = None

    if has_negatives:
        area_grid = [0, 80, 200, 400, 800]
        peak_grid = [0.0, 0.65, 0.75, 0.85, 0.92]
    else:
        area_grid = [0]
        peak_grid = [0.0]

    for thr in thresholds:
        for min_area in area_grid:
            for min_peak in peak_grid:
                if min_peak > 0 and min_peak < thr:
                    continue
                agg = apply_gate_and_eval(val_preds, thr, min_area=min_area, min_peak=min_peak)
                all_d = float(agg["all"]["metrics"]["dice"]["patient_macro"] or 0.0)
                pos_d = float(agg["gt_positive"]["metrics"]["dice"]["patient_macro"] or 0.0)
                # Guard against degenerate all-empty solution on negative-heavy datasets
                score = (0.6 * all_d + 0.4 * pos_d) if has_negatives else all_d
                if has_negatives and pos_d < 0.25:
                    score -= 1.0
                if score > best_score:
                    best_score = score
                    best_gate = {"threshold": thr, "min_area": min_area, "min_peak": min_peak}
                    best_agg = agg

    assert best_agg is not None
    return best_gate, best_agg


@torch.no_grad()
def evaluate_drive_zero_shot(
    model: MedSAMSegMoTE,
    drive_test_dir: Path,
    device: torch.device,
    threshold: float,
    use_bf16: bool = True,
) -> dict[str, Any] | None:
    if not (drive_test_dir / "images").is_dir():
        return None
    model.eval()
    per_case = []
    for idx in range(1, 21):
        cid = f"{idx:02d}"
        with Image.open(drive_test_dir / "images" / f"{cid}_test.tif") as im:
            image = np.asarray(im.convert("RGB"), dtype=np.uint8)
        with Image.open(drive_test_dir / "1st_manual" / f"{cid}_manual1.gif") as im:
            gt = (np.asarray(im.convert("L"), dtype=np.uint8) > 127).astype(np.uint8)
        h, w = image.shape[:2]
        x = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            out = model(x, out_size=(h, w))
        pred = (torch.sigmoid(out["logits"][0, 0].float()) > threshold).cpu().numpy().astype(np.uint8)
        per_case.append({"case_id": cid, **evaluate(pred, gt)})

    summary: dict[str, Any] = {"n_cases": len(per_case), "threshold": threshold}
    for k in ("dice", "iou", "precision", "recall", "hd95"):
        vals = [float(c[k]) for c in per_case if c.get(k) is not None]
        summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0))} if vals else None
    return summary


def train_one_task(
    task_id: str,
    data_root: Path,
    base_checkpoint: Path,
    out_dir: Path,
    device: torch.device,
    seed: int = 42,
) -> dict[str, Any]:
    spec = TASK_SPECS[task_id]
    set_seed(seed)
    use_bf16 = device.type == "cuda"

    tr_items = load_task_index(data_root, task_id, "train")
    va_items = load_task_index(data_root, task_id, "val")
    te_items = load_task_index(data_root, task_id, "test")
    tr_pos = [x for x in tr_items if x["has_foreground"]]
    tr_neg = [x for x in tr_items if not x["has_foreground"]]

    print(f"\n================ [{task_id}] Joint-LoRA (12 blocks) + SegMoTE ================", flush=True)
    print(f"  train={len(tr_items)} (pos={len(tr_pos)}, neg={len(tr_neg)}), val={len(va_items)}, test={len(te_items)}", flush=True)

    from segment_anything import sam_model_registry

    sam = sam_model_registry["vit_b"]()
    sam.load_state_dict(torch.load(base_checkpoint, map_location="cpu", weights_only=True), strict=True)
    model = MedSAMSegMoTE(
        sam,
        num_experts=4,
        ppt_tokens=4,
        expert_rank=64,
        top_k=2,
        encoder_lora_depth=12,
        encoder_lora_rank=8,
        encoder_lora_alpha=16,
    ).to(device)
    counts = model.parameter_counts()
    print(f"  Params: {counts}", flush=True)

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "image_encoder" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "image_encoder" not in n]
    optimizer = torch.optim.AdamW(
        [{"params": head_params, "lr": spec["lr"]}, {"params": lora_params, "lr": spec["lora_lr"]}],
        weight_decay=1e-2,
    )
    total_steps = spec["epochs"] * spec["steps_per_epoch"]
    warmup_steps = max(1, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Fast validation subset for ultrasound intermediate checks; full val used for final calibration
    va_fast = va_items
    if task_id == "ultrasound" and len(va_items) > 160:
        rng = random.Random(seed)
        vp = [x for x in va_items if x["has_foreground"]]
        vn = [x for x in va_items if not x["has_foreground"]]
        rng.shuffle(vp)
        rng.shuffle(vn)
        va_fast = vp[:80] + vn[:80]

    task_out = out_dir / task_id
    ckpt_path = task_out / "checkpoints" / "best_val.pth"
    best_score = -1.0
    best_epoch = 0
    best_ckpt_sha = ""
    history = []

    for epoch in range(1, spec["epochs"] + 1):
        model.train()
        t0 = time.perf_counter()
        ep_seg = []
        ep_bal = []

        for _ in range(spec["steps_per_epoch"]):
            imgs_b, msks_b, fg_b = [], [], []
            for _ in range(spec["batch_size"]):
                if tr_pos and tr_neg:
                    item = random.choice(tr_pos) if random.random() < 0.65 else random.choice(tr_neg)
                else:
                    item = random.choice(tr_items)
                img, msk = read_item_arrays(item)
                img, msk = augment_pair(img, msk, task_id)
                ir, mr = resize_for_batch(img, msk, spec["train_size"])
                imgs_b.append(ir)
                msks_b.append(mr)
                fg_b.append(bool(mr.sum() > 0))

            bx = torch.stack(imgs_b, dim=0).to(device)
            by = torch.stack(msks_b, dim=0).to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(bx, out_size=(spec["train_size"], spec["train_size"]))
                sl = seg_loss(out["logits"], by, fg_b)
                bl = out["balance_loss"]
                loss = sl + 0.05 * bl

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_seg.append(float(sl.item()))
            ep_bal.append(float(bl.item()))

        sec = time.perf_counter() - t0
        msg = f"  [{task_id}] Ep {epoch:02d}/{spec['epochs']:02d} ({sec:.1f}s) | seg={np.mean(ep_seg):.4f} bal={np.mean(ep_bal):.4f}"

        if epoch % spec["val_every"] == 0 or epoch == spec["epochs"]:
            v_preds, _ = infer_probs_dataset(model, va_fast, device, use_bf16=use_bf16)
            gate, v_agg = calibrate_gate_on_val(v_preds, spec["thresholds"], spec["has_negatives"])
            all_d = float(v_agg["all"]["metrics"]["dice"]["patient_macro"] or 0.0)
            pos_d = float(v_agg["gt_positive"]["metrics"]["dice"]["patient_macro"] or 0.0)
            score = (0.6 * all_d + 0.4 * pos_d) if spec["has_negatives"] else all_d
            msg += f" | val_all={all_d:.4f} val_pos={pos_d:.4f} gate={gate}"
            history.append({"epoch": epoch, "val_all_dice": all_d, "val_pos_dice": pos_d, "gate": gate})
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_ckpt_sha = atomic_torch_save(
                    {
                        "task_id": task_id,
                        "epoch": epoch,
                        "trainable_state_dict": model.trainable_state_dict(),
                        "gate": gate,
                        "parameter_counts": counts,
                    },
                    ckpt_path,
                )
                msg += " [NEW BEST]"
        print(msg, flush=True)

    # Reload best checkpoint, calibrate final gate on FULL validation split, then evaluate on FULL frozen test split
    best_payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(best_payload["trainable_state_dict"])

    print(f"  [{task_id}] Calibrating final gate on FULL val ({len(va_items)} images)...", flush=True)
    full_val_preds, _ = infer_probs_dataset(model, va_items, device, use_bf16=use_bf16)
    final_gate, final_val_agg = calibrate_gate_on_val(full_val_preds, spec["thresholds"], spec["has_negatives"])

    # Update checkpoint with final full-val calibrated gate
    best_payload["gate"] = final_gate
    best_ckpt_sha = atomic_torch_save(best_payload, ckpt_path)

    print(f"  [{task_id}] Evaluating on FULL frozen test ({len(te_items)} images) with gate={final_gate}...", flush=True)
    test_preds, infer_ms = infer_probs_dataset(model, te_items, device, use_bf16=use_bf16)
    test_agg = apply_gate_and_eval(
        test_preds,
        threshold=final_gate["threshold"],
        min_area=final_gate["min_area"],
        min_peak=final_gate["min_peak"],
    )

    ad = test_agg["all"]["metrics"]["dice"]["patient_macro"]
    pd = test_agg["gt_positive"]["metrics"]["dice"]["patient_macro"]
    hd = test_agg["all"]["metrics"]["hd95"]["patient_macro"]
    print(f"  ==> [{task_id} TEST] All Dice={ad:.4f} | GT+ Dice={pd:.4f} | HD95={hd:.2f} px | {infer_ms} ms/img", flush=True)

    extra: dict[str, Any] = {}
    if task_id == "octa500_faz" and final_gate["threshold"] != 0.8:
        extra["test_at_thr_080"] = apply_gate_and_eval(test_preds, threshold=0.8)
    if task_id == "chase_db1":
        drive_res = evaluate_drive_zero_shot(model, data_root / "DRIVE_external" / "test", device, final_gate["threshold"], use_bf16=use_bf16)
        extra["drive_zero_shot"] = drive_res
        if drive_res is not None:
            print(
                f"  ==> [DRIVE ZERO-SHOT] Dice={drive_res['dice']['mean']:.4f} ± {drive_res['dice']['std']:.4f} | "
                f"IoU={drive_res['iou']['mean']:.4f} | HD95={drive_res['hd95']['mean']:.2f} px",
                flush=True,
            )

    summary = {
        "task_id": task_id,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "MedSAM + Joint-LoRA (12 blocks, r=8) + SegMoTE (PPT + MoTE + Early ViT Fusion)",
        "best_epoch": best_epoch,
        "best_ckpt_sha256": best_ckpt_sha,
        "final_gate": final_gate,
        "mean_infer_ms": infer_ms,
        "parameter_counts": counts,
        "val_summary": final_val_agg,
        "test_summary": test_agg,
        "extra": extra,
        "history": history,
    }
    atomic_write_json(summary, task_out / "summary.json")

    del model, sam, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--base-checkpoint", type=Path, default=ROOT / "checkpoints/medsam/shared/medsam_vit_b.pth")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/EXP-JOINT-SEGMOTE")
    parser.add_argument("--tasks", nargs="+", default=["chase_db1", "octa500_faz", "duke_dme", "ultrasound"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    overall: dict[str, Any] = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "tasks": {}}
    for tid in args.tasks:
        overall["tasks"][tid] = train_one_task(tid, args.data_root, args.base_checkpoint, args.out_dir, device, seed=args.seed)
    overall["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(overall, args.out_dir / "overall_summary.json")
    print("\n=== ALL TASKS COMPLETED ===", flush=True)


if __name__ == "__main__":
    main()
