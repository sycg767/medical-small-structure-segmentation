"""Unified 4-modality training & evaluation for MedSAM-SegMoTE (CVPR 2026 Oral).

Trains a single prompt-free MedSAM-SegMoTE model across:
  - CHASE_DB1 (Fundus vessels)
  - Duke DME (OCT fluid)
  - OCTA-500 3M FAZ (OCTA foveal avascular zone)
  - Ultrasound Nerve (B-Mode ultrasound brachial plexus, with empty slices)

Each training step constructs a 4-modality balanced batch (1 sample per modality,
B=4) so MoTE's CV^2 load-balancing loss encourages modality-expert specialization.
Evaluates on all 4 frozen test splits + optional zero-shot external DRIVE test set.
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

TASKS = ("chase_db1", "duke_dme", "octa500_faz", "ultrasound")
OCTA_SPLITS = {
    "train": [str(i) for i in range(10301, 10441)],
    "val": [str(i) for i in range(10441, 10451)],
    "test": [str(i) for i in range(10451, 10501)],
}
OCTA_CHANNELS = ("OCTA(OPL_BM)", "OCTA(ILM_OPL)", "OCTA(FULL)")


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
    # Random horizontal flip
    if random.random() < 0.5:
        image = np.ascontiguousarray(image[:, ::-1, :])
        mask = np.ascontiguousarray(mask[:, ::-1])
    # Random vertical flip for symmetric retinal/OCTA modalities
    if task_id in ("chase_db1", "octa500_faz") and random.random() < 0.5:
        image = np.ascontiguousarray(image[::-1, :, :])
        mask = np.ascontiguousarray(mask[::-1, :])
    # Mild brightness/contrast jitter
    if random.random() < 0.5:
        alpha = random.uniform(0.9, 1.1)
        beta = random.uniform(-8.0, 8.0)
        image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return image, mask


def resize_for_batch(image: np.ndarray, mask: np.ndarray, train_size: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    img_t = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).unsqueeze(0).float()
    msk_t = torch.from_numpy(np.array(mask, copy=True)).unsqueeze(0).unsqueeze(0).float()
    img_r = F.interpolate(img_t, size=(train_size, train_size), mode="bilinear", align_corners=False)
    msk_r = F.interpolate(msk_t, size=(train_size, train_size), mode="nearest")
    return img_r[0], msk_r[0]


def sample_task_item(items: list[dict[str, Any]], pos_items: list[dict[str, Any]], neg_items: list[dict[str, Any]]) -> dict[str, Any]:
    if pos_items and neg_items:
        # 65% positive / 35% negative stratified sampling for datasets with empty frames
        return random.choice(pos_items) if random.random() < 0.65 else random.choice(neg_items)
    return random.choice(items)


def segmote_loss(logits: torch.Tensor, targets: torch.Tensor, has_fg: list[bool]) -> torch.Tensor:
    """Per-sample BCE + SoftDice on positive samples, pure BCE on negative empty slices."""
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
            losses.append(0.5 * bce)
    return torch.stack(losses).mean()


@torch.no_grad()
def evaluate_split(
    model: MedSAMSegMoTE,
    items: list[dict[str, Any]],
    device: torch.device,
    *,
    threshold: float = 0.5,
    use_bf16: bool = True,
    max_items: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    model.eval()
    subset = items[:max_items] if max_items is not None else items
    records = []
    router_probs_all = []
    moe_counts = [0] * model.num_experts
    times_ms = []

    for item in subset:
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

        prob = torch.sigmoid(out["logits"][0, 0].float())
        pred = (prob > threshold).cpu().numpy().astype(np.uint8)
        m = evaluate(pred, gt)
        records.append({
            "status": "ok",
            "sample_id": item["sample_id"],
            "patient_id": item["patient_id"],
            **m,
        })
        rp = out["router_probs"][0].float().cpu().numpy().tolist()
        router_probs_all.append(rp)
        moe_counts[int(out["moe_idx"][0].item())] += 1

    agg = summarize(records)
    routing_info = {
        "mean_router_probs": np.mean(router_probs_all, axis=0).tolist() if router_probs_all else [],
        "expert_top1_counts": moe_counts,
        "mean_infer_ms": round(float(np.mean(times_ms)), 2) if times_ms else 0.0,
    }
    return agg, routing_info


@torch.no_grad()
def evaluate_drive_zero_shot(
    model: MedSAMSegMoTE,
    drive_test_dir: Path,
    device: torch.device,
    *,
    threshold: float = 0.5,
    use_bf16: bool = True,
) -> dict[str, Any] | None:
    if not (drive_test_dir / "images").is_dir():
        return None
    model.eval()
    per_case = []
    router_probs_all = []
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
        router_probs_all.append(out["router_probs"][0].float().cpu().numpy().tolist())

    summary = {"n_cases": len(per_case)}
    for k in ("dice", "iou", "precision", "recall", "hd95"):
        vals = [float(c[k]) for c in per_case if c.get(k) is not None]
        summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0))} if vals else None
    summary["mean_router_probs"] = np.mean(router_probs_all, axis=0).tolist()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--base-checkpoint", type=Path, default=ROOT / "checkpoints/medsam/shared/medsam_vit_b.pth")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/medsam_segmote_v1")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--steps-per-epoch", type=int, default=80, help="4-modality batches per epoch")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-lr", type=float, default=1e-4)
    parser.add_argument("--balance-coef", type=float, default=0.05)
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--ppt-tokens", type=int, default=4)
    parser.add_argument("--encoder-lora-depth", type=int, default=4)
    parser.add_argument("--val-every", type=int, default=3)
    parser.add_argument("--ultrasound-val-cap", type=int, default=120, help="Stratified val cap for fast intermediate val")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="Run 1-epoch 2-step smoke test")
    args = parser.parse_args()

    if args.smoke:
        args.epochs = 1
        args.steps_per_epoch = 2
        args.val_every = 1
        args.ultrasound_val_cap = 8

    set_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    print(f"[SegMoTE] Device={device}, bf16={use_bf16}, epochs={args.epochs}, steps/ep={args.steps_per_epoch}", flush=True)

    # Load all 4 datasets
    train_data: dict[str, dict[str, list[dict[str, Any]]]] = {}
    val_data: dict[str, list[dict[str, Any]]] = {}
    test_data: dict[str, list[dict[str, Any]]] = {}
    for tid in TASKS:
        tr = load_task_index(args.data_root, tid, "train")
        va = load_task_index(args.data_root, tid, "val")
        te = load_task_index(args.data_root, tid, "test")
        train_data[tid] = {
            "all": tr,
            "pos": [x for x in tr if x["has_foreground"]],
            "neg": [x for x in tr if not x["has_foreground"]],
        }
        val_data[tid] = va
        test_data[tid] = te
        print(f"  Dataset {tid:12s}: train={len(tr):4d} (pos={len(train_data[tid]['pos'])}), val={len(va):3d}, test={len(te):3d}", flush=True)

    # Stratified ultrasound val cap for fast epoch validation (full test is always evaluated on 100%)
    us_val = val_data["ultrasound"]
    us_pos = [x for x in us_val if x["has_foreground"]]
    us_neg = [x for x in us_val if not x["has_foreground"]]
    rng = random.Random(args.seed)
    rng.shuffle(us_pos)
    rng.shuffle(us_neg)
    half = args.ultrasound_val_cap // 2
    us_val_fast = us_pos[:half] + us_neg[: args.ultrasound_val_cap - half]

    # Build MedSAM-SegMoTE
    from segment_anything import sam_model_registry

    sam = sam_model_registry["vit_b"]()
    sam.load_state_dict(torch.load(args.base_checkpoint, map_location="cpu", weights_only=True), strict=True)
    model = MedSAMSegMoTE(
        sam,
        num_experts=args.num_experts,
        ppt_tokens=args.ppt_tokens,
        expert_rank=64,
        top_k=2,
        encoder_lora_depth=args.encoder_lora_depth,
        encoder_lora_rank=8,
        encoder_lora_alpha=16,
    ).to(device)
    counts = model.parameter_counts()
    print(f"[SegMoTE] Params: {counts}", flush=True)

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "image_encoder" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "image_encoder" not in n]
    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": args.lr},
            {"params": lora_params, "lr": args.lora_lr},
        ],
        weight_decay=1e-2,
    )
    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = max(1, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"
    best_macro_dice = -1.0
    best_epoch = 0
    best_ckpt_sha = ""
    history = []

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        ep_seg_losses = []
        ep_bal_losses = []

        for _ in range(args.steps_per_epoch):
            imgs_b = []
            msks_b = []
            fg_b = []
            for tid in TASKS:
                item = sample_task_item(train_data[tid]["all"], train_data[tid]["pos"], train_data[tid]["neg"])
                img, msk = read_item_arrays(item)
                img, msk = augment_pair(img, msk, tid)
                ir, mr = resize_for_batch(img, msk, train_size=512)
                imgs_b.append(ir)
                msks_b.append(mr)
                fg_b.append(bool(mr.sum() > 0))

            batch_x = torch.stack(imgs_b, dim=0).to(device)
            batch_y = torch.stack(msks_b, dim=0).to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(batch_x, out_size=(512, 512))
                seg_l = segmote_loss(out["logits"], batch_y, fg_b)
                bal_l = out["balance_loss"]
                loss = seg_l + args.balance_coef * bal_l

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1

            ep_seg_losses.append(float(seg_l.item()))
            ep_bal_losses.append(float(bal_l.item()))

        ep_sec = time.perf_counter() - ep_t0
        msg = (
            f"Epoch {epoch:02d}/{args.epochs:02d} ({ep_sec:.1f}s) | "
            f"seg_loss={np.mean(ep_seg_losses):.4f} | bal_loss={np.mean(ep_bal_losses):.4f} | "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )

        if epoch % args.val_every == 0 or epoch == args.epochs:
            val_metrics = {}
            val_dices = []
            for tid in TASKS:
                v_items = us_val_fast if tid == "ultrasound" else val_data[tid]
                if args.smoke:
                    v_items = v_items[:2]
                agg, rinfo = evaluate_split(model, v_items, device, threshold=0.5, use_bf16=use_bf16)
                d_val = float(agg["all"]["metrics"]["dice"]["patient_macro"])
                val_dices.append(d_val)
                val_metrics[tid] = {"all_dice": round(d_val, 4), "routing": rinfo["expert_top1_counts"]}
            macro_val = float(np.mean(val_dices))
            msg += f" | val_macro_dice={macro_val:.4f} " + " ".join(f"{t[:4]}={val_metrics[t]['all_dice']:.4f}" for t in TASKS)
            history.append({"epoch": epoch, "macro_val_dice": macro_val, "tasks": val_metrics})
            if macro_val > best_macro_dice:
                best_macro_dice = macro_val
                best_epoch = epoch
                best_ckpt_sha = atomic_torch_save(
                    {
                        "epoch": epoch,
                        "best_macro_val_dice": macro_val,
                        "trainable_state_dict": model.trainable_state_dict(),
                        "config": vars(args) | {"data_root": str(args.data_root), "base_checkpoint": str(args.base_checkpoint), "out_dir": str(args.out_dir)},
                        "parameter_counts": counts,
                    },
                    ckpt_dir / "best_val.pth",
                )
                msg += " [NEW BEST]"
        print(msg, flush=True)

    # Load best checkpoint and run full frozen test evaluation on all 4 tasks + DRIVE
    best_payload = torch.load(ckpt_dir / "best_val.pth", map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(best_payload["trainable_state_dict"])

    test_results: dict[str, Any] = {}
    print("\n=== Final Frozen Test Evaluation (Best Epoch", best_epoch, ") ===", flush=True)
    for tid in TASKS:
        t_items = test_data[tid][:2] if args.smoke else test_data[tid]
        agg, rinfo = evaluate_split(model, t_items, device, threshold=0.5, use_bf16=use_bf16)
        test_results[tid] = {"metrics": agg, "routing": rinfo}
        ad = agg["all"]["metrics"]["dice"]["patient_macro"]
        pd = agg["gt_positive"]["metrics"]["dice"]["patient_macro"]
        hd = agg["all"]["metrics"]["hd95"]["patient_macro"]
        ad_s = f"{ad:.4f}" if ad is not None else "None"
        pd_s = f"{pd:.4f}" if pd is not None else "None"
        hd_s = f"{hd:.2f}" if hd is not None else "None"
        print(
            f"  [{tid:12s}] All Dice={ad_s} | GT+ Dice={pd_s} | HD95={hd_s} | "
            f"Routing={rinfo['expert_top1_counts']} | {rinfo['mean_infer_ms']} ms/img",
            flush=True,
        )

    drive_dir = args.data_root / "DRIVE_external" / "test"
    drive_res = None if args.smoke else evaluate_drive_zero_shot(model, drive_dir, device, threshold=0.5, use_bf16=use_bf16)
    if drive_res is not None:
        print(
            f"  [DRIVE_zero_shot] Dice={drive_res['dice']['mean']:.4f} ± {drive_res['dice']['std']:.4f} | "
            f"IoU={drive_res['iou']['mean']:.4f} | HD95={drive_res['hd95']['mean']:.2f} px",
            flush=True,
        )

    summary = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "MedSAM-SegMoTE (MoTE + PPT + Early ViT Fusion + Last-4 LoRA)",
        "best_epoch": best_epoch,
        "best_macro_val_dice": best_macro_dice,
        "best_ckpt_sha256": best_ckpt_sha,
        "parameter_counts": counts,
        "test_results": test_results,
        "drive_zero_shot": drive_res,
        "history": history,
    }
    atomic_write_json(summary, args.out_dir / "test_summary.json")
    print(f"Saved summary to {args.out_dir / 'test_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
