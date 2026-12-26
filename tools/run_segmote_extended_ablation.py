"""Extended controlled ablations for MedSAM + Joint-LoRA + SegMoTE.

Addresses two top-venue reviewer questions with strictly controlled experiments
on Server 1 (PPU-ZW810E, native BF16, seed=42), saving atomically after every run:

  Stage 1 (`us_router_audit`, inference-only, ~15s):
    - Audits existing EXP-JOINT-SEGMOTE Ultrasound checkpoint (813 test frames)
      for GT+ (positive nerve) vs GT- (empty negative) MoTE routing specialization
      and records the exact Full anchor row (raw thr=0.5 & val-calibrated gate).

  Stage 2 (`multimodal_ext`, 2 runs, ~45 min):
    - Strictly controlled 4-modality unified ablations (same recipe as EXP-SEGMOTE-001):
        1. unified_single_head (use_segmote_head=False, use_ppt=True, use_early_vit=False,
                                use_mote=False, balance_coef=0.0)
           -> True shared single-head baseline, decoupling 4-expert head vs MoTE routing.
        2. unified_bal_0.01    (use_segmote_head=True, use_ppt=True, use_early_vit=True,
                                use_mote=True, balance_coef=0.01)
           -> Completes the CV^2 load-balance Pareto sweep lambda in {0.00, 0.01, 0.05}.

  Stage 3 (`ultrasound_ablation`, 3 runs, ~65 min):
    - Strictly controlled single-task component ablations on the largest, most
      heterogeneous task (Ultrasound: 813 test frames, 60% empty + 40% nerve):
        1. us_lora_only (LoRA=12, PPT=0, EarlyViT=0, MoTE=0, SegMoTEHead=0)
        2. us_wo_ppt    (LoRA=12, PPT=0, EarlyViT=1, MoTE=1, SegMoTEHead=1)
        3. us_wo_mote   (LoRA=12, PPT=1, EarlyViT=1, MoTE=0, SegMoTEHead=1)
      Evaluates both un-gated raw thr=0.50 (unconfounded GT+ Dice) and full-val
      calibrated empty-frame gating (apples-to-apples with Full 0.6901).
"""

from __future__ import annotations

import argparse
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from segment_anything import sam_model_registry

from models.medsam.segmote import MedSAMSegMoTE
from tools.run_segmote_full_ablation import (
    calibrate_gate_fine,
    eval_unified_with_gates,
    load_existing_json,
    routing_entropy,
)
from tools.train_joint_lora_segmote import (
    TASK_SPECS,
    apply_gate_and_eval,
    atomic_torch_save,
    atomic_write_json,
    augment_pair,
    load_task_index,
    read_item_arrays,
    resize_for_batch,
    seg_loss,
    set_seed,
)
from tools.train_medsam_segmote import (
    TASKS as UNIFIED_TASKS,
    augment_pair as unified_augment_pair,
    evaluate_drive_zero_shot as unified_eval_drive,
    evaluate_split as unified_eval_split,
    resize_for_batch as unified_resize,
    sample_task_item as unified_sample_item,
    segmote_loss as unified_segmote_loss,
)


@torch.no_grad()
def infer_probs_with_routing(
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
        rprobs = out["router_probs"][0].float().cpu().tolist()
        outputs.append({
            "sample_id": item["sample_id"],
            "patient_id": item["patient_id"],
            "has_foreground": bool(gt.sum() > 0),
            "prob": prob,
            "gt": gt,
            "moe_idx": int(out["moe_idx"][0].item()),
            "router_probs": [round(float(p), 5) for p in rprobs],
        })
    return outputs, round(float(np.mean(times_ms)), 2) if times_ms else 0.0


def summarize_routing_by_gt(preds: list[dict[str, Any]], num_experts: int = 4) -> dict[str, Any]:
    def _group_stats(sub: list[dict[str, Any]]) -> dict[str, Any]:
        counts = [0] * num_experts
        prob_sums = np.zeros(num_experts, dtype=np.float64)
        for rec in sub:
            counts[int(rec["moe_idx"])] += 1
            prob_sums += np.asarray(rec["router_probs"], dtype=np.float64)
        n = len(sub)
        mean_probs = [round(float(v / n), 4) for v in prob_sums] if n > 0 else [0.0] * num_experts
        return {
            "n_images": n,
            "top1_counts": counts,
            "top1_frac": [round(c / n, 4) for c in counts] if n > 0 else [0.0] * num_experts,
            "mean_router_probs": mean_probs,
            "routing_entropy_bits": routing_entropy(counts),
        }

    pos = [r for r in preds if r["has_foreground"]]
    neg = [r for r in preds if not r["has_foreground"]]
    return {
        "all": _group_stats(preds),
        "gt_positive": _group_stats(pos),
        "gt_negative": _group_stats(neg),
    }


def compact_eval_summary(agg: dict[str, Any]) -> dict[str, Any]:
    a = agg["all"]
    p = agg["gt_positive"]
    return {
        "all_dice": a["metrics"]["dice"]["patient_macro"],
        "gt_pos_dice": p["metrics"]["dice"]["patient_macro"],
        "all_iou": a["metrics"]["iou"]["patient_macro"],
        "all_precision": a["metrics"]["precision"]["patient_macro"],
        "all_recall": a["metrics"]["recall"]["patient_macro"],
        "all_hd95": a["metrics"]["hd95"]["patient_macro"],
        "gt_pos_hd95": p["metrics"]["hd95"]["patient_macro"],
        "n_negative_false_positives": a["n_negative_false_positives"],
        "n_complete_misses": a["n_complete_misses"],
        "empty_cases": a["empty_cases"],
    }


def run_stage_us_router_audit(
    data_root: Path,
    base_ckpt: Path,
    outputs_root: Path,
    device: torch.device,
    state: dict[str, Any],
    out_json: Path,
    force: bool = False,
) -> None:
    if state.get("us_full_anchor") and not force:
        print("[Stage 1: us_router_audit] Already present, skipping.", flush=True)
        return

    print("\n================ STAGE 1: Ultrasound Full Checkpoint Router & Pos/Neg Audit ================", flush=True)
    sam = sam_model_registry["vit_b"]()
    sam.load_state_dict(torch.load(base_ckpt, map_location="cpu", weights_only=True), strict=True)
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

    ckpt_p = outputs_root / "EXP-JOINT-SEGMOTE" / "ultrasound" / "checkpoints" / "best_val.pth"
    payload = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(payload["trainable_state_dict"])
    gate = payload["gate"]

    te_items = load_task_index(data_root, "ultrasound", "test")
    te_preds, ms = infer_probs_with_routing(model, te_items, device, use_bf16=True)
    raw_agg = apply_gate_and_eval(te_preds, threshold=0.5, min_area=0, min_peak=0.0)
    gated_agg = apply_gate_and_eval(te_preds, **gate)
    routing = summarize_routing_by_gt(te_preds, num_experts=4)

    state["us_full_anchor"] = {
        "variant": "us_full",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "parameter_counts": counts,
        "gate": gate,
        "mean_infer_ms": ms,
        "raw_thr050": compact_eval_summary(raw_agg),
        "val_gated": compact_eval_summary(gated_agg),
        "routing_by_gt": routing,
    }
    atomic_write_json(state, out_json)

    r0 = state["us_full_anchor"]["raw_thr050"]
    r1 = state["us_full_anchor"]["val_gated"]
    print(
        f"  [us_full] raw: All={r0['all_dice']:.4f} GT+={r0['gt_pos_dice']:.4f} NegFP={r0['n_negative_false_positives']} | "
        f"gated ({gate}): All={r1['all_dice']:.4f} GT+={r1['gt_pos_dice']:.4f} NegFP={r1['n_negative_false_positives']} Miss={r1['n_complete_misses']}",
        flush=True,
    )
    print(
        f"  [us_full routing] ALL={routing['all']['top1_counts']} | "
        f"GT+={routing['gt_positive']['top1_counts']} (mean_p={routing['gt_positive']['mean_router_probs']}) | "
        f"GT-={routing['gt_negative']['top1_counts']} (mean_p={routing['gt_negative']['mean_router_probs']})",
        flush=True,
    )
    del model, sam
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_one_unified_ext(
    name: str,
    model_kwargs: dict[str, Any],
    balance_coef: float,
    data_root: Path,
    base_ckpt: Path,
    out_dir: Path,
    device: torch.device,
    epochs: int = 40,
    steps_per_epoch: int = 80,
    seed: int = 42,
) -> dict[str, Any]:
    set_seed(seed)
    use_bf16 = device.type == "cuda"
    t_start = time.perf_counter()

    train_data: dict[str, dict[str, list[dict[str, Any]]]] = {}
    val_data: dict[str, list[dict[str, Any]]] = {}
    test_data: dict[str, list[dict[str, Any]]] = {}
    for tid in UNIFIED_TASKS:
        tr = load_task_index(data_root, tid, "train")
        va = load_task_index(data_root, tid, "val")
        te = load_task_index(data_root, tid, "test")
        train_data[tid] = {
            "all": tr,
            "pos": [x for x in tr if x["has_foreground"]],
            "neg": [x for x in tr if not x["has_foreground"]],
        }
        val_data[tid] = va
        test_data[tid] = te

    us_val = val_data["ultrasound"]
    us_pos = [x for x in us_val if x["has_foreground"]]
    us_neg = [x for x in us_val if not x["has_foreground"]]
    rng = random.Random(seed)
    rng.shuffle(us_pos)
    rng.shuffle(us_neg)
    us_val_fast = us_pos[:60] + us_neg[:60]

    sam = sam_model_registry["vit_b"]()
    sam.load_state_dict(torch.load(base_ckpt, map_location="cpu", weights_only=True), strict=True)
    model = MedSAMSegMoTE(sam, **model_kwargs).to(device)
    counts = model.parameter_counts()

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "image_encoder" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "image_encoder" not in n]
    param_groups = [{"params": head_params, "lr": 2e-4}]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": 1e-4})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-2)

    total_steps = epochs * steps_per_epoch
    warmup = max(1, int(0.08 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / warmup
        if s < warmup
        else 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * (s - warmup) / max(1, total_steps - warmup))),
    )

    ckpt_path = out_dir / name / "checkpoints" / "best_val.pth"
    best_macro_dice = -1.0
    best_epoch = 0
    best_ckpt_sha = ""
    history = []

    print(
        f"\n=== Extended Multi-Modal Ablation [{name}] bal={balance_coef} params={counts['trainable_total']:,} kwargs={model_kwargs} ===",
        flush=True,
    )
    for ep in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        ep_seg, ep_bal = [], []
        for _ in range(steps_per_epoch):
            imgs_b, msks_b, fg_b = [], [], []
            for tid in UNIFIED_TASKS:
                item = unified_sample_item(train_data[tid]["all"], train_data[tid]["pos"], train_data[tid]["neg"])
                img, msk = read_item_arrays(item)
                img, msk = unified_augment_pair(img, msk, tid)
                ir, mr = unified_resize(img, msk, train_size=512)
                imgs_b.append(ir)
                msks_b.append(mr)
                fg_b.append(bool(mr.sum() > 0))
            bx = torch.stack(imgs_b, dim=0).to(device)
            by = torch.stack(msks_b, dim=0).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(bx, out_size=(512, 512))
                sl = unified_segmote_loss(out["logits"], by, fg_b)
                bl = out["balance_loss"]
                loss = sl + balance_coef * bl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_seg.append(float(sl.item()))
            ep_bal.append(float(bl.item()))

        msg = f"  [{name}] Ep {ep:02d}/{epochs:02d} ({time.perf_counter()-ep_t0:.1f}s) | seg={np.mean(ep_seg):.4f} bal={np.mean(ep_bal):.4f}"
        if ep % 4 == 0 or ep == epochs:
            val_metrics = {}
            val_dices = []
            for tid in UNIFIED_TASKS:
                v_items = us_val_fast if tid == "ultrasound" else val_data[tid]
                agg, rinfo = unified_eval_split(model, v_items, device, threshold=0.5, use_bf16=use_bf16)
                dv = float(agg["all"]["metrics"]["dice"]["patient_macro"])
                val_dices.append(dv)
                val_metrics[tid] = {"all_dice": round(dv, 4), "routing": rinfo["expert_top1_counts"]}
            macro_val = float(np.mean(val_dices))
            msg += f" | val_macro={macro_val:.4f} " + " ".join(f"{t[:4]}={val_metrics[t]['all_dice']:.4f}" for t in UNIFIED_TASKS)
            history.append({"epoch": ep, "macro_val_dice": macro_val, "tasks": val_metrics})
            if macro_val > best_macro_dice:
                best_macro_dice = macro_val
                best_epoch = ep
                best_ckpt_sha = atomic_torch_save(
                    {
                        "variant": name,
                        "epoch": ep,
                        "best_macro_val_dice": macro_val,
                        "trainable_state_dict": model.trainable_state_dict(),
                        "parameter_counts": counts,
                    },
                    ckpt_path,
                )
                msg += " [NEW BEST]"
        print(msg, flush=True)

    best_payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(best_payload["trainable_state_dict"])

    print(f"  [{name}] Final Frozen Test (Best Ep {best_epoch}) raw & val-gated...", flush=True)
    test_raw: dict[str, Any] = {}
    for tid in UNIFIED_TASKS:
        agg, rinfo = unified_eval_split(model, test_data[tid], device, threshold=0.5, use_bf16=use_bf16)
        rinfo["routing_entropy_bits"] = routing_entropy(rinfo["expert_top1_counts"])
        test_raw[tid] = {"metrics": agg, "routing": rinfo}

    test_gated = eval_unified_with_gates(model, data_root, device)
    drive_res = unified_eval_drive(model, data_root / "DRIVE_external" / "test", device, threshold=0.5, use_bf16=use_bf16)
    train_sec = round(time.perf_counter() - t_start, 1)

    raw_macro = float(np.mean([test_raw[t]["metrics"]["all"]["metrics"]["dice"]["patient_macro"] for t in UNIFIED_TASKS]))
    gated_macro = float(np.mean([test_gated[t]["val_gated"]["all"]["metrics"]["dice"]["patient_macro"] for t in UNIFIED_TASKS]))
    print(
        f"==> [{name}] Macro Raw={raw_macro:.4f} Gated={gated_macro:.4f} | "
        f"DRIVE={drive_res['dice']['mean']:.4f}±{drive_res['dice']['std']:.4f} | {train_sec}s",
        flush=True,
    )

    del model, sam, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "variant": name,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_kwargs": model_kwargs,
        "use_segmote_head": bool(model_kwargs.get("use_segmote_head", True)),
        "use_mote": bool(model_kwargs.get("use_mote", True)),
        "balance_coef": balance_coef,
        "best_epoch": best_epoch,
        "best_macro_val_dice": best_macro_dice,
        "best_ckpt_sha256": best_ckpt_sha,
        "parameter_counts": counts,
        "train_sec": train_sec,
        "test_results": test_raw,
        "test_gated": test_gated,
        "drive_zero_shot": drive_res,
        "history": history,
    }


def run_stage_multimodal_ext(
    data_root: Path,
    base_ckpt: Path,
    out_dir: Path,
    device: torch.device,
    state: dict[str, Any],
    out_json: Path,
    force: bool = False,
) -> None:
    print("\n================ STAGE 2: Extended Multi-Modal MoTE & CV^2 Pareto Ablation ================", flush=True)
    mm = state.setdefault("multimodal_ext", {})
    base_uni = dict(
        num_experts=4,
        ppt_tokens=4,
        expert_rank=64,
        top_k=2,
        encoder_lora_depth=4,
        encoder_lora_rank=8,
        encoder_lora_alpha=16,
    )
    specs = [
        (
            "unified_single_head",
            {**base_uni, "use_ppt": True, "use_early_vit": False, "use_mote": False, "use_segmote_head": False},
            0.0,
        ),
        (
            "unified_bal_0.01",
            {**base_uni, "use_ppt": True, "use_early_vit": True, "use_mote": True, "use_segmote_head": True},
            0.01,
        ),
    ]
    for name, kw, bal_coef in specs:
        if name in mm and not force:
            print(f"  [multimodal_ext:{name}] Already completed, skipping.", flush=True)
            continue
        mm[name] = run_one_unified_ext(
            name, kw, bal_coef, data_root, base_ckpt, out_dir, device, epochs=40, steps_per_epoch=80, seed=42
        )
        state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(state, out_json)


def run_one_ultrasound_ablation(
    name: str,
    model_kwargs: dict[str, Any],
    data_root: Path,
    base_ckpt: Path,
    out_dir: Path,
    device: torch.device,
    seed: int = 42,
) -> dict[str, Any]:
    spec = TASK_SPECS["ultrasound"]
    set_seed(seed)
    use_bf16 = device.type == "cuda"
    t_start = time.perf_counter()

    tr_items = load_task_index(data_root, "ultrasound", "train")
    va_items = load_task_index(data_root, "ultrasound", "val")
    te_items = load_task_index(data_root, "ultrasound", "test")
    tr_pos = [x for x in tr_items if x["has_foreground"]]
    tr_neg = [x for x in tr_items if not x["has_foreground"]]

    rng = random.Random(seed)
    vp = [x for x in va_items if x["has_foreground"]]
    vn = [x for x in va_items if not x["has_foreground"]]
    rng.shuffle(vp)
    rng.shuffle(vn)
    va_fast = vp[:80] + vn[:80]

    sam = sam_model_registry["vit_b"]()
    sam.load_state_dict(torch.load(base_ckpt, map_location="cpu", weights_only=True), strict=True)
    model = MedSAMSegMoTE(sam, **model_kwargs).to(device)
    counts = model.parameter_counts()

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "image_encoder" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "image_encoder" not in n]
    param_groups = [{"params": head_params, "lr": spec["lr"]}]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": spec["lora_lr"]})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-2)

    total_steps = spec["epochs"] * spec["steps_per_epoch"]
    warmup = max(1, int(0.08 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / warmup
        if s < warmup
        else 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * (s - warmup) / max(1, total_steps - warmup))),
    )

    use_mote_loss = bool(model_kwargs.get("use_mote", True)) and bool(model_kwargs.get("use_segmote_head", True))
    ckpt_path = out_dir / name / "checkpoints" / "best_val.pth"
    best_score, best_epoch, best_ckpt_sha = -1.0, 0, ""
    history = []

    print(
        f"\n=== Ultrasound Ablation [{name}] params={counts['trainable_total']:,} kwargs={model_kwargs} ===",
        flush=True,
    )
    for ep in range(1, spec["epochs"] + 1):
        model.train()
        ep_t0 = time.perf_counter()
        ep_seg, ep_bal = [], []
        for _ in range(spec["steps_per_epoch"]):
            imgs_b, msks_b, fg_b = [], [], []
            for _ in range(spec["batch_size"]):
                item = random.choice(tr_pos) if random.random() < 0.65 else random.choice(tr_neg)
                img, msk = read_item_arrays(item)
                img, msk = augment_pair(img, msk, "ultrasound")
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
                loss = sl + (0.05 * bl if use_mote_loss else 0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_seg.append(float(sl.item()))
            ep_bal.append(float(bl.item()))

        msg = f"  [{name}] Ep {ep:02d}/{spec['epochs']:02d} ({time.perf_counter()-ep_t0:.1f}s) | seg={np.mean(ep_seg):.4f} bal={np.mean(ep_bal):.4f}"
        if ep % spec["val_every"] == 0 or ep == spec["epochs"]:
            vp_preds, _ = infer_probs_with_routing(model, va_fast, device, use_bf16=use_bf16)
            gate, v_agg = calibrate_gate_fine(vp_preds, spec["thresholds"], True)
            all_d = float(v_agg["all"]["metrics"]["dice"]["patient_macro"] or 0.0)
            pos_d = float(v_agg["gt_positive"]["metrics"]["dice"]["patient_macro"] or 0.0)
            score = 0.6 * all_d + 0.4 * pos_d
            msg += f" | val_all={all_d:.4f} val_pos={pos_d:.4f} gate={gate}"
            history.append({"epoch": ep, "val_all_dice": all_d, "val_pos_dice": pos_d, "gate": gate})
            if score > best_score:
                best_score = score
                best_epoch = ep
                best_ckpt_sha = atomic_torch_save(
                    {
                        "variant": name,
                        "task_id": "ultrasound",
                        "epoch": ep,
                        "trainable_state_dict": model.trainable_state_dict(),
                        "gate": gate,
                        "parameter_counts": counts,
                    },
                    ckpt_path,
                )
                msg += " [NEW BEST]"
        print(msg, flush=True)

    # Full val gate calibration & full frozen test evaluation (both raw thr=0.50 and val-gated)
    best_payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(best_payload["trainable_state_dict"])

    print(f"  [{name}] Calibrating final gate on FULL val ({len(va_items)} images)...", flush=True)
    full_val_preds, _ = infer_probs_with_routing(model, va_items, device, use_bf16=use_bf16)
    final_gate, _ = calibrate_gate_fine(full_val_preds, spec["thresholds"], True)
    best_payload["gate"] = final_gate
    best_ckpt_sha = atomic_torch_save(best_payload, ckpt_path)

    print(f"  [{name}] Evaluating on FULL frozen test ({len(te_items)} images) raw & gate={final_gate}...", flush=True)
    te_preds, ms = infer_probs_with_routing(model, te_items, device, use_bf16=use_bf16)
    raw_agg = apply_gate_and_eval(te_preds, threshold=0.5, min_area=0, min_peak=0.0)
    gated_agg = apply_gate_and_eval(te_preds, **final_gate)
    routing = summarize_routing_by_gt(te_preds, num_experts=4)
    train_sec = round(time.perf_counter() - t_start, 1)

    r0 = compact_eval_summary(raw_agg)
    r1 = compact_eval_summary(gated_agg)
    print(
        f"==> [{name}] raw: All={r0['all_dice']:.4f} GT+={r0['gt_pos_dice']:.4f} NegFP={r0['n_negative_false_positives']} | "
        f"gated: All={r1['all_dice']:.4f} GT+={r1['gt_pos_dice']:.4f} HD95={r1['all_hd95']:.2f} "
        f"NegFP={r1['n_negative_false_positives']} Miss={r1['n_complete_misses']} | "
        f"params={counts['trainable_total']:,} | {ms} ms | {train_sec}s",
        flush=True,
    )

    del model, sam, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "variant": name,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_kwargs": model_kwargs,
        "parameter_counts": counts,
        "best_epoch": best_epoch,
        "best_ckpt_sha256": best_ckpt_sha,
        "gate": final_gate,
        "mean_infer_ms": ms,
        "train_sec": train_sec,
        "raw_thr050": r0,
        "val_gated": r1,
        "routing_by_gt": routing,
        "history": history,
    }


def run_stage_ultrasound(
    data_root: Path,
    base_ckpt: Path,
    out_dir: Path,
    device: torch.device,
    state: dict[str, Any],
    out_json: Path,
    force: bool = False,
) -> None:
    print("\n================ STAGE 3: Heterogeneous Single-Task Ablation (Ultrasound, 813 Test Frames) ================", flush=True)
    us = state.setdefault("ultrasound_ablation", {})
    base_kw = dict(
        num_experts=4,
        ppt_tokens=4,
        expert_rank=64,
        top_k=2,
        encoder_lora_depth=12,
        encoder_lora_rank=8,
        encoder_lora_alpha=16,
        interm_block_idx=2,
    )
    specs = [
        ("us_lora_only", {**base_kw, "use_ppt": False, "use_early_vit": False, "use_mote": False, "use_segmote_head": False}),
        ("us_wo_ppt", {**base_kw, "use_ppt": False, "use_early_vit": True, "use_mote": True, "use_segmote_head": True}),
        ("us_wo_mote", {**base_kw, "use_ppt": True, "use_early_vit": True, "use_mote": False, "use_segmote_head": True}),
    ]
    for name, kw in specs:
        if name in us and not force:
            print(f"  [ultrasound_ablation:{name}] Already completed, skipping.", flush=True)
            continue
        us[name] = run_one_ultrasound_ablation(name, kw, data_root, base_ckpt, out_dir, device, seed=42)
        state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(state, out_json)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/root/cv-work-segmote/datasets"))
    parser.add_argument("--base-checkpoint", type=Path, default=Path("/root/cv-work-segmote/checkpoints/medsam/shared/medsam_vit_b.pth"))
    parser.add_argument("--outputs-root", type=Path, default=Path("/root/cv-work-segmote/outputs"))
    parser.add_argument("--out-dir", type=Path, default=Path("/root/cv-work-segmote/outputs/EXP-ABLATION-EXTENDED"))
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["us_router_audit", "multimodal_ext", "ultrasound_ablation"],
        choices=["us_router_audit", "multimodal_ext", "ultrasound_ablation"],
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "extended_ablation_summary.json"
    state = load_existing_json(out_json)
    state.setdefault("started_at_utc", datetime.now(timezone.utc).isoformat())
    state["device"] = str(device)
    if torch.cuda.is_available():
        state["gpu_name"] = torch.cuda.get_device_name(0)

    if "us_router_audit" in args.stages:
        run_stage_us_router_audit(args.data_root, args.base_checkpoint, args.outputs_root, device, state, out_json, force=args.force)
    if "multimodal_ext" in args.stages:
        run_stage_multimodal_ext(args.data_root, args.base_checkpoint, args.out_dir, device, state, out_json, force=args.force)
    if "ultrasound_ablation" in args.stages:
        run_stage_ultrasound(args.data_root, args.base_checkpoint, args.out_dir, device, state, out_json, force=args.force)

    state["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(state, out_json)
    print(f"\n=== EXTENDED ABLATION SUITE COMPLETED: {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
