"""Comprehensive top-venue ablation suite for MedSAM + Joint-LoRA + SegMoTE.

Runs strictly controlled ablations on Server 1 (PPU-ZW810E, native BF16, seed=42)
with incremental atomic JSON saving after every variant:

  Stage 1 (`gating`):
    - Inference-only empty-frame gating ablation on existing EXP-JOINT-SEGMOTE
      checkpoints (Ultrasound & Duke DME) and existing EXP-SEGMOTE-001 checkpoint.
    - Also captures per-case DRIVE (n=20) scores for EXP-JOINT-SEGMOTE full model
      so paired Bootstrap/Wilcoxon statistics can be computed cleanly.

  Stage 2 (`components`):
    - 5 missing controlled component ablations on CHASE_DB1 + zero-shot DRIVE:
        1. decoder_only     (LoRA=0,  PPT=0, EarlyViT=0, MoTE=0, SegMoTEHead=0)
        2. joint_lora_only  (LoRA=12, PPT=0, EarlyViT=0, MoTE=0, SegMoTEHead=0)
        3. joint_lora_ppt   (LoRA=12, PPT=1, EarlyViT=0, MoTE=0, SegMoTEHead=0)
        4. wo_joint_lora    (LoRA=0,  PPT=1, EarlyViT=1, MoTE=1, SegMoTEHead=1)
        5. wo_ppt           (LoRA=12, PPT=0, EarlyViT=1, MoTE=1, SegMoTEHead=1)
      (Merges with existing `wo_early_vit`, `wo_mote`, and `full` from the same
       recipe & seed=42.)

  Stage 3 (`sensitivity`):
    - 6 controlled hyperparameter/architecture sensitivity runs on CHASE_DB1 + DRIVE:
        1. lora_depth4_r8   (encoder_lora_depth=4,  r=8,  alpha=16)
        2. lora_depth12_r4  (encoder_lora_depth=12, r=4,  alpha=8)
        3. lora_depth12_r16 (encoder_lora_depth=12, r=16, alpha=32)
        4. ppt_tokens1      (ppt_tokens=1)
        5. ppt_tokens8      (ppt_tokens=8)
        6. early_vit_block5 (interm_block_idx=5)

  Stage 4 (`multimodal`):
    - 2 controlled 4-modality unified ablations anchoring EXP-SEGMOTE-001
      (40 epochs x 80 steps/ep, B=4 balanced across 4 modalities, seed=42):
        1. unified_wo_mote    (use_mote=False, balance_coef=0.0)
        2. unified_wo_balance (use_mote=True,  balance_coef=0.0)
      Evaluates both raw thr=0.5 and val-calibrated empty-frame gating + routing.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from segment_anything import sam_model_registry

from models.medsam.segmote import MedSAMSegMoTE
from shared.metrics import evaluate
from tools.train_joint_lora_segmote import (
    TASK_SPECS,
    apply_gate_and_eval,
    atomic_torch_save,
    atomic_write_json,
    augment_pair,
    calibrate_gate_on_val,
    infer_probs_dataset,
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


def load_existing_json(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


@torch.no_grad()
def evaluate_drive_detailed(
    model: MedSAMSegMoTE,
    drive_test_dir: Path,
    device: torch.device,
    threshold: float,
    use_bf16: bool = True,
) -> dict[str, Any]:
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
        m = evaluate(pred, gt)
        per_case.append({
            "case_id": cid,
            "dice": float(m["dice"]),
            "iou": float(m["iou"]),
            "precision": float(m["precision"]) if m["precision"] is not None else None,
            "recall": float(m["recall"]) if m["recall"] is not None else None,
            "hd95": float(m["hd95"]) if m["hd95"] is not None else None,
        })

    summary: dict[str, Any] = {"n_cases": len(per_case), "threshold": threshold}
    for k in ("dice", "iou", "precision", "recall", "hd95"):
        vals = [float(c[k]) for c in per_case if c.get(k) is not None]
        summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0))} if vals else None
    summary["per_case"] = per_case
    return summary


def routing_entropy(counts: list[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            ent -= p * math.log2(p)
    return round(ent, 4)


def run_chase_variant(
    name: str,
    model_kwargs: dict[str, Any],
    data_root: Path,
    base_ckpt: Path,
    device: torch.device,
    seed: int = 42,
) -> dict[str, Any]:
    spec = TASK_SPECS["chase_db1"]
    set_seed(seed)
    tr_items = load_task_index(data_root, "chase_db1", "train")
    va_items = load_task_index(data_root, "chase_db1", "val")
    te_items = load_task_index(data_root, "chase_db1", "test")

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
    best_score, best_ep, best_sd = -1.0, 0, None
    best_gate = {"threshold": 0.5, "min_area": 0, "min_peak": 0.0}
    t_start = time.perf_counter()

    print(
        f"\n=== CHASE Ablation [{name}] params={counts['trainable_total']:,} kwargs={model_kwargs} ===",
        flush=True,
    )
    for ep in range(1, spec["epochs"] + 1):
        model.train()
        for _ in range(spec["steps_per_epoch"]):
            imgs_b, msks_b, fg_b = [], [], []
            for _ in range(spec["batch_size"]):
                img, msk = read_item_arrays(random.choice(tr_items))
                img, msk = augment_pair(img, msk, "chase_db1")
                ir, mr = resize_for_batch(img, msk, spec["train_size"])
                imgs_b.append(ir)
                msks_b.append(mr)
                fg_b.append(bool(mr.sum() > 0))
            bx = torch.stack(imgs_b).to(device)
            by = torch.stack(msks_b).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(bx, out_size=(spec["train_size"], spec["train_size"]))
                loss = seg_loss(out["logits"], by, fg_b) + (0.05 * out["balance_loss"] if use_mote_loss else 0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        if ep % spec["val_every"] == 0 or ep == spec["epochs"]:
            vp, _ = infer_probs_dataset(model, va_items, device, use_bf16=True)
            gate, v_agg = calibrate_gate_on_val(vp, spec["thresholds"], False)
            d = float(v_agg["all"]["metrics"]["dice"]["patient_macro"])
            print(f"  [{name}] Ep {ep:02d}/45 | val_dice={d:.4f} gate={gate}", flush=True)
            if d > best_score:
                best_score, best_ep, best_gate = d, ep, gate
                best_sd = model.trainable_state_dict()

    assert best_sd is not None
    model.load_trainable_state_dict(best_sd)
    tp, ms = infer_probs_dataset(model, te_items, device, use_bf16=True)
    t_agg = apply_gate_and_eval(tp, **best_gate)
    drive = evaluate_drive_detailed(model, data_root / "DRIVE_external" / "test", device, best_gate["threshold"], use_bf16=True)
    train_sec = round(time.perf_counter() - t_start, 1)

    cd = t_agg["all"]["metrics"]["dice"]["patient_macro"]
    chd = t_agg["all"]["metrics"]["hd95"]["patient_macro"]
    dd = drive["dice"]["mean"]
    dhd = drive["hd95"]["mean"]
    print(
        f"==> [{name}] CHASE Dice={cd:.4f} (HD95={chd:.2f}) | "
        f"DRIVE Dice={dd:.4f}±{drive['dice']['std']:.4f} (HD95={dhd:.2f}) | "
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
        "best_epoch": best_ep,
        "best_val_dice": round(best_score, 6),
        "gate": best_gate,
        "mean_infer_ms": ms,
        "train_sec": train_sec,
        "chase_test": t_agg["all"]["metrics"],
        "drive_zero_shot": drive,
    }


def calibrate_gate_fine(
    val_preds: list[dict[str, Any]],
    thresholds: list[float],
    has_negatives: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fast exact patient-macro Dice grid calibration (mathematically identical to summarize(evaluate))."""
    best_score = -1.0
    best_gate = {"threshold": thresholds[0], "min_area": 0, "min_peak": 0.0}
    area_grid = [0, 80, 200, 400, 800] if has_negatives else [0]
    peak_grid = [0.0, 0.65, 0.75, 0.85, 0.92, 0.95, 0.98] if has_negatives else [0.0]

    # Precompute per-image scalars once per threshold (avoids thousands of redundant HD95 EDT calls)
    peaks = [float(rec["prob"].max()) for rec in val_preds]
    gt_sums = [int(rec["gt"].sum()) for rec in val_preds]
    pids = [rec["patient_id"] for rec in val_preds]

    for thr in thresholds:
        pred_sums = []
        inters = []
        for rec in val_preds:
            m = rec["prob"] > thr
            pred_sums.append(int(m.sum()))
            inters.append(int(np.logical_and(m, rec["gt"] > 0).sum()))

        for min_area in area_grid:
            for min_peak in peak_grid:
                if min_peak > 0 and min_peak < thr:
                    continue
                all_by_p: dict[str, list[float]] = {}
                pos_by_p: dict[str, list[float]] = {}
                for i, pid in enumerate(pids):
                    gs = gt_sums[i]
                    ps = 0 if (peaks[i] < min_peak or pred_sums[i] < min_area) else pred_sums[i]
                    if ps == 0 and gs == 0:
                        d = 1.0
                    elif ps == 0 or gs == 0:
                        d = 0.0
                    else:
                        d = (2.0 * inters[i]) / (ps + gs)
                    all_by_p.setdefault(pid, []).append(d)
                    if gs > 0:
                        pos_by_p.setdefault(pid, []).append(d)
                all_d = float(np.mean([np.mean(v) for v in all_by_p.values()])) if all_by_p else 0.0
                pos_d = float(np.mean([np.mean(v) for v in pos_by_p.values()])) if pos_by_p else 0.0
                score = (0.6 * all_d + 0.4 * pos_d) if has_negatives else all_d
                if has_negatives and pos_d < 0.25:
                    score -= 1.0
                if score > best_score:
                    best_score = score
                    best_gate = {"threshold": thr, "min_area": min_area, "min_peak": min_peak}

    best_agg = apply_gate_and_eval(val_preds, **best_gate)
    return best_gate, best_agg


def eval_unified_with_gates(
    model: MedSAMSegMoTE,
    data_root: Path,
    device: torch.device,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tid in UNIFIED_TASKS:
        va_items = load_task_index(data_root, tid, "val")
        te_items = load_task_index(data_root, tid, "test")
        spec = TASK_SPECS[tid]
        va_preds, _ = infer_probs_dataset(model, va_items, device, use_bf16=True)
        gate, _ = calibrate_gate_fine(va_preds, spec["thresholds"], spec["has_negatives"])
        te_preds, ms = infer_probs_dataset(model, te_items, device, use_bf16=True)
        raw_agg = apply_gate_and_eval(te_preds, threshold=0.5, min_area=0, min_peak=0.0)
        gated_agg = apply_gate_and_eval(te_preds, **gate)
        moe_counts = [0] * model.num_experts
        for r in te_preds:
            moe_counts[r["moe_idx"]] += 1
        out[tid] = {
            "val_gate": gate,
            "mean_infer_ms": ms,
            "expert_top1_counts": moe_counts,
            "routing_entropy_bits": routing_entropy(moe_counts),
            "raw_thr050": raw_agg,
            "val_gated": gated_agg,
        }
        r_ad = raw_agg["all"]["metrics"]["dice"]["patient_macro"]
        g_ad = gated_agg["all"]["metrics"]["dice"]["patient_macro"]
        g_pd = gated_agg["gt_positive"]["metrics"]["dice"]["patient_macro"]
        print(
            f"    [{tid:11s}] raw={r_ad:.4f} -> gated={g_ad:.4f} (GT+={g_pd:.4f}, gate={gate}) | routing={moe_counts}",
            flush=True,
        )
    return out


def run_stage_gating(
    data_root: Path,
    base_ckpt: Path,
    outputs_root: Path,
    device: torch.device,
    state: dict[str, Any],
    out_json: Path,
    force: bool = False,
) -> None:
    if state.get("gating_ablation") and not force:
        print("[Stage 1: gating] Already present, skipping.", flush=True)
        return

    print("\n================ STAGE 1: Empty-Frame Gating & Full DRIVE Per-Case Audit ================", flush=True)
    gating_res: dict[str, Any] = {"completed_at_utc": datetime.now(timezone.utc).isoformat(), "joint_segmote": {}}

    # 1A. EXP-JOINT-SEGMOTE gating ablation on ultrasound & duke_dme + detailed DRIVE per-case on chase_db1
    sam = sam_model_registry["vit_b"]()
    sam.load_state_dict(torch.load(base_ckpt, map_location="cpu", weights_only=True), strict=True)
    model = MedSAMSegMoTE(
        sam, num_experts=4, ppt_tokens=4, expert_rank=64, top_k=2,
        encoder_lora_depth=12, encoder_lora_rank=8, encoder_lora_alpha=16,
    ).to(device)

    for tid in ("ultrasound", "duke_dme"):
        ckpt_p = outputs_root / "EXP-JOINT-SEGMOTE" / tid / "checkpoints" / "best_val.pth"
        payload = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(payload["trainable_state_dict"])
        gate = payload["gate"]
        te_items = load_task_index(data_root, tid, "test")
        te_preds, ms = infer_probs_dataset(model, te_items, device, use_bf16=True)
        raw_agg = apply_gate_and_eval(te_preds, threshold=0.5, min_area=0, min_peak=0.0)
        gated_agg = apply_gate_and_eval(te_preds, **gate)
        gating_res["joint_segmote"][tid] = {
            "gate": gate,
            "mean_infer_ms": ms,
            "without_gate": {
                "all_dice": raw_agg["all"]["metrics"]["dice"]["patient_macro"],
                "gt_pos_dice": raw_agg["gt_positive"]["metrics"]["dice"]["patient_macro"],
                "all_iou": raw_agg["all"]["metrics"]["iou"]["patient_macro"],
                "all_precision": raw_agg["all"]["metrics"]["precision"]["patient_macro"],
                "all_recall": raw_agg["all"]["metrics"]["recall"]["patient_macro"],
                "all_hd95": raw_agg["all"]["metrics"]["hd95"]["patient_macro"],
                "n_negative_false_positives": raw_agg["all"]["n_negative_false_positives"],
                "n_complete_misses": raw_agg["all"]["n_complete_misses"],
                "empty_cases": raw_agg["all"]["empty_cases"],
            },
            "with_gate": {
                "all_dice": gated_agg["all"]["metrics"]["dice"]["patient_macro"],
                "gt_pos_dice": gated_agg["gt_positive"]["metrics"]["dice"]["patient_macro"],
                "all_iou": gated_agg["all"]["metrics"]["iou"]["patient_macro"],
                "all_precision": gated_agg["all"]["metrics"]["precision"]["patient_macro"],
                "all_recall": gated_agg["all"]["metrics"]["recall"]["patient_macro"],
                "all_hd95": gated_agg["all"]["metrics"]["hd95"]["patient_macro"],
                "n_negative_false_positives": gated_agg["all"]["n_negative_false_positives"],
                "n_complete_misses": gated_agg["all"]["n_complete_misses"],
                "empty_cases": gated_agg["all"]["empty_cases"],
            },
        }
        w0 = gating_res["joint_segmote"][tid]["without_gate"]
        w1 = gating_res["joint_segmote"][tid]["with_gate"]
        print(
            f"  [Gating {tid}] w/o Gate: All={w0['all_dice']:.4f} Pos={w0['gt_pos_dice']:.4f} "
            f"NegFP={w0['n_negative_false_positives']} Miss={w0['n_complete_misses']} | "
            f"w/ Gate ({gate}): All={w1['all_dice']:.4f} Pos={w1['gt_pos_dice']:.4f} "
            f"NegFP={w1['n_negative_false_positives']} Miss={w1['n_complete_misses']}",
            flush=True,
        )

    # Full CHASE checkpoint detailed DRIVE per-case
    chase_ckpt = outputs_root / "EXP-JOINT-SEGMOTE" / "chase_db1" / "checkpoints" / "best_val.pth"
    payload = torch.load(chase_ckpt, map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(payload["trainable_state_dict"])
    gating_res["full_chase_drive_detailed"] = evaluate_drive_detailed(
        model, data_root / "DRIVE_external" / "test", device, float(payload["gate"]["threshold"]), use_bf16=True
    )
    print(
        f"  [Full CHASE DRIVE] Dice={gating_res['full_chase_drive_detailed']['dice']['mean']:.4f} "
        f"± {gating_res['full_chase_drive_detailed']['dice']['std']:.4f}",
        flush=True,
    )
    del model, sam
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 1B. Existing EXP-SEGMOTE-001 (unified full) gated evaluation
    uni_ckpt = outputs_root / "EXP-SEGMOTE-001" / "checkpoints" / "best_val.pth"
    if uni_ckpt.is_file():
        print("  [Unified EXP-SEGMOTE-001 Full] Evaluating raw vs val-calibrated gate...", flush=True)
        sam_u = sam_model_registry["vit_b"]()
        sam_u.load_state_dict(torch.load(base_ckpt, map_location="cpu", weights_only=True), strict=True)
        model_u = MedSAMSegMoTE(
            sam_u, num_experts=4, ppt_tokens=4, expert_rank=64, top_k=2,
            encoder_lora_depth=4, encoder_lora_rank=8, encoder_lora_alpha=16,
        ).to(device)
        u_payload = torch.load(uni_ckpt, map_location="cpu", weights_only=False)
        model_u.load_trainable_state_dict(u_payload["trainable_state_dict"])
        gating_res["unified_full_gated"] = eval_unified_with_gates(model_u, data_root, device)
        del model_u, sam_u
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Record exact active trainable parameter counts for existing ablation rows (wo_early_vit, wo_mote, full)
    ref_counts: dict[str, Any] = {}
    for ref_name, ref_kw in [
        ("wo_early_vit", dict(encoder_lora_depth=12, use_ppt=True, use_early_vit=False, use_mote=True, use_segmote_head=True)),
        ("wo_mote", dict(encoder_lora_depth=12, use_ppt=True, use_early_vit=True, use_mote=False, use_segmote_head=True)),
        ("full", dict(encoder_lora_depth=12, use_ppt=True, use_early_vit=True, use_mote=True, use_segmote_head=True)),
    ]:
        s_tmp = sam_model_registry["vit_b"]()
        m_tmp = MedSAMSegMoTE(s_tmp, num_experts=4, ppt_tokens=4, expert_rank=64, top_k=2, **ref_kw)
        ref_counts[ref_name] = m_tmp.parameter_counts()
        del m_tmp, s_tmp
    gating_res["reference_active_parameter_counts"] = ref_counts

    state["gating_ablation"] = gating_res
    atomic_write_json(state, out_json)


def run_stage_components(
    data_root: Path,
    base_ckpt: Path,
    device: torch.device,
    state: dict[str, Any],
    out_json: Path,
    force: bool = False,
) -> None:
    print("\n================ STAGE 2: Core Component Ablation (CHASE_DB1 + DRIVE) ================", flush=True)
    comp = state.setdefault("component_ablation", {})
    specs = [
        (
            "decoder_only",
            dict(num_experts=4, ppt_tokens=4, expert_rank=64, top_k=2, encoder_lora_depth=0, encoder_lora_rank=8, encoder_lora_alpha=16, use_ppt=False, use_early_vit=False, use_mote=False, use_segmote_head=False),
        ),
        (
            "joint_lora_only",
            dict(num_experts=4, ppt_tokens=4, expert_rank=64, top_k=2, encoder_lora_depth=12, encoder_lora_rank=8, encoder_lora_alpha=16, use_ppt=False, use_early_vit=False, use_mote=False, use_segmote_head=False),
        ),
        (
            "joint_lora_ppt",
            dict(num_experts=4, ppt_tokens=4, expert_rank=64, top_k=2, encoder_lora_depth=12, encoder_lora_rank=8, encoder_lora_alpha=16, use_ppt=True, use_early_vit=False, use_mote=False, use_segmote_head=False),
        ),
        (
            "wo_joint_lora",
            dict(num_experts=4, ppt_tokens=4, expert_rank=64, top_k=2, encoder_lora_depth=0, encoder_lora_rank=8, encoder_lora_alpha=16, use_ppt=True, use_early_vit=True, use_mote=True, use_segmote_head=True),
        ),
        (
            "wo_ppt",
            dict(num_experts=4, ppt_tokens=4, expert_rank=64, top_k=2, encoder_lora_depth=12, encoder_lora_rank=8, encoder_lora_alpha=16, use_ppt=False, use_early_vit=True, use_mote=True, use_segmote_head=True),
        ),
    ]
    for name, kw in specs:
        if name in comp and not force:
            print(f"  [components:{name}] Already completed, skipping.", flush=True)
            continue
        comp[name] = run_chase_variant(name, kw, data_root, base_ckpt, device, seed=42)
        state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(state, out_json)


def run_stage_sensitivity(
    data_root: Path,
    base_ckpt: Path,
    device: torch.device,
    state: dict[str, Any],
    out_json: Path,
    force: bool = False,
) -> None:
    print("\n================ STAGE 3: Hyperparameter & Design Sensitivity (CHASE_DB1 + DRIVE) ================", flush=True)
    sens = state.setdefault("sensitivity_ablation", {})
    base_kw = dict(num_experts=4, ppt_tokens=4, expert_rank=64, top_k=2, encoder_lora_depth=12, encoder_lora_rank=8, encoder_lora_alpha=16, interm_block_idx=2, use_ppt=True, use_early_vit=True, use_mote=True, use_segmote_head=True)
    specs = [
        ("lora_depth4_r8", {**base_kw, "encoder_lora_depth": 4}),
        ("lora_depth12_r4", {**base_kw, "encoder_lora_rank": 4, "encoder_lora_alpha": 8}),
        ("lora_depth12_r16", {**base_kw, "encoder_lora_rank": 16, "encoder_lora_alpha": 32}),
        ("ppt_tokens1", {**base_kw, "ppt_tokens": 1}),
        ("ppt_tokens8", {**base_kw, "ppt_tokens": 8}),
        ("early_vit_block5", {**base_kw, "interm_block_idx": 5}),
    ]
    for name, kw in specs:
        if name in sens and not force:
            print(f"  [sensitivity:{name}] Already completed, skipping.", flush=True)
            continue
        sens[name] = run_chase_variant(name, kw, data_root, base_ckpt, device, seed=42)
        state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(state, out_json)


def run_one_unified_ablation(
    name: str,
    use_mote: bool,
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
    model = MedSAMSegMoTE(
        sam,
        num_experts=4,
        ppt_tokens=4,
        expert_rank=64,
        top_k=2,
        encoder_lora_depth=4,
        encoder_lora_rank=8,
        encoder_lora_alpha=16,
        use_mote=use_mote,
    ).to(device)
    counts = model.parameter_counts()

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "image_encoder" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "image_encoder" not in n]
    optimizer = torch.optim.AdamW(
        [{"params": head_params, "lr": 2e-4}, {"params": lora_params, "lr": 1e-4}],
        weight_decay=1e-2,
    )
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
        f"\n=== Multi-Modal Unified Ablation [{name}] use_mote={use_mote} balance_coef={balance_coef} params={counts['trainable_total']:,} ===",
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

    print(
        f"==> [{name}] DRIVE Dice={drive_res['dice']['mean']:.4f} ± {drive_res['dice']['std']:.4f} | total={train_sec}s",
        flush=True,
    )

    del model, sam, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "variant": name,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "use_mote": use_mote,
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


def run_stage_multimodal(
    data_root: Path,
    base_ckpt: Path,
    out_dir: Path,
    device: torch.device,
    state: dict[str, Any],
    out_json: Path,
    force: bool = False,
) -> None:
    print("\n================ STAGE 4: Multi-Modal Unified MoTE Ablation (4 Modalities) ================", flush=True)
    mm = state.setdefault("multimodal_ablation", {})
    specs = [
        ("unified_wo_mote", False, 0.0),
        ("unified_wo_balance", True, 0.0),
    ]
    for name, use_mote, bal_coef in specs:
        if name in mm and not force:
            print(f"  [multimodal:{name}] Already completed, skipping.", flush=True)
            continue
        mm[name] = run_one_unified_ablation(
            name, use_mote, bal_coef, data_root, base_ckpt, out_dir, device, epochs=40, steps_per_epoch=80, seed=42
        )
        state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(state, out_json)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/root/cv-work-segmote/datasets"))
    parser.add_argument("--base-checkpoint", type=Path, default=Path("/root/cv-work-segmote/checkpoints/medsam/shared/medsam_vit_b.pth"))
    parser.add_argument("--outputs-root", type=Path, default=Path("/root/cv-work-segmote/outputs"))
    parser.add_argument("--out-dir", type=Path, default=Path("/root/cv-work-segmote/outputs/EXP-ABLATION-FULL"))
    parser.add_argument("--stages", nargs="+", default=["gating", "components", "sensitivity", "multimodal"], choices=["gating", "components", "sensitivity", "multimodal"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "full_ablation_summary.json"
    state = load_existing_json(out_json)
    state.setdefault("started_at_utc", datetime.now(timezone.utc).isoformat())
    state["device"] = str(device)
    if torch.cuda.is_available():
        state["gpu_name"] = torch.cuda.get_device_name(0)

    if "gating" in args.stages:
        run_stage_gating(args.data_root, args.base_checkpoint, args.outputs_root, device, state, out_json, force=args.force)
    if "components" in args.stages:
        run_stage_components(args.data_root, args.base_checkpoint, device, state, out_json, force=args.force)
    if "sensitivity" in args.stages:
        run_stage_sensitivity(args.data_root, args.base_checkpoint, device, state, out_json, force=args.force)
    if "multimodal" in args.stages:
        run_stage_multimodal(args.data_root, args.base_checkpoint, args.out_dir, device, state, out_json, force=args.force)

    state["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(state, out_json)
    print(f"\n=== FULL ABLATION SUITE COMPLETED: {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
