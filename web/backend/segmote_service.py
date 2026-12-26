"""Web inference & benchmark service for MedSAM + Joint-LoRA (12 blocks) + SegMoTE."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from shared.contracts import validate_image, validate_mask
from shared.paths import ROOT, weight_path

SEGMOTE_DIR = ROOT / "checkpoints" / "medsam" / "segmote"
MEDSAM_BASE_CHECKPOINT = ROOT / "checkpoints" / "medsam" / "shared" / "medsam_vit_b.pth"
MEDSAM_BASE_SHA256 = "34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74"
OVERALL_SUMMARY_PATH = ROOT / "results" / "member_c" / "EXP-JOINT-SEGMOTE" / "overall_summary.json"
ABLATION_SUMMARY_PATH = ROOT / "results" / "member_c" / "EXP-JOINT-SEGMOTE" / "ablation_summary.json"
FULL_ABLATION_SUMMARY_PATH = ROOT / "results" / "member_c" / "EXP-JOINT-SEGMOTE" / "full_ablation_summary.json"
EXTENDED_ABLATION_SUMMARY_PATH = ROOT / "results" / "member_c" / "EXP-JOINT-SEGMOTE" / "extended_ablation_summary.json"
UNIFIED_SUMMARY_PATH = ROOT / "results" / "member_c" / "EXP-SEGMOTE-001" / "test_summary.json"
DRIVE_EVAL_PATH = ROOT / "results" / "member_c" / "external_drive_eval" / "drive_zero_shot_summary.json"
FAZ_REPORTS_DIR = ROOT / "outputs" / "ppusam" / "exp_reports"

SEGMOTE_EXP_IDS: dict[str, str] = {
    "chase_db1": "EXP-SEGMOTE-CHASE",
    "octa500_faz": "EXP-SEGMOTE-OCTA",
    "duke_dme": "EXP-SEGMOTE-DUKE",
    "ultrasound": "EXP-SEGMOTE-US",
}

_MODEL_HOLDER: dict[str, Any] = {
    "device": None,
    "model": None,
    "active_task": None,
    "gate": None,
    "ckpt_sha256": None,
}


def _ckpt_path(task_id: str) -> Path:
    return weight_path(SEGMOTE_DIR / f"medsam_{task_id}_joint_segmote.pth")


def _file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def segmote_status(task_id: str) -> dict[str, Any]:
    if task_id not in SEGMOTE_EXP_IDS:
        return {"available": False, "reason": "当前任务无 SegMoTE 权重", "config_path": None, "checkpoint_sha256": None}
    base_ckpt = weight_path(MEDSAM_BASE_CHECKPOINT)
    if not base_ckpt.is_file():
        return {"available": False, "reason": "缺少官方 MedSAM 基础权重", "config_path": None, "checkpoint_sha256": None}
    ckpt = _ckpt_path(task_id)
    if not ckpt.is_file():
        return {"available": False, "reason": "本地 Joint-LoRA + SegMoTE 权重缺失", "config_path": None, "checkpoint_sha256": None}
    if importlib.util.find_spec("segment_anything") is None:
        return {"available": False, "reason": "缺少 segment_anything 依赖", "config_path": None, "checkpoint_sha256": None}
    return {
        "available": True,
        "reason": "",
        "config_path": SEGMOTE_EXP_IDS[task_id],
        "checkpoint_sha256": _file_sha256(ckpt),
    }


def _ensure_model_for_task(task_id: str, device: str) -> tuple[Any, dict[str, Any], str]:
    import torch
    from segment_anything import sam_model_registry
    from models.medsam.segmote import MedSAMSegMoTE

    target = torch.device(device)
    if _MODEL_HOLDER["model"] is None or _MODEL_HOLDER["device"] != str(target):
        base_ckpt = weight_path(MEDSAM_BASE_CHECKPOINT)
        if _file_sha256(base_ckpt) != MEDSAM_BASE_SHA256:
            raise ValueError("MedSAM base checkpoint SHA256 mismatch")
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
        ).to(target)
        model.eval()
        _MODEL_HOLDER["model"] = model
        _MODEL_HOLDER["device"] = str(target)
        _MODEL_HOLDER["active_task"] = None

    if _MODEL_HOLDER["active_task"] != task_id:
        ckpt = _ckpt_path(task_id)
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing SegMoTE checkpoint: {ckpt}")
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        _MODEL_HOLDER["model"].load_trainable_state_dict(payload["trainable_state_dict"])
        _MODEL_HOLDER["model"].to(target).eval()
        _MODEL_HOLDER["active_task"] = task_id
        _MODEL_HOLDER["gate"] = payload.get("gate", {"threshold": 0.5, "min_area": 0, "min_peak": 0.0})
        _MODEL_HOLDER["ckpt_sha256"] = _file_sha256(ckpt)

    return _MODEL_HOLDER["model"], _MODEL_HOLDER["gate"], _MODEL_HOLDER["ckpt_sha256"]


def predict_segmote(image: np.ndarray, task_id: str, device: str) -> tuple[np.ndarray, str]:
    """Run prompt-free MedSAM + Joint-LoRA + SegMoTE inference with val-calibrated gating."""
    validate_image(image)
    h, w = image.shape[:2]
    model, gate, ckpt_sha = _ensure_model_for_task(task_id, device)

    import torch

    target = torch.device(device)
    use_bf16 = target.type == "cuda" and torch.cuda.is_bf16_supported()
    x = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).unsqueeze(0).to(target)

    with torch.inference_mode():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(x, out_size=(h, w))
        prob = torch.sigmoid(out["logits"][0, 0].float()).cpu().numpy()

    thr = float(gate.get("threshold", 0.5))
    min_area = int(gate.get("min_area", 0))
    min_peak = float(gate.get("min_peak", 0.0))

    mask = (prob > thr).astype(np.uint8)
    if float(prob.max()) < min_peak or int(mask.sum()) < min_area:
        mask = np.zeros((h, w), dtype=np.uint8)

    validate_mask(mask, (h, w))
    return mask, ckpt_sha


def segmote_benchmark_rows() -> list[dict[str, Any]]:
    if not OVERALL_SUMMARY_PATH.is_file():
        return []
    data = json.loads(OVERALL_SUMMARY_PATH.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for tid, exp_id in SEGMOTE_EXP_IDS.items():
        task_rec = data.get("tasks", {}).get(tid)
        if not task_rec:
            continue
        ts = task_rec["test_summary"]
        all_g = ts["all"]
        pos_g = ts["gt_positive"]
        am = all_g["metrics"]
        pm = pos_g["metrics"]
        rows.append({
            "experiment_id": exp_id,
            "kind": "extension",
            "owner": "C",
            "model_id": "medsam_ft",
            "task_id": tid,
            "prompt_protocol": "auto",
            "status": "PASS",
            "result_path": "docs/MEDSAM_JOINT_LORA_SEGMOTE_REPORT.md",
            "all_n_images": str(all_g["n_images"]),
            "all_n_patients": str(all_g["n_patients"]),
            "all_dice": am["dice"]["patient_macro"],
            "all_iou": am["iou"]["patient_macro"],
            "all_precision": am["precision"]["patient_macro"],
            "all_recall": am["recall"]["patient_macro"],
            "all_hd95": am["hd95"]["patient_macro"],
            "all_hd95_n_valid": str(am["hd95"]["n_valid_images"]),
            "all_hd95_coverage": str(am["hd95"]["valid_image_fraction"]),
            "gt_positive_n_images": str(pos_g["n_images"]),
            "gt_positive_n_patients": str(pos_g["n_patients"]),
            "gt_positive_dice": pm["dice"]["patient_macro"],
            "gt_positive_iou": pm["iou"]["patient_macro"],
            "gt_positive_precision": pm["precision"]["patient_macro"],
            "gt_positive_recall": pm["recall"]["patient_macro"],
            "gt_positive_hd95": pm["hd95"]["patient_macro"],
            "gt_positive_hd95_n_valid": str(pm["hd95"]["n_valid_images"]),
            "gt_positive_hd95_coverage": str(pm["hd95"]["valid_image_fraction"]),
        })
    return rows


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _routing_entropy_bits(counts: list[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            ent -= p * math.log2(p)
    return round(ent, 4)


def _format_gate_desc(gate: dict[str, Any] | None) -> str:
    if not gate:
        return "thr=0.50"
    parts = [f"thr={float(gate.get('threshold', 0.5)):.2f}"]
    if int(gate.get("min_area", 0)) > 0:
        parts.append(f"area≥{int(gate['min_area'])}")
    if float(gate.get("min_peak", 0.0)) > 0:
        parts.append(f"peak≥{float(gate['min_peak']):.2f}")
    return ", ".join(parts)


def medsam_ablation_payload() -> dict[str, Any]:
    """Assemble verified paper-style ablation & zero-shot generalization tables for Web UI."""
    overall = _read_json_safe(OVERALL_SUMMARY_PATH)
    legacy_ab = _read_json_safe(ABLATION_SUMMARY_PATH)
    full_ab = _read_json_safe(FULL_ABLATION_SUMMARY_PATH)
    ext_ab = _read_json_safe(EXTENDED_ABLATION_SUMMARY_PATH)
    unified = _read_json_safe(UNIFIED_SUMMARY_PATH)
    drive_eval = _read_json_safe(DRIVE_EVAL_PATH)

    chase_full = overall.get("tasks", {}).get("chase_db1", {})
    chase_full_m = chase_full.get("test_summary", {}).get("all", {}).get("metrics", {})
    chase_full_drive = chase_full.get("extra", {}).get("drive_zero_shot", {})

    ref_param_counts = full_ab.get("gating_ablation", {}).get("reference_active_parameter_counts", {})
    legacy_by_name = {v["variant"]: v for v in legacy_ab.get("variants", []) if isinstance(v, dict) and v.get("variant")}
    comp_map = full_ab.get("component_ablation", {})

    def _comp_row(
        row_id: str,
        group: str,
        label: str,
        flags: tuple[bool, bool, bool, bool],
        src: dict[str, Any] | None,
        fallback_params: int | None = None,
    ) -> dict[str, Any] | None:
        if not src:
            return None
        cm = src.get("chase_test", {})
        dz = src.get("drive_zero_shot", {})
        params = src.get("parameter_counts", {}).get("trainable_total") or fallback_params
        return {
            "id": row_id,
            "group": group,
            "label": label,
            "lora": flags[0],
            "ppt": flags[1],
            "early_vit": flags[2],
            "mote": flags[3],
            "trainable_params": params,
            "infer_ms": src.get("mean_infer_ms"),
            "chase_dice": cm.get("dice", {}).get("patient_macro"),
            "chase_iou": cm.get("iou", {}).get("patient_macro"),
            "chase_hd95": cm.get("hd95", {}).get("patient_macro"),
            "drive_dice": dz.get("dice", {}).get("mean") if isinstance(dz, dict) else None,
            "drive_dice_std": dz.get("dice", {}).get("std") if isinstance(dz, dict) else None,
            "drive_iou": dz.get("iou", {}).get("mean") if isinstance(dz, dict) else None,
            "drive_hd95": dz.get("hd95", {}).get("mean") if isinstance(dz, dict) else None,
        }

    component_rows: list[dict[str, Any]] = []
    progressive_specs = [
        ("decoder_only", "progressive", "M1 · Decoder-FT 基线（纯无框）", (False, False, False, False), comp_map.get("decoder_only"), None),
        ("joint_lora_only", "progressive", "M2 · + 12层 Joint-LoRA (r=8)", (True, False, False, False), comp_map.get("joint_lora_only"), None),
        ("joint_lora_ppt", "progressive", "M3 · + PPT 渐进提示令牌化", (True, True, False, False), comp_map.get("joint_lora_ppt"), None),
        ("wo_mote", "progressive", "M4 · + 早期 ViT 与 4 头均权 (= w/o MoTE 路由)", (True, True, True, False), legacy_by_name.get("wo_mote"), ref_param_counts.get("wo_mote", {}).get("trainable_total")),
    ]
    loo_specs = [
        ("wo_joint_lora", "leave_one_out", "L1 · w/o Joint-LoRA", (False, True, True, True), comp_map.get("wo_joint_lora"), None),
        ("wo_ppt", "leave_one_out", "L2 · w/o PPT 提示令牌", (True, False, True, True), comp_map.get("wo_ppt"), None),
        ("wo_early_vit", "leave_one_out", "L3 · w/o 早期 ViT 融合", (True, True, False, True), legacy_by_name.get("wo_early_vit"), ref_param_counts.get("wo_early_vit", {}).get("trainable_total")),
        ("wo_mote_loo", "leave_one_out", "L4 · w/o MoTE 稀疏路由（保留 4 头均权）", (True, True, True, False), legacy_by_name.get("wo_mote"), ref_param_counts.get("wo_mote", {}).get("trainable_total")),
    ]
    for row_id, grp, lbl, flg, src, fp in progressive_specs + loo_specs:
        r = _comp_row(row_id, grp, lbl, flg, src, fp)
        if r is not None:
            component_rows.append(r)

    if chase_full_m:
        component_rows.append({
            "id": "full",
            "group": "full",
            "label": "Full · Joint-LoRA + SegMoTE（最终主推）",
            "lora": True,
            "ppt": True,
            "early_vit": True,
            "mote": True,
            "trainable_params": chase_full.get("parameter_counts", {}).get("trainable_total"),
            "infer_ms": chase_full.get("mean_infer_ms"),
            "chase_dice": chase_full_m.get("dice", {}).get("patient_macro"),
            "chase_iou": chase_full_m.get("iou", {}).get("patient_macro"),
            "chase_hd95": chase_full_m.get("hd95", {}).get("patient_macro"),
            "drive_dice": chase_full_drive.get("dice", {}).get("mean"),
            "drive_dice_std": chase_full_drive.get("dice", {}).get("std"),
            "drive_iou": chase_full_drive.get("iou", {}).get("mean"),
            "drive_hd95": chase_full_drive.get("hd95", {}).get("mean"),
        })

    # Empty-frame gating ablation (Ultrasound & Duke DME)
    gating_rows: list[dict[str, Any]] = []
    gating_src = full_ab.get("gating_ablation", {}).get("joint_segmote", {})
    gate_labels = {
        "ultrasound": "Ultrasound（813 帧 · 含 488 阴性）",
        "duke_dme": "Duke DME（22 帧 · 含 6 阴性）",
    }
    for tid in ("ultrasound", "duke_dme"):
        rec = gating_src.get(tid)
        if not rec:
            continue
        gating_rows.append({
            "task_id": tid,
            "task_label": gate_labels[tid],
            "gate_desc": _format_gate_desc(rec.get("gate")),
            "mean_infer_ms": rec.get("mean_infer_ms"),
            "without_gate": rec.get("without_gate"),
            "with_gate": rec.get("with_gate"),
        })

    # Cross-dataset zero-shot generalization (CHASE_DB1 -> DRIVE n=20)
    source_chase_by_exp: dict[str, float] = {}
    for exp_id in ("C-EXP-001", "C-EXP-007", "C-EXP-012", "C-EXP-015"):
        s = _read_json_safe(ROOT / "results" / "member_c" / exp_id / "summary.json")
        val = s.get("all", {}).get("metrics", {}).get("dice", {}).get("patient_macro")
        if val is not None:
            source_chase_by_exp[exp_id] = float(val)

    gen_rows: list[dict[str, Any]] = []
    stage_meta = {
        "C-EXP-001": ("原版 MedSAM（冻结基线）", "2×2 自动框"),
        "C-EXP-007": ("MedSAM + 解码器微调", "2×2 自动框"),
        "C-EXP-012": ("MedSAM + Joint-LoRA（单图）", "2×2 自动框"),
        "C-EXP-015": ("MedSAM + 多尺度 Joint-LoRA", "4 框多尺度裁块"),
    }
    for m in drive_eval.get("models", []):
        eid = m.get("source_exp_id", "")
        if eid not in stage_meta:
            continue
        sm = m.get("summary", {})
        src_d = source_chase_by_exp.get(eid)
        drv_d = sm.get("dice", {}).get("mean")
        ret = round((drv_d / src_d) * 100.0, 1) if (src_d and drv_d is not None and eid != "C-EXP-001") else None
        lbl, prm = stage_meta[eid]
        gen_rows.append({
            "id": eid,
            "stage": lbl,
            "prompt": prm,
            "source_chase_dice": src_d,
            "drive_dice": drv_d,
            "drive_dice_std": sm.get("dice", {}).get("std"),
            "drive_iou": sm.get("iou", {}).get("mean"),
            "drive_precision": sm.get("precision", {}).get("mean"),
            "drive_recall": sm.get("recall", {}).get("mean"),
            "drive_hd95": sm.get("hd95", {}).get("mean"),
            "retention_pct": ret,
            "infer_ms": sm.get("mean_infer_ms"),
            "highlight": False,
        })

    if unified.get("drive_zero_shot"):
        ud = unified["drive_zero_shot"]
        uc_d = unified.get("test_results", {}).get("chase_db1", {}).get("metrics", {}).get("all", {}).get("metrics", {}).get("dice", {}).get("patient_macro")
        drv_d = ud.get("dice", {}).get("mean")
        gen_rows.append({
            "id": "EXP-SEGMOTE-001",
            "stage": "统一四模态 SegMoTE（单权重）",
            "prompt": "纯无框（PPT）",
            "source_chase_dice": uc_d,
            "drive_dice": drv_d,
            "drive_dice_std": ud.get("dice", {}).get("std"),
            "drive_iou": ud.get("iou", {}).get("mean"),
            "drive_precision": ud.get("precision", {}).get("mean"),
            "drive_recall": ud.get("recall", {}).get("mean"),
            "drive_hd95": ud.get("hd95", {}).get("mean"),
            "retention_pct": round((drv_d / uc_d) * 100.0, 1) if (uc_d and drv_d is not None) else None,
            "infer_ms": unified.get("test_results", {}).get("chase_db1", {}).get("routing", {}).get("mean_infer_ms"),
            "highlight": False,
        })

    if chase_full_drive:
        src_d = chase_full_m.get("dice", {}).get("patient_macro")
        drv_d = chase_full_drive.get("dice", {}).get("mean")
        gen_rows.append({
            "id": "EXP-JOINT-SEGMOTE",
            "stage": "MedSAM + Joint-LoRA + SegMoTE（最终主推）",
            "prompt": "纯无框（PPT）",
            "source_chase_dice": src_d,
            "drive_dice": drv_d,
            "drive_dice_std": chase_full_drive.get("dice", {}).get("std"),
            "drive_iou": chase_full_drive.get("iou", {}).get("mean"),
            "drive_precision": chase_full_drive.get("precision", {}).get("mean"),
            "drive_recall": chase_full_drive.get("recall", {}).get("mean"),
            "drive_hd95": chase_full_drive.get("hd95", {}).get("mean"),
            "retention_pct": round((drv_d / src_d) * 100.0, 1) if (src_d and drv_d is not None) else None,
            "infer_ms": chase_full.get("mean_infer_ms"),
            "highlight": True,
        })

    h2 = drive_eval.get("human_2nd_observer", {}).get("summary", {})
    human_ref = {
        "dice": h2.get("dice", {}).get("mean"),
        "dice_std": h2.get("dice", {}).get("std"),
        "iou": h2.get("iou", {}).get("mean"),
        "precision": h2.get("precision", {}).get("mean"),
        "recall": h2.get("recall", {}).get("mean"),
        "hd95": h2.get("hd95", {}).get("mean"),
    } if h2 else None

    # Hyperparameter & design sensitivity (Table 4)
    sens_map = full_ab.get("sensitivity_ablation", {})
    sensitivity_rows: list[dict[str, Any]] = []
    full_sens_ref = {
        "parameter_counts": chase_full.get("parameter_counts", {}),
        "mean_infer_ms": chase_full.get("mean_infer_ms"),
        "chase_test": chase_full_m,
        "drive_zero_shot": chase_full_drive,
    } if chase_full_m else None

    sens_specs = [
        ("LoRA 注入深度", "lora_depth4_r8", "Last-4 Blocks (r=8)", False, sens_map.get("lora_depth4_r8")),
        ("LoRA 注入深度", "default_depth12", "Full-12 Blocks (r=8, 默认)", True, full_sens_ref),
        ("LoRA 秩 (Rank)", "lora_depth12_r4", "Rank r=4 (α=8)", False, sens_map.get("lora_depth12_r4")),
        ("LoRA 秩 (Rank)", "default_r8", "Rank r=8 (α=16, 默认)", True, full_sens_ref),
        ("LoRA 秩 (Rank)", "lora_depth12_r16", "Rank r=16 (α=32)", False, sens_map.get("lora_depth12_r16")),
        ("PPT 提示令牌数", "ppt_tokens1", "P = 1 Token", False, sens_map.get("ppt_tokens1")),
        ("PPT 提示令牌数", "default_p4", "P = 4 Tokens (默认)", True, full_sens_ref),
        ("PPT 提示令牌数", "ppt_tokens8", "P = 8 Tokens", False, sens_map.get("ppt_tokens8")),
        ("早期 ViT 融合层位", "default_blk2", "ViT Block-2 (早期全局层, 默认)", True, full_sens_ref),
        ("早期 ViT 融合层位", "early_vit_block5", "ViT Block-5 (中层全局层)", False, sens_map.get("early_vit_block5")),
    ]
    for factor, sid, setting, is_def, src in sens_specs:
        if not src:
            continue
        cm = src.get("chase_test", {})
        dz = src.get("drive_zero_shot", {})
        sensitivity_rows.append({
            "factor": factor,
            "id": sid,
            "setting": setting,
            "is_default": is_def,
            "trainable_params": src.get("parameter_counts", {}).get("trainable_total"),
            "infer_ms": src.get("mean_infer_ms"),
            "chase_dice": cm.get("dice", {}).get("patient_macro"),
            "chase_hd95": cm.get("hd95", {}).get("patient_macro"),
            "drive_dice": dz.get("dice", {}).get("mean") if isinstance(dz, dict) else None,
            "drive_dice_std": dz.get("dice", {}).get("std") if isinstance(dz, dict) else None,
            "drive_hd95": dz.get("hd95", {}).get("mean") if isinstance(dz, dict) else None,
        })

    # Ultrasound large-sample (813 test frames) component ablation
    us_ab_rows: list[dict[str, Any]] = []
    us_ab_map = ext_ab.get("ultrasound_ablation", {})
    us_anchor = ext_ab.get("us_full_anchor")
    us_specs = [
        ("us_lora_only", "U1 · 纯 12 层 Joint-LoRA（无框基线）", (True, False, False, False), us_ab_map.get("us_lora_only"), False),
        ("us_wo_ppt", "U2 · w/o PPT 提示令牌（留一消融）", (True, False, True, True), us_ab_map.get("us_wo_ppt"), False),
        ("us_wo_mote", "U3 · w/o MoTE 路由（保留 PPT + 4 头均权）", (True, True, True, False), us_ab_map.get("us_wo_mote"), False),
        ("us_full", "Full · Joint-LoRA + SegMoTE（冻结主推）", (True, True, True, True), us_anchor, True),
    ]
    for uid, ulbl, uflg, usrc, is_f in us_specs:
        if not usrc:
            continue
        us_ab_rows.append({
            "id": uid,
            "label": ulbl,
            "lora": uflg[0],
            "ppt": uflg[1],
            "early_vit": uflg[2],
            "mote": uflg[3],
            "is_full": is_f,
            "trainable_params": usrc.get("parameter_counts", {}).get("trainable_total"),
            "infer_ms": usrc.get("mean_infer_ms"),
            "gate_desc": _format_gate_desc(usrc.get("gate")),
            "raw": usrc.get("raw_thr050"),
            "gated": usrc.get("val_gated"),
            "routing_by_gt": usrc.get("routing_by_gt"),
        })

    # Multi-modal unified MoTE ablation + routing matrix (Table 3)
    mm_map = full_ab.get("multimodal_ablation", {})
    mm_ext_map = ext_ab.get("multimodal_ext", {})
    uni_gated_full = full_ab.get("gating_ablation", {}).get("unified_full_gated", {})

    def _unified_row(
        uid: str,
        label: str,
        use_segmote_head: bool,
        use_mote: bool,
        bal_coef: float,
        src: dict[str, Any] | None,
        gated_override: dict[str, Any] | None = None,
        is_full: bool = False,
    ) -> dict[str, Any] | None:
        if not src:
            return None
        tr = src.get("test_results", {})
        tg = gated_override if gated_override is not None else src.get("test_gated", {})

        def _raw_d(tid: str) -> float | None:
            return tr.get(tid, {}).get("metrics", {}).get("all", {}).get("metrics", {}).get("dice", {}).get("patient_macro")

        def _gated_d(tid: str) -> float | None:
            return tg.get(tid, {}).get("val_gated", {}).get("all", {}).get("metrics", {}).get("dice", {}).get("patient_macro")

        us_pos = tr.get("ultrasound", {}).get("metrics", {}).get("gt_positive", {}).get("metrics", {}).get("dice", {}).get("patient_macro")
        raw_vals = [_raw_d(t) for t in ("chase_db1", "duke_dme", "octa500_faz", "ultrasound")]
        gated_vals = [_gated_d(t) for t in ("chase_db1", "duke_dme", "octa500_faz", "ultrasound")]
        ents = [
            _routing_entropy_bits(tr.get(t, {}).get("routing", {}).get("expert_top1_counts", []))
            for t in ("chase_db1", "duke_dme", "octa500_faz", "ultrasound")
            if tr.get(t, {}).get("routing", {}).get("expert_top1_counts")
        ]
        dz = src.get("drive_zero_shot", {})
        routing_by_task = {
            t: tr.get(t, {}).get("routing", {}).get("expert_top1_counts", [])
            for t in ("ultrasound", "octa500_faz", "chase_db1", "duke_dme")
        }
        total_by_exp = [0, 0, 0, 0]
        for cnts in routing_by_task.values():
            for idx_e, val_e in enumerate(cnts[:4]):
                total_by_exp[idx_e] += int(val_e)
        active_experts = sum(1 for c in total_by_exp if c > 0) if use_mote else None
        return {
            "id": uid,
            "label": label,
            "use_segmote_head": use_segmote_head,
            "use_mote": use_mote,
            "balance_coef": bal_coef,
            "is_full": is_full,
            "trainable_params": src.get("parameter_counts", {}).get("trainable_total"),
            "best_epoch": src.get("best_epoch"),
            "chase_dice": _raw_d("chase_db1"),
            "duke_raw": _raw_d("duke_dme"),
            "duke_gated": _gated_d("duke_dme"),
            "faz_dice": _raw_d("octa500_faz"),
            "us_raw": _raw_d("ultrasound"),
            "us_gated": _gated_d("ultrasound"),
            "us_gt_pos": us_pos,
            "drive_dice": dz.get("dice", {}).get("mean") if isinstance(dz, dict) else None,
            "macro4_raw": float(np.mean([v for v in raw_vals if v is not None])) if all(v is not None for v in raw_vals) else None,
            "macro4_gated": float(np.mean([v for v in gated_vals if v is not None])) if all(v is not None for v in gated_vals) else None,
            "mean_entropy_bits": round(float(np.mean(ents)), 3) if (use_mote and ents) else None,
            "active_experts": active_experts,
            "routing_by_task": routing_by_task,
        }

    mm_variants: list[dict[str, Any]] = []
    for uid, lbl, uh, um, bc, src, go, isf in [
        ("unified_single_head", "U-M1 · 纯单头共享解码器（无多专家头）", False, False, 0.0, mm_ext_map.get("unified_single_head"), None, False),
        ("unified_wo_mote", "U-M2 · w/o MoTE 路由（4 头均权）", True, False, 0.0, mm_map.get("unified_wo_mote"), None, False),
        ("unified_wo_balance", "U-M3 · MoTE w/o CV²（λ_bal = 0.00）", True, True, 0.0, mm_map.get("unified_wo_balance"), None, False),
        ("unified_bal_0.01", "U-M4 · MoTE + CV² 甜点（λ_bal = 0.01）", True, True, 0.01, mm_ext_map.get("unified_bal_0.01"), None, True),
        ("unified_full", "U-M5 · MoTE + CV² 强均衡（λ_bal = 0.05，001 基线）", True, True, 0.05, unified, uni_gated_full or None, False),
    ]:
        row = _unified_row(uid, lbl, uh, um, bc, src, go, isf)
        if row is not None:
            mm_variants.append(row)

    def _build_routing_matrix(src_obj: dict[str, Any] | None) -> list[dict[str, Any]]:
        mat: list[dict[str, Any]] = []
        if not src_obj or not src_obj.get("test_results"):
            return mat
        route_order = [
            ("ultrasound", "Ultrasound (n=813)"),
            ("octa500_faz", "OCTA-500 FAZ (n=50)"),
            ("chase_db1", "CHASE_DB1 (n=8)"),
            ("duke_dme", "Duke DME (n=22)"),
        ]
        for tid, label in route_order:
            counts = src_obj["test_results"].get(tid, {}).get("routing", {}).get("expert_top1_counts", [])
            if counts:
                total = max(1, sum(counts))
                pcts = [round((c / total) * 100.0, 1) for c in counts]
                best_i = int(np.argmax(counts))
                mat.append({
                    "task_id": tid,
                    "label": label,
                    "counts": counts,
                    "percents": pcts,
                    "dominant": f"Expert {best_i} ({pcts[best_i]:.1f}%)",
                    "entropy_bits": _routing_entropy_bits(counts),
                })
        return mat

    routing_matrix = _build_routing_matrix(unified)
    routing_matrix_bal001 = _build_routing_matrix(mm_ext_map.get("unified_bal_0.01"))

    # Strict OCTA-500 3M FAZ 80-epoch controlled ablation (n=50) + Bootstrap/Wilcoxon
    faz_rows: list[dict[str, Any]] = []
    faz_specs = [
        ("EXP-FAZ-004A", "原版 MedSAM（零提示）", False, False, False, False, FAZ_REPORTS_DIR / "EXP-FAZ-004-MEDSAM-BASELINE" / "summary.json", "zero"),
        ("EXP-FAZ-007", "Decoder-Only (Dice)", False, True, False, True, FAZ_REPORTS_DIR / "EXP-FAZ-007-DECODER-ONLY" / "summary.json", "std"),
        ("EXP-FAZ-008", "LoRA-r8 Only (Dice)", True, False, False, True, FAZ_REPORTS_DIR / "EXP-FAZ-008-LORA-R8" / "summary.json", "std"),
        ("EXP-FAZ-009", "Joint-LoRA + Dice", True, True, False, True, FAZ_REPORTS_DIR / "EXP-FAZ-009-JOINT-DICE" / "summary.json", "std"),
        ("EXP-FAZ-003", "Joint-LoRA + BCE+Dice", True, True, True, True, FAZ_REPORTS_DIR / "EXP-FAZ-003-MEDSAM-JOINT" / "summary.json", "std"),
    ]
    for fid, flbl, lora_f, dec_f, bce_f, dice_f, fpath, mode in faz_specs:
        fs = _read_json_safe(fpath)
        if not fs:
            continue
        m = fs.get("EXP-FAZ-004A_zero_prompt", {}).get("thr_0.80_primary", {}) if mode == "zero" else fs.get("metrics_case_level", {})
        if not m:
            continue
        faz_rows.append({
            "id": fid,
            "label": flbl,
            "lora": lora_f,
            "decoder": dec_f,
            "bce": bce_f,
            "dice_loss": dice_f,
            "trainable_params": 0 if mode == "zero" else fs.get("trainable_params"),
            "infer_ms": fs.get("EXP-FAZ-004A_zero_prompt", {}).get("inference_time_ms", {}).get("mean") if mode == "zero" else fs.get("inference_time_ms", {}).get("mean"),
            "dice": m.get("dice", {}).get("mean"),
            "dice_std": m.get("dice", {}).get("std"),
            "iou": m.get("iou", {}).get("mean"),
            "hd95": m.get("hd95", {}).get("mean"),
        })

    faz_paired: list[dict[str, Any]] = []
    paired_csv = FAZ_REPORTS_DIR / "ablation_paired_statistics.csv"
    if paired_csv.is_file():
        with paired_csv.open(newline="", encoding="utf-8") as stream:
            for r in csv.DictReader(stream):
                faz_paired.append({
                    "comparison": r["comparison"],
                    "dice_mean_diff": float(r["dice_mean_diff"]),
                    "dice_ci95_lo": float(r["dice_ci95_lo"]),
                    "dice_ci95_hi": float(r["dice_ci95_hi"]),
                    "hd95_mean_diff": float(r["hd95_mean_diff"]) if r.get("hd95_mean_diff") not in ("", None) else None,
                    "win_lose_tie": f"{r['dice_n_improved']} / {r['dice_n_worsened']} / {r['dice_n_tied']}",
                    "p_holm": float(r["wilcoxon_p_dice_holm"]) if r.get("wilcoxon_p_dice_holm") not in ("", None) else None,
                })

    return {
        "component_rows": component_rows,
        "ultrasound_ablation": us_ab_rows,
        "gating_rows": gating_rows,
        "generalization": {
            "source_dataset": "CHASE_DB1（16 张英国儿童手持眼底 · 999×960）",
            "target_dataset": "DRIVE Test（20 例荷兰成人桌面眼底 · 565×584 · 零训练/零微调/零重调阈值）",
            "human_2nd_observer": human_ref,
            "rows": gen_rows,
        },
        "sensitivity_rows": sensitivity_rows,
        "multimodal": {
            "variants": mm_variants,
            "routing_matrix": routing_matrix,
            "routing_matrix_bal001": routing_matrix_bal001,
        },
        "faz_ablation": {
            "n_cases": 50,
            "threshold": 0.80,
            "rows": faz_rows,
            "paired_stats": faz_paired,
        },
    }
