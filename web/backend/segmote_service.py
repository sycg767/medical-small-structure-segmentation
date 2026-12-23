"""Web inference & benchmark service for MedSAM + Joint-LoRA (12 blocks) + SegMoTE."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np

from shared.contracts import validate_image, validate_mask
from shared.paths import ROOT, weight_path

SEGMOTE_DIR = ROOT / "checkpoints" / "medsam" / "segmote"
MEDSAM_BASE_CHECKPOINT = ROOT / "checkpoints" / "medsam" / "shared" / "medsam_vit_b.pth"
MEDSAM_BASE_SHA256 = "34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74"
OVERALL_SUMMARY_PATH = ROOT / "results" / "member_c" / "EXP-JOINT-SEGMOTE" / "overall_summary.json"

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
