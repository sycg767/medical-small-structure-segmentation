"""OCTA-500 3M FAZ dataset loader, adaptive auto-prompt, and MedSAM Joint-LoRA inference."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from shared.contracts import Prompt, validate_image, validate_mask, validate_prompt
from shared.paths import ROOT, weight_path

OCTA_TASK_ID = "octa500_faz"
OCTA_DATASET_DIR = ROOT / "datasets" / "OCTA_500_3M"
OCTA_FT_CHECKPOINT = ROOT / "checkpoints" / "medsam" / "finetuned" / "medsam_octa500_faz_joint_lora.pth"
OCTA_FT_SHA256 = "b5478437cf92a81fccbdf5586ea65798ca45d99c7a7b6d328c788d5a4cd9f8be"
MEDSAM_BASE_CHECKPOINT = ROOT / "checkpoints" / "medsam" / "shared" / "medsam_vit_b.pth"
MEDSAM_BASE_SHA256 = "34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74"

# Official OCTA-500 3M split (200 cases: 10301..10500)
SPLIT_RANGES: dict[str, range] = {
    "train": range(10301, 10441),
    "val": range(10441, 10451),
    "test": range(10451, 10501),
}

# Official 3-channel order: [OCTA(OPL_BM), OCTA(ILM_OPL), OCTA(FULL)]
CHANNEL_DIRS = ("OCTA(OPL_BM)", "OCTA(ILM_OPL)", "OCTA(FULL)")

_NATIVE_CACHE: dict[str, Any] = {}
_JOINT_CACHE: dict[str, Any] = {}


def is_octa_dataset_available() -> bool:
    proj = OCTA_DATASET_DIR / "ProjectionMaps"
    gt = OCTA_DATASET_DIR / "GT_FAZ"
    return (
        gt.is_dir()
        and all((proj / ch).is_dir() for ch in CHANNEL_DIRS)
        and (gt / "10451.bmp").is_file()
    )


def octa_dataset_stats() -> dict[str, Any]:
    local_ok = is_octa_dataset_available()
    splits = {
        "train": {"images": 140, "positive": 140, "patients": 140},
        "val": {"images": 10, "positive": 10, "patients": 10},
        "test": {"images": 50, "positive": 50, "patients": 50},
    }
    return {
        "dataset_version": "OCTA-500_3M_FAZ_v1",
        "total_images": 200,
        "total_patients": 200,
        "positive_images": 200,
        "negative_images": 0,
        "resolutions": ["304×304"],
        "splits": splits,
        "local_available": local_ok,
    }


def list_octa_samples(split: str = "test", offset: int = 0, limit: int = 24) -> dict[str, Any]:
    if not is_octa_dataset_available():
        return {"available": False, "total": 0, "samples": []}
    ids = [str(cid) for cid in SPLIT_RANGES.get(split, SPLIT_RANGES["test"])]
    page = ids[offset : offset + limit]
    return {
        "available": True,
        "task_id": OCTA_TASK_ID,
        "split": split,
        "total": len(ids),
        "samples": [
            {
                "sample_id": cid,
                "patient_id": cid,
                "split": split,
                "has_foreground": True,
                "width": 304,
                "height": 304,
            }
            for cid in page
        ],
    }


def _find_split(sample_id: str) -> str:
    try:
        cid = int(sample_id)
    except ValueError as err:
        raise ValueError(f"Sample not found: {sample_id}") from err
    for sp, rng in SPLIT_RANGES.items():
        if cid in rng:
            return sp
    raise ValueError(f"Sample not found: {sample_id}")


def load_octa_arrays(sample_id: str) -> tuple[np.ndarray, np.ndarray, str]:
    split = _find_split(sample_id)
    proj = OCTA_DATASET_DIR / "ProjectionMaps"
    channels = []
    for ch in CHANNEL_DIRS:
        p = proj / ch / f"{sample_id}.bmp"
        if not p.is_file():
            raise FileNotFoundError(f"Missing OCTA channel file: {p}")
        with Image.open(p) as im:
            channels.append(np.asarray(im.convert("L"), dtype=np.uint8))
    image = np.stack(channels, axis=-1)
    gt_path = OCTA_DATASET_DIR / "GT_FAZ" / f"{sample_id}.bmp"
    if not gt_path.is_file():
        raise FileNotFoundError(f"Missing OCTA GT_FAZ file: {gt_path}")
    with Image.open(gt_path) as im:
        gt = (np.asarray(im.convert("L"), dtype=np.uint8) > 0).astype(np.uint8)
    validate_image(image)
    validate_mask(gt, image.shape[:2])
    return image, gt, split


def octa_auto_prompt(image: np.ndarray) -> dict[str, Any]:
    """Adaptive dark-region FAZ box detector on OCTA(ILM_OPL) channel (EXP-FAZ-005 B_adaptive_q08_m10)."""
    validate_image(image)
    h, w = image.shape[:2]
    # Channel 1 is OCTA(ILM_OPL) where FAZ is a dark central region
    ilm_opl = image[:, :, 1].astype(np.float32)

    # Central ROI search (25%..75% of image)
    ry0, ry1 = int(round(0.25 * h)), int(round(0.75 * h))
    rx0, rx1 = int(round(0.25 * w)), int(round(0.75 * w))
    roi = ilm_opl[ry0:ry1, rx0:rx1]

    box: tuple[int, int, int, int] | None = None
    try:
        from scipy import ndimage

        thr = float(np.quantile(roi, 0.08))
        dark = roi <= thr
        dark = ndimage.binary_opening(dark, iterations=1)
        dark = ndimage.binary_closing(dark, iterations=2)
        labeled, n_comp = ndimage.label(dark)
        if n_comp > 0:
            cy, cx = (ry1 - ry0) / 2.0, (rx1 - rx0) / 2.0
            best_score = -1.0
            best_slice = None
            slices = ndimage.find_objects(labeled)
            for idx, sl in enumerate(slices, start=1):
                if sl is None:
                    continue
                comp = labeled[sl] == idx
                area = int(comp.sum())
                if area < max(100, int(0.002 * h * w)) or area > int(0.25 * h * w):
                    continue
                by0, by1 = sl[0].start, sl[0].stop
                bx0, bx1 = sl[1].start, sl[1].stop
                dist = np.hypot(((by0 + by1) / 2.0) - cy, ((bx0 + bx1) / 2.0) - cx)
                score = area / (1.0 + dist * 0.15)
                if score > best_score:
                    best_score = score
                    best_slice = (bx0 + rx0, by0 + ry0, bx1 + rx0, by1 + ry0)
            if best_slice is not None:
                x0, y0, x1, y1 = best_slice
                bw, bh = x1 - x0, y1 - y0
                mx, my = int(round(0.10 * bw)), int(round(0.10 * bh))
                box = (
                    max(0, x0 - mx),
                    max(0, y0 - my),
                    min(w, x1 + mx),
                    min(h, y1 + my),
                )
    except Exception:
        box = None

    if box is None or box[2] <= box[0] or box[3] <= box[1]:
        # Frozen statistical central fallback box
        box = (
            int(round(0.28 * w)),
            int(round(0.28 * h)),
            int(round(0.72 * w)),
            int(round(0.72 * h)),
        )
    validate_prompt(Prompt((box,), "auto"), (h, w))
    return {
        "boxes": [list(box)],
        "strategy_id": "B_adaptive_q08_m10",
        "source": "auto",
    }


def octa_native_status() -> dict[str, Any]:
    base_ckpt = weight_path(MEDSAM_BASE_CHECKPOINT)
    if not base_ckpt.is_file():
        return {"available": False, "reason": "缺少官方 MedSAM 权重", "config_path": None, "checkpoint_sha256": None}
    if importlib.util.find_spec("segment_anything") is None:
        return {"available": False, "reason": "缺少 segment_anything 依赖", "config_path": None, "checkpoint_sha256": None}
    return {
        "available": True,
        "reason": "",
        "config_path": "EXP-FAZ-005 (B_adaptive_q08_m10)",
        "checkpoint_sha256": MEDSAM_BASE_SHA256,
    }


def octa_ft_status() -> dict[str, Any]:
    base_ckpt = weight_path(MEDSAM_BASE_CHECKPOINT)
    ft_ckpt = weight_path(OCTA_FT_CHECKPOINT)
    if not base_ckpt.is_file():
        return {"available": False, "reason": "缺少官方 MedSAM 基础权重", "config_path": None, "checkpoint_sha256": None}
    if not ft_ckpt.is_file():
        return {"available": False, "reason": "缺少 OCTA Joint-LoRA 微调权重", "config_path": None, "checkpoint_sha256": None}
    if importlib.util.find_spec("segment_anything") is None:
        return {"available": False, "reason": "缺少 segment_anything 依赖", "config_path": None, "checkpoint_sha256": None}
    return {
        "available": True,
        "reason": "",
        "config_path": "EXP-FAZ-003-MEDSAM-JOINT",
        "checkpoint_sha256": OCTA_FT_SHA256,
    }


def _verify_sha256(path: Path, expected: str, label: str) -> None:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"{label} SHA256 mismatch: expected {expected[:12]}, got {digest[:12]}")


def _load_native_predictor(device: str):
    if device in _NATIVE_CACHE:
        return _NATIVE_CACHE[device]
    import torch
    from segment_anything import sam_model_registry
    from models.medsam.adapter import MedSAMPredictor

    base_ckpt = weight_path(MEDSAM_BASE_CHECKPOINT)
    _verify_sha256(base_ckpt, MEDSAM_BASE_SHA256, "MedSAM base checkpoint")
    target = torch.device(device)
    model = sam_model_registry["vit_b"]()
    model.load_state_dict(torch.load(base_ckpt, map_location="cpu", weights_only=True), strict=True)
    predictor = MedSAMPredictor(model.eval().to(target), target, threshold=0.8)
    _NATIVE_CACHE[device] = predictor
    return predictor


def _load_joint_lora_model(device: str):
    if device in _JOINT_CACHE:
        return _JOINT_CACHE[device]
    import torch
    from segment_anything import sam_model_registry
    from models.medsam.lora import enable_joint, merge_joint

    base_ckpt = weight_path(MEDSAM_BASE_CHECKPOINT)
    ft_ckpt = weight_path(OCTA_FT_CHECKPOINT)
    _verify_sha256(base_ckpt, MEDSAM_BASE_SHA256, "MedSAM base checkpoint")
    _verify_sha256(ft_ckpt, OCTA_FT_SHA256, "OCTA Joint-LoRA checkpoint")

    model = sam_model_registry["vit_b"]()
    model.load_state_dict(torch.load(base_ckpt, map_location="cpu", weights_only=True), strict=True)
    enable_joint(model, depth=12, rank=8, alpha=16)

    payload = torch.load(ft_ckpt, map_location="cpu", weights_only=False)
    trainable = payload["trainable_state_dict"]
    incompatible = model.load_state_dict(trainable, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"Unexpected keys in OCTA Joint-LoRA checkpoint: {incompatible.unexpected_keys[:5]}")

    merge_joint(model)
    target = torch.device(device)
    model = model.eval().to(target)
    _JOINT_CACHE[device] = (model, target)
    return model, target


def predict_octa_native(image: np.ndarray, prompt: Prompt, device: str) -> np.ndarray:
    """GPU-accelerated native MedSAM inference for OCTA-500 FAZ."""
    validate_image(image)
    shape = image.shape[:2]
    validate_prompt(prompt, shape)
    if not prompt.boxes:
        return np.zeros(shape, dtype=np.uint8)
    predictor = _load_native_predictor(device)

    import torch
    from torch.nn.functional import interpolate
    from models.medsam.adapter import scale_boxes

    target = torch.device(device)
    x = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).unsqueeze(0).to(device=target, dtype=torch.float32)
    x_1024 = interpolate(x, size=(1024, 1024), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 255.0)
    low = x_1024.amin(dim=(1, 2, 3), keepdim=True)
    high = x_1024.amax(dim=(1, 2, 3), keepdim=True)
    tensor = (x_1024 - low) / (high - low).clamp(min=1e-8)

    unique_boxes = tuple(dict.fromkeys(prompt.boxes))
    boxes = torch.as_tensor(scale_boxes(unique_boxes, shape), device=target)

    with torch.inference_mode():
        embedding = predictor.model.image_encoder(tensor)
        dense_pe = predictor.model.prompt_encoder.get_dense_pe()
        union_mask = torch.zeros(shape, dtype=torch.bool, device=target)
        for box in boxes:
            sparse, dense = predictor.model.prompt_encoder(points=None, boxes=box.view(1, 1, 4), masks=None)
            logits, _ = predictor.model.mask_decoder(
                image_embeddings=embedding,
                image_pe=dense_pe,
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=False,
            )
            probability = interpolate(logits.sigmoid(), size=shape, mode="bilinear", align_corners=False)
            union_mask |= probability[0, 0] > predictor.threshold
        mask = union_mask.to(torch.uint8).cpu().numpy()

    validate_mask(mask, shape)
    return mask


def predict_octa_joint_lora(image: np.ndarray, device: str, threshold: float = 0.8) -> np.ndarray:
    """Zero-prompt automatic inference matching EXP-FAZ-003-MEDSAM-JOINT (Dice 0.9739)."""
    validate_image(image)
    orig_h, orig_w = image.shape[:2]
    model, target = _load_joint_lora_model(device)

    import torch
    from segment_anything.utils.transforms import ResizeLongestSide
    from torch.nn.functional import interpolate

    x = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).unsqueeze(0).to(device=target, dtype=torch.float32)
    x_1024 = interpolate(x, size=(1024, 1024), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 255.0)
    low = x_1024.amin(dim=(1, 2, 3), keepdim=True)
    high = x_1024.amax(dim=(1, 2, 3), keepdim=True)
    x_norm = (x_1024 - low) / (high - low).clamp(min=1e-8)

    # Zero-prompt placeholder transformed via ResizeLongestSide(1024), matching EXP-FAZ-003 exactly
    sam_transform = ResizeLongestSide(model.image_encoder.img_size)
    raw_pts = torch.tensor([[[-100.0, -100.0]]], dtype=torch.float32, device=target)
    prompt_coords = sam_transform.apply_coords_torch(raw_pts, (orig_h, orig_w))
    prompt_labels = torch.zeros((1, 1), dtype=torch.float32, device=target)

    with torch.inference_mode():
        embedding = model.image_encoder(x_norm)
        dense_pe = model.prompt_encoder.get_dense_pe()
        sparse, dense = model.prompt_encoder(
            points=(prompt_coords, prompt_labels),
            boxes=None,
            masks=None,
        )
        logits, _ = model.mask_decoder(
            image_embeddings=embedding,
            image_pe=dense_pe,
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )
        # EXP-FAZ-003 post-processing: bilinear resize logits -> sigmoid -> threshold 0.80
        upsampled_logits = interpolate(logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        probs = upsampled_logits.sigmoid()
        mask = (probs[0, 0] > threshold).cpu().numpy().astype(np.uint8)

    validate_mask(mask, (orig_h, orig_w))
    return mask


def octa_benchmark_rows() -> list[dict[str, Any]]:
    """Verified OCTA-500 3M FAZ rows from MEDSAM_FAZ_FINAL_COMPARISON.md & MEDSAM_THREE_DATASETS_PROMPT_COMPARISON.md."""
    pending_models = [
        ("A-EXP-OCTA-1", "A", "otsu"),
        ("A-EXP-OCTA-2", "A", "adaptive_threshold"),
        ("B-EXP-OCTA-1", "B", "unet"),
        ("B-EXP-OCTA-2", "B", "swin_unet"),
    ]
    rows: list[dict[str, Any]] = []
    for exp_id, owner, mid in pending_models:
        rows.append({
            "experiment_id": exp_id,
            "kind": "baseline",
            "owner": owner,
            "model_id": mid,
            "task_id": OCTA_TASK_ID,
            "prompt_protocol": "none",
            "status": "PENDING",
            "result_path": "",
            "all_n_images": "",
            "all_n_patients": "",
            "all_dice": None,
            "all_iou": None,
            "all_precision": None,
            "all_recall": None,
            "all_hd95": None,
            "all_hd95_n_valid": "",
            "all_hd95_coverage": "",
            "gt_positive_n_images": "",
            "gt_positive_n_patients": "",
            "gt_positive_dice": None,
            "gt_positive_iou": None,
            "gt_positive_precision": None,
            "gt_positive_recall": None,
            "gt_positive_hd95": None,
            "gt_positive_hd95_n_valid": "",
            "gt_positive_hd95_coverage": "",
        })
    # Verified MedSAM baseline (adaptive auto-box EXP-FAZ-005)
    rows.append({
        "experiment_id": "EXP-FAZ-005",
        "kind": "baseline",
        "owner": "C",
        "model_id": "medsam",
        "task_id": OCTA_TASK_ID,
        "prompt_protocol": "auto",
        "status": "PASS",
        "result_path": "docs/MEDSAM_THREE_DATASETS_PROMPT_COMPARISON.md",
        "all_n_images": "50",
        "all_n_patients": "50",
        "all_dice": 0.8554,
        "all_iou": 0.7588,
        "all_precision": 0.8970,
        "all_recall": 0.8541,
        "all_hd95": 13.30,
        "all_hd95_n_valid": "50",
        "all_hd95_coverage": "1.0",
        "gt_positive_n_images": "50",
        "gt_positive_n_patients": "50",
        "gt_positive_dice": 0.8554,
        "gt_positive_iou": 0.7588,
        "gt_positive_precision": 0.8970,
        "gt_positive_recall": 0.8541,
        "gt_positive_hd95": 13.30,
        "gt_positive_hd95_n_valid": "50",
        "gt_positive_hd95_coverage": "1.0",
    })
    # Verified MedSAM + Joint LoRA (EXP-FAZ-003-MEDSAM-JOINT)
    rows.append({
        "experiment_id": "EXP-FAZ-003",
        "kind": "extension",
        "owner": "C",
        "model_id": "medsam_ft",
        "task_id": OCTA_TASK_ID,
        "prompt_protocol": "auto",
        "status": "PASS",
        "result_path": "docs/MEDSAM_FAZ_FINAL_COMPARISON.md",
        "all_n_images": "50",
        "all_n_patients": "50",
        "all_dice": 0.9739,
        "all_iou": 0.9500,
        "all_precision": 0.9786,
        "all_recall": 0.9695,
        "all_hd95": 4.31,
        "all_hd95_n_valid": "50",
        "all_hd95_coverage": "1.0",
        "gt_positive_n_images": "50",
        "gt_positive_n_patients": "50",
        "gt_positive_dice": 0.9739,
        "gt_positive_iou": 0.9500,
        "gt_positive_precision": 0.9786,
        "gt_positive_recall": 0.9695,
        "gt_positive_hd95": 4.31,
        "gt_positive_hd95_n_valid": "50",
        "gt_positive_hd95_coverage": "1.0",
    })
    # Verified MedSAM + LoRA r=4 (EXP-FAZ-002)
    rows.append({
        "experiment_id": "EXP-FAZ-002",
        "kind": "extension",
        "owner": "C",
        "model_id": "medsam_ft",
        "task_id": OCTA_TASK_ID,
        "prompt_protocol": "auto",
        "status": "PASS",
        "result_path": "docs/MEDSAM_FAZ_FINAL_COMPARISON.md",
        "all_n_images": "50",
        "all_n_patients": "50",
        "all_dice": 0.9519,
        "all_iou": 0.9094,
        "all_precision": 0.9633,
        "all_recall": 0.9420,
        "all_hd95": 6.88,
        "all_hd95_n_valid": "50",
        "all_hd95_coverage": "1.0",
        "gt_positive_n_images": "50",
        "gt_positive_n_patients": "50",
        "gt_positive_dice": 0.9519,
        "gt_positive_iou": 0.9094,
        "gt_positive_precision": 0.9633,
        "gt_positive_recall": 0.9420,
        "gt_positive_hd95": 6.88,
        "gt_positive_hd95_n_valid": "50",
        "gt_positive_hd95_coverage": "1.0",
    })
    # Verified MedSAM Oracle box reference (EXP-FAZ-006)
    rows.append({
        "experiment_id": "EXP-FAZ-006",
        "kind": "extension",
        "owner": "C",
        "model_id": "medsam",
        "task_id": OCTA_TASK_ID,
        "prompt_protocol": "oracle",
        "status": "PASS",
        "result_path": "docs/MEDSAM_THREE_DATASETS_PROMPT_COMPARISON.md",
        "all_n_images": "50",
        "all_n_patients": "50",
        "all_dice": 0.9007,
        "all_iou": 0.8218,
        "all_precision": 0.9429,
        "all_recall": 0.8672,
        "all_hd95": 8.70,
        "all_hd95_n_valid": "50",
        "all_hd95_coverage": "1.0",
        "gt_positive_n_images": "50",
        "gt_positive_n_patients": "50",
        "gt_positive_dice": 0.9007,
        "gt_positive_iou": 0.8218,
        "gt_positive_precision": 0.9429,
        "gt_positive_recall": 0.8672,
        "gt_positive_hd95": 8.70,
        "gt_positive_hd95_n_valid": "50",
        "gt_positive_hd95_coverage": "1.0",
    })
    return rows
