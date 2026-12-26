"""Service layer bridging FastAPI routes with shared/ and models/."""

import csv
import importlib.util
import io
import json
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image

from shared.contracts import MODEL_IDS, Prompt, TASK_IDS, validate_image, validate_mask, validate_prompt
from shared.dataset import load_sample, read_samples
from shared.metrics import evaluate
from shared.paths import ROOT, data_root, task_root, weight_path
from shared.registry import settings as model_settings
from web.app import auto_prompt as web_auto_prompt
from web.app import decode, infer, png_uri
from web.backend import member_b_service, octa500, segmote_service, traditional_service

WEB_TASK_IDS: tuple[str, ...] = ("chase_db1", "duke_dme", octa500.OCTA_TASK_ID, "ultrasound")

DATASET_INFO: dict[str, dict[str, Any]] = {
    "chase_db1": {
        "id": "chase_db1",
        "name": "CHASE_DB1",
        "subtitle": "视网膜微血管分割",
        "modality": "Color Fundus Photography",
        "target": "第一观察者标注的细小视网膜血管",
        "audit_status": "PASS",
        "license": "CC BY 4.0 · Kingston University",
        "notes": "左右眼同属同一病例，按受试者严格划分避免跨眼泄漏。",
    },
    "duke_dme": {
        "id": "duke_dme",
        "name": "Duke DME",
        "subtitle": "OCT 视网膜积液分割",
        "modality": "Spectral-Domain OCT",
        "target": "第一医师人工标注的视网膜积液区域",
        "audit_status": "PASS",
        "license": "Research & Education · Duke University",
        "notes": "仅采用 110 张完整人工标注切片，未标注切片与未知像素不转为空掩膜。",
    },
    octa500.OCTA_TASK_ID: {
        "id": octa500.OCTA_TASK_ID,
        "name": "OCTA-500 3M FAZ",
        "subtitle": "OCTA 中心凹无血管区分割",
        "modality": "3mm×3mm OCTA En-face Projection",
        "target": "中心凹无血管区 (FAZ) 精细边界，三通道 [OPL_BM, ILM_OPL, FULL]",
        "audit_status": "PASS",
        "license": "Public Research · OCTA-500 3M (200 Cases)",
        "notes": "官方 140/10/50 冻结划分（10301–10500），800 张 304×304 BMP 逐文件 SHA256 核验通过。",
    },
    "ultrasound": {
        "id": "ultrasound",
        "name": "Ultrasound Nerve",
        "subtitle": "超声臂丛神经分割",
        "modality": "B-Mode Ultrasound",
        "target": "臂丛神经标注区域（含阴性切片）",
        "audit_status": "CONDITIONAL PASS",
        "license": "Course-Only Conditional · Kaggle",
        "notes": "剔除 69 张掩膜冲突重复与 8 张同标注冗余，保留 5,558 对按受试者分组。",
    },
}

MODEL_INFO: dict[str, dict[str, Any]] = {
    "otsu": {
        "id": "otsu",
        "name": "Otsu · 原版",
        "category": "传统阈值",
        "owner": "成员 A",
        "prompt_required": False,
        "summary": "基于灰度直方图类间方差最大化的全局自动阈值分割，无需训练权重。",
    },
    "adaptive_threshold": {
        "id": "adaptive_threshold",
        "name": "自适应阈值 · 原版",
        "category": "传统阈值",
        "owner": "成员 A",
        "prompt_required": False,
        "summary": "基于局部邻域统计的自适应阈值分割，适合光照不均的眼底与超声图像。",
    },
    "unet": member_b_service.MODEL_META["unet"],
    "swin_unet": {
        "id": "swin_unet",
        "name": "Swin-Unet",
        "category": "视觉 Transformer",
        "owner": "成员 B",
        "prompt_required": False,
        "summary": "基于层次化移位窗口自注意力的 U 型网络，可采用官方预训练初始化。",
    },
    "medsam": {
        "id": "medsam",
        "name": "MedSAM",
        "category": "医学基础模型",
        "owner": "成员 C",
        "prompt_required": True,
        "summary": "基于 ViT-B 的医学图像通用分割基础模型，支持边界框手动或自动提示推理。",
    },
}

_RECENT_RUNS: OrderedDict[str, dict[str, Any]] = OrderedDict()
_MAX_RUNS = 40


def _store_run(record: dict[str, Any]) -> str:
    run_id = uuid.uuid4().hex[:10]
    record["run_id"] = run_id
    record["timestamp"] = datetime.now(timezone.utc).isoformat()
    _RECENT_RUNS[run_id] = record
    while len(_RECENT_RUNS) > _MAX_RUNS:
        _RECENT_RUNS.popitem(last=False)
    return run_id


def get_run(run_id: str) -> dict[str, Any] | None:
    return _RECENT_RUNS.get(run_id)


def list_recent_runs() -> list[dict[str, Any]]:
    items = []
    for run in reversed(_RECENT_RUNS.values()):
        items.append({k: v for k, v in run.items() if k not in {"mask_png", "gt_png"}})
    return items


def get_health(device: str, allow_mock: bool) -> dict[str, Any]:
    gpu_name = None
    cuda_available = False
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return {
        "status": "ok",
        "device": device,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "allow_mock": allow_mock,
    }


def _release_stats(task_id: str) -> dict[str, Any]:
    if task_id == octa500.OCTA_TASK_ID:
        return octa500.octa_dataset_stats()
    rel_dir = ROOT / "datasets" / "releases" / task_id
    meta_path = rel_dir / "dataset_meta.json"
    splits_path = rel_dir / "splits.csv"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    splits: dict[str, dict[str, Any]] = {}
    resolutions: set[str] = set()
    total_images = 0
    total_pos = 0
    patients_all: set[str] = set()
    if splits_path.is_file():
        with splits_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                sp = row["split"]
                bucket = splits.setdefault(sp, {"images": 0, "positive": 0, "patients": set()})
                bucket["images"] += 1
                total_images += 1
                if row.get("has_foreground") == "1":
                    bucket["positive"] += 1
                    total_pos += 1
                bucket["patients"].add(row["patient_id"])
                patients_all.add(row["patient_id"])
                if row.get("width") and row.get("height"):
                    resolutions.add(f"{row['width']}×{row['height']}")
    formatted_splits = {
        k: {"images": v["images"], "positive": v["positive"], "patients": len(v["patients"])}
        for k, v in splits.items()
    }
    local_available = False
    try:
        ds = task_root(data_root(), task_id)
        local_available = (ds / "splits.csv").is_file() and (ds / "images").is_dir()
    except OSError:
        pass
    return {
        "dataset_version": meta.get("dataset_version", f"{task_id}_v1"),
        "total_images": total_images,
        "total_patients": len(patients_all),
        "positive_images": total_pos,
        "negative_images": total_images - total_pos,
        "resolutions": sorted(resolutions)[:5],
        "splits": formatted_splits,
        "local_available": local_available,
    }


def get_datasets() -> list[dict[str, Any]]:
    return [{**DATASET_INFO[tid], **_release_stats(tid)} for tid in WEB_TASK_IDS]


def get_dataset_samples(task_id: str, split: str = "test", offset: int = 0, limit: int = 24) -> dict[str, Any]:
    if task_id == octa500.OCTA_TASK_ID:
        return octa500.list_octa_samples(split=split, offset=offset, limit=limit)
    if task_id not in TASK_IDS:
        raise ValueError(f"Unsupported task: {task_id}")
    ds = task_root(data_root(), task_id)
    if not (ds / "splits.csv").is_file():
        return {"available": False, "total": 0, "samples": []}
    rows = read_samples(ds, split)
    page = rows[offset: offset + limit]
    return {
        "available": True,
        "task_id": task_id,
        "split": split,
        "total": len(rows),
        "samples": [
            {
                "sample_id": r["sample_id"],
                "patient_id": r["patient_id"],
                "split": r["split"],
                "has_foreground": r.get("has_foreground") == "1",
                "width": int(r["width"]),
                "height": int(r["height"]),
            }
            for r in page
        ],
    }


def load_dataset_sample(task_id: str, sample_id: str, split: str = "test") -> dict[str, Any]:
    if task_id == octa500.OCTA_TASK_ID:
        image, mask, real_split = octa500.load_octa_arrays(sample_id)
        image_uri = png_uri(image)
        gt_uri = png_uri((mask * 255).astype(np.uint8))
        fg_pixels = int(mask.sum())
        total_pixels = int(mask.shape[0] * mask.shape[1])
        return {
            "task_id": task_id,
            "sample_id": sample_id,
            "patient_id": sample_id,
            "split": real_split,
            "has_foreground": fg_pixels > 0,
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "gt_pixels": fg_pixels,
            "gt_ratio": fg_pixels / total_pixels if total_pixels else 0.0,
            "image_png": image_uri,
            "image_b64": image_uri.split(",", 1)[1],
            "gt_png": gt_uri,
            "gt_b64": gt_uri.split(",", 1)[1],
        }
    if task_id not in TASK_IDS:
        raise ValueError(f"Unsupported task: {task_id}")
    ds = task_root(data_root(), task_id)
    rows = read_samples(ds, split)
    match = next((r for r in rows if r["sample_id"] == sample_id), None)
    if match is None:
        # Fallback search across all splits
        for sp in ("test", "val", "train"):
            if sp == split:
                continue
            cand = next((r for r in read_samples(ds, sp) if r["sample_id"] == sample_id), None)
            if cand is not None:
                match = cand
                break
    if match is None:
        raise ValueError(f"Sample not found: {sample_id}")
    image, mask = load_sample(ds, match)
    image_uri = png_uri(image)
    gt_uri = png_uri((mask * 255).astype(np.uint8))
    fg_pixels = int(mask.sum())
    total_pixels = int(mask.shape[0] * mask.shape[1])
    return {
        "task_id": task_id,
        "sample_id": sample_id,
        "patient_id": match["patient_id"],
        "split": match["split"],
        "has_foreground": match.get("has_foreground") == "1",
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "gt_pixels": fg_pixels,
        "gt_ratio": fg_pixels / total_pixels if total_pixels else 0.0,
        "image_png": image_uri,
        "image_b64": image_uri.split(",", 1)[1],
        "gt_png": gt_uri,
        "gt_b64": gt_uri.split(",", 1)[1],
    }


@lru_cache(maxsize=512)
def get_sample_thumbnail(task_id: str, sample_id: str, split: str = "test") -> bytes:
    if task_id == octa500.OCTA_TASK_ID:
        image, _, _ = octa500.load_octa_arrays(sample_id)
        pil = Image.fromarray(image)
        pil.thumbnail((128, 128), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=86)
        return buf.getvalue()
    if task_id not in TASK_IDS:
        raise ValueError(f"Unsupported task: {task_id}")
    ds = task_root(data_root(), task_id)
    rows = read_samples(ds, split)
    match = next((r for r in rows if r["sample_id"] == sample_id), None)
    if match is None:
        for sp in ("test", "val", "train"):
            if sp == split:
                continue
            cand = next((r for r in read_samples(ds, sp) if r["sample_id"] == sample_id), None)
            if cand is not None:
                match = cand
                break
    if match is None:
        raise ValueError(f"Sample not found: {sample_id}")
    image, _ = load_sample(ds, match)
    pil = Image.fromarray(image)
    pil.thumbnail((128, 128), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=86)
    return buf.getvalue()


FT_CONFIGS: dict[str, Path] = {
    "chase_db1": ROOT / "results" / "member_c" / "C-EXP-007" / "config.json",
    "duke_dme": ROOT / "results" / "member_c" / "C-EXP-008" / "config.json",
    "ultrasound": ROOT / "results" / "member_c" / "C-EXP-009" / "config.json",
}
_FT_CACHE: dict[tuple[str, str, str], Any] = {}
_NATIVE_CACHE: dict[tuple[str, str, str], Any] = {}
_ACTIVE_GPU_MODELS: OrderedDict[str, Any] = OrderedDict()
_MAX_GPU_MODELS = 2


def _activate_on_device(slot_key: str, model: Any, device: str) -> None:
    """Keep at most _MAX_GPU_MODELS on CUDA; offload older models to CPU RAM (instant reload)."""
    import torch

    target = torch.device(device)
    if target.type != "cuda":
        return
    if slot_key in _ACTIVE_GPU_MODELS:
        _ACTIVE_GPU_MODELS.move_to_end(slot_key)
    else:
        while len(_ACTIVE_GPU_MODELS) >= _MAX_GPU_MODELS:
            _, old_model = _ACTIVE_GPU_MODELS.popitem(last=False)
            old_model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _ACTIVE_GPU_MODELS[slot_key] = model
    if next(model.parameters()).device != target:
        model.to(target)


def _predict_medsam_fast(predictor: Any, image: np.ndarray, prompt: Prompt, device: str) -> np.ndarray:
    """GPU-accelerated MedSAM inference for Web UI (replaces slow CPU skimage.resize with GPU bicubic)."""
    validate_image(image)
    shape = image.shape[:2]
    validate_prompt(prompt, shape)
    if not prompt.boxes:
        return np.zeros(shape, dtype=np.uint8)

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


def _ft_status(task_id: str) -> dict[str, Any]:
    sm = segmote_service.segmote_status(task_id)
    if sm["available"]:
        return sm
    if task_id == octa500.OCTA_TASK_ID:
        return octa500.octa_ft_status()
    cfg_path = FT_CONFIGS.get(task_id)
    if not cfg_path or not cfg_path.is_file():
        return {"available": False, "reason": "当前任务未微调", "config_path": None, "checkpoint_sha256": None}
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ckpt = weight_path(cfg["checkpoint_path"])
    if not ckpt.is_file():
        return {"available": False, "reason": "本地微调权重缺失", "config_path": None, "checkpoint_sha256": None}
    if importlib.util.find_spec("segment_anything") is None:
        return {"available": False, "reason": "缺少 segment_anything 依赖", "config_path": None, "checkpoint_sha256": None}
    return {
        "available": True,
        "reason": "",
        "config_path": str(cfg_path.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": cfg["checkpoint_sha256"],
    }


def run_auto_prompt(task_id: str, encoded_image: str) -> dict[str, Any]:
    if task_id == octa500.OCTA_TASK_ID:
        image = decode(encoded_image)
        return octa500.octa_auto_prompt(image)
    return web_auto_prompt(task_id, encoded_image)


def _infer_octa(payload: dict[str, Any], device: str) -> dict[str, Any]:
    model_id = payload["model"]
    image = decode(payload["image"])
    validate_image(image)
    gt = decode(payload["gt"], is_mask=True) if payload.get("gt") else None
    if gt is not None:
        if gt.shape != image.shape[:2]:
            raise ValueError("真实标注的尺寸与原图不一致")
        validate_mask(gt, image.shape[:2])

    boxes = tuple(tuple(box) for box in payload.get("boxes", ()))
    prompt_source = payload.get("prompt_source", "manual")
    if prompt_source not in {"manual", "auto"}:
        prompt_source = "manual"

    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize(device)
    start = time.perf_counter()

    if model_id == "medsam_ft":
        st = octa500.octa_ft_status()
        if not st["available"]:
            raise ValueError(st["reason"])
        prediction = octa500.predict_octa_joint_lora(image, device=device, threshold=0.8)
        ckpt_sha = octa500.OCTA_FT_SHA256
        out_source = "auto"
        out_boxes: tuple[tuple[int, int, int, int], ...] = ()
    elif model_id == "medsam":
        st = octa500.octa_native_status()
        if not st["available"]:
            raise ValueError(st["reason"])
        if not boxes:
            ap = octa500.octa_auto_prompt(image)
            boxes = tuple(tuple(b) for b in ap["boxes"])
            prompt_source = "auto"
        prompt = Prompt(boxes, prompt_source)
        validate_prompt(prompt, image.shape[:2])
        prediction = octa500.predict_octa_native(image, prompt=prompt, device=device)
        ckpt_sha = octa500.MEDSAM_BASE_SHA256
        out_source = prompt.source
        out_boxes = boxes
    else:
        raise ValueError(f"OCTA-500 FAZ 暂未接入模型: {model_id}")

    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000
    validate_mask(prediction, image.shape[:2])
    return {
        "mask_png": png_uri(prediction * 255),
        "gt_png": png_uri(gt * 255) if gt is not None else None,
        "metrics": evaluate(prediction, gt) if gt is not None else None,
        "task_id": octa500.OCTA_TASK_ID,
        "model_id": model_id,
        "config_sha256": None,
        "checkpoint_sha256": ckpt_sha,
        "prompt_source": out_source,
        "boxes": out_boxes,
        "inference_ms": elapsed_ms,
        "device": device,
        "mock": False,
    }


def _infer_medsam_ft(payload: dict[str, Any], device: str) -> dict[str, Any]:
    task_id = payload["task"]
    if segmote_service.segmote_status(task_id)["available"]:
        image = decode(payload["image"])
        validate_image(image)
        gt = decode(payload["gt"], is_mask=True) if payload.get("gt") else None
        if gt is not None:
            if gt.shape != image.shape[:2]:
                raise ValueError("真实标注的尺寸与原图不一致")
            validate_mask(gt, image.shape[:2])

        if device.startswith("cuda"):
            import torch

            torch.cuda.synchronize(device)
        start = time.perf_counter()
        prediction, ckpt_sha = segmote_service.predict_segmote(image, task_id=task_id, device=device)
        if device.startswith("cuda"):
            import torch

            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - start) * 1000
        validate_mask(prediction, image.shape[:2])
        return {
            "mask_png": png_uri(prediction * 255),
            "gt_png": png_uri(gt * 255) if gt is not None else None,
            "metrics": evaluate(prediction, gt) if gt is not None else None,
            "task_id": task_id,
            "model_id": "medsam_ft",
            "config_sha256": None,
            "checkpoint_sha256": ckpt_sha,
            "prompt_source": "auto",
            "boxes": (),
            "inference_ms": elapsed_ms,
            "device": device,
            "mock": False,
        }
    if task_id == octa500.OCTA_TASK_ID:
        return _infer_octa(payload, device)
    st = _ft_status(task_id)
    if not st["available"]:
        raise ValueError(st["reason"])
    cfg_path = FT_CONFIGS[task_id]
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ckpt = weight_path(cfg["checkpoint_path"])

    image = decode(payload["image"])
    validate_image(image)
    gt = decode(payload["gt"], is_mask=True) if payload.get("gt") else None
    if gt is not None:
        if gt.shape != image.shape[:2]:
            raise ValueError("真实标注的尺寸与原图不一致")
        validate_mask(gt, image.shape[:2])

    boxes = tuple(tuple(box) for box in payload.get("boxes", ()))
    prompt_source = payload.get("prompt_source", "manual")
    if prompt_source not in {"manual", "auto"}:
        prompt_source = "manual"
    prompt = Prompt(boxes, prompt_source)
    validate_prompt(prompt, image.shape[:2])

    key = (task_id, device, cfg["checkpoint_sha256"])
    predictor = _FT_CACHE.get(key)
    if predictor is None:
        from models.medsam.adapter import load_model

        predictor = load_model(task_id=task_id, device=device, checkpoint_path=ckpt, config_path=cfg_path)
        _FT_CACHE[key] = predictor
    _activate_on_device(f"ft:{task_id}:{cfg['checkpoint_sha256']}", predictor.model, device)

    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize(device)
    start = time.perf_counter()
    prediction = _predict_medsam_fast(predictor, image, prompt, device)
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000
    validate_mask(prediction, image.shape[:2])
    return {
        "mask_png": png_uri(prediction * 255),
        "gt_png": png_uri(gt * 255) if gt is not None else None,
        "metrics": evaluate(prediction, gt) if gt is not None else None,
        "task_id": task_id,
        "model_id": "medsam_ft",
        "config_sha256": None,
        "checkpoint_sha256": cfg["checkpoint_sha256"],
        "prompt_source": prompt.source,
        "boxes": boxes,
        "inference_ms": elapsed_ms,
        "device": device,
        "mock": False,
    }


def get_models(allow_mock: bool) -> list[dict[str, Any]]:
    models_out = []
    for mid in MODEL_IDS:
        if mid == "swin_unet":
            # Member B replaced Swin-Unet with SegFormer-B2 (delivered via member_b_service).
            continue
        tasks_status = {}
        for tid in WEB_TASK_IDS:
            if tid == octa500.OCTA_TASK_ID:
                if mid == "medsam":
                    tasks_status[tid] = octa500.octa_native_status()
                elif mid == "unet":
                    tasks_status[tid] = member_b_service.status("unet", tid)
                elif mid in traditional_service.FAZ_WEB_METHODS:
                    tasks_status[tid] = traditional_service.faz_status(mid)
                else:
                    tasks_status[tid] = {
                        "available": False,
                        "reason": "待队友交付",
                        "config_path": None,
                        "checkpoint_sha256": None,
                    }
                continue
            if mid == "unet" and member_b_service.handles("unet", tid):
                tasks_status[tid] = member_b_service.status("unet", tid)
                continue
            reason = ""
            cfg_path = None
            ckpt_sha = None
            try:
                path, _, weight_hash, _ = model_settings(mid, tid)
                cfg_path = str(path.relative_to(ROOT)).replace("\\", "/")
                ckpt_sha = weight_hash
                if mid == "medsam" and importlib.util.find_spec("segment_anything") is None:
                    reason = "缺少 segment_anything 依赖"
            except (OSError, KeyError, ValueError, TypeError) as err:
                reason = str(err)
            tasks_status[tid] = {
                "available": not reason,
                "reason": reason,
                "config_path": cfg_path,
                "checkpoint_sha256": ckpt_sha,
            }
        models_out.append({**MODEL_INFO[mid], "tasks": tasks_status, "web_visible": True})
        if mid == "unet":
            models_out.extend(member_b_service.catalog(WEB_TASK_IDS))
    models_out.extend(traditional_service.catalog(WEB_TASK_IDS))
    models_out.append({
        "id": "medsam_ft",
        "name": "MedSAM (Joint-LoRA + SegMoTE)",
        "category": "Joint-LoRA + SegMoTE",
        "owner": "成员 C",
        "prompt_required": False,
        "summary": "冻结官方 MedSAM ViT-B 底座，融合 12 层 Joint-LoRA 与 CVPR 2026 SegMoTE（PPT 无提示 + MoTE 专家路由 + 早期 ViT 融合），实现 ~62 ms 全自动无框推理。",
        "tasks": {tid: _ft_status(tid) for tid in WEB_TASK_IDS},
    })
    if allow_mock:
        models_out.append({
            "id": "mock",
            "name": "开发 Mock",
            "category": "联调占位",
            "owner": "公共",
            "prompt_required": False,
            "summary": "用于无权重或未交付模型时的前后端联调测试，不计入正式实验。",
            "tasks": {
                tid: {"available": True, "reason": "模拟输出", "config_path": None, "checkpoint_sha256": None}
                for tid in WEB_TASK_IDS
            },
        })
    return models_out


def compute_pixel_stats(mask_uri: str, gt_uri: str | None) -> dict[str, Any]:
    pred = decode(mask_uri.split(",", 1)[1], is_mask=True)
    total = int(pred.size)
    pred_px = int(pred.sum())
    stats: dict[str, Any] = {
        "total_pixels": total,
        "pred_pixels": pred_px,
        "pred_ratio": pred_px / total if total else 0.0,
    }
    if gt_uri:
        gt = decode(gt_uri.split(",", 1)[1], is_mask=True)
        tp = int(np.logical_and(pred == 1, gt == 1).sum())
        fp = int(np.logical_and(pred == 1, gt == 0).sum())
        fn = int(np.logical_and(pred == 0, gt == 1).sum())
        stats.update({
            "gt_pixels": int(gt.sum()),
            "gt_ratio": int(gt.sum()) / total if total else 0.0,
            "tp_pixels": tp,
            "fp_pixels": fp,
            "fn_pixels": fn,
        })
    return stats


def _infer_medsam_native_fast(payload: dict[str, Any], device: str) -> dict[str, Any]:
    task_id = payload["task"]
    path, ckpt, weight_hash, config_hash = model_settings("medsam", task_id)
    image = decode(payload["image"])
    validate_image(image)
    gt = decode(payload["gt"], is_mask=True) if payload.get("gt") else None
    if gt is not None:
        if gt.shape != image.shape[:2]:
            raise ValueError("真实标注的尺寸与原图不一致")
        validate_mask(gt, image.shape[:2])

    boxes = tuple(tuple(box) for box in payload.get("boxes", ()))
    prompt_source = payload.get("prompt_source", "manual")
    if prompt_source not in {"manual", "auto"}:
        prompt_source = "manual"
    prompt = Prompt(boxes, prompt_source)
    validate_prompt(prompt, image.shape[:2])

    key = (task_id, device, weight_hash)
    predictor = _NATIVE_CACHE.get(key)
    if predictor is None:
        from models.medsam.adapter import load_model

        predictor = load_model(task_id=task_id, device=device, checkpoint_path=ckpt, config_path=path)
        _NATIVE_CACHE[key] = predictor
    _activate_on_device(f"native:{weight_hash}", predictor.model, device)

    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize(device)
    start = time.perf_counter()
    prediction = _predict_medsam_fast(predictor, image, prompt, device)
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000
    validate_mask(prediction, image.shape[:2])
    return {
        "mask_png": png_uri(prediction * 255),
        "gt_png": png_uri(gt * 255) if gt is not None else None,
        "metrics": evaluate(prediction, gt) if gt is not None else None,
        "task_id": task_id,
        "model_id": "medsam",
        "config_sha256": config_hash,
        "checkpoint_sha256": weight_hash,
        "prompt_source": prompt.source,
        "boxes": boxes,
        "inference_ms": elapsed_ms,
        "device": device,
        "mock": False,
    }


def run_segment(payload: dict[str, Any], device: str, allow_mock: bool) -> dict[str, Any]:
    if traditional_service.handles(payload.get("model"), payload.get("task")):
        result = traditional_service.infer_variant(payload)
    elif member_b_service.handles(payload.get("model"), payload.get("task")):
        result = member_b_service.infer_model(payload, device, activate_gpu=_activate_on_device)
    elif payload.get("model") == "medsam_ft":
        result = _infer_medsam_ft(payload, device)
    elif payload.get("task") == octa500.OCTA_TASK_ID and payload.get("model") != "mock":
        result = _infer_octa(payload, device)
    elif payload.get("model") == "medsam":
        result = _infer_medsam_native_fast(payload, device)
    else:
        result = infer(payload, device, allow_mock)
    result["stats"] = compute_pixel_stats(result["mask_png"], result.get("gt_png"))
    _store_run(result)
    return result


def run_compare(payload: dict[str, Any], device: str, allow_mock: bool) -> dict[str, Any]:
    task_id = payload["task"]
    image_b64 = payload["image"]
    gt_b64 = payload.get("gt")
    boxes = payload.get("boxes", [])
    prompt_source = payload.get("prompt_source", "manual")
    models_catalog = get_models(allow_mock)
    requested = payload.get("models")
    results = []
    for m in models_catalog:
        mid = m["id"]
        if requested and mid not in requested:
            continue
        if not requested and not m.get("web_visible", True):
            continue
        tinfo = m["tasks"].get(task_id, {})
        if not tinfo.get("available"):
            results.append({
                "model_id": mid,
                "model_name": m["name"],
                "available": False,
                "error": tinfo.get("reason", "模型未就绪"),
            })
            continue
        run_boxes = []
        run_source = "none"
        if mid in {"medsam", "medsam_ft"}:
            if boxes:
                run_boxes = boxes
                run_source = prompt_source
            else:
                ap = run_auto_prompt(task_id, image_b64)
                run_boxes = ap["boxes"]
                run_source = "auto"
        try:
            req_payload = {
                "task": task_id,
                "model": mid,
                "image": image_b64,
                "gt": gt_b64,
                "boxes": run_boxes,
                "prompt_source": run_source,
            }
            if traditional_service.handles(mid, task_id):
                res = traditional_service.infer_variant(req_payload)
            elif member_b_service.handles(mid, task_id):
                res = member_b_service.infer_model(req_payload, device, activate_gpu=_activate_on_device)
            elif mid == "medsam_ft":
                res = _infer_medsam_ft(req_payload, device)
            elif task_id == octa500.OCTA_TASK_ID and mid != "mock":
                res = _infer_octa(req_payload, device)
            elif mid == "medsam":
                res = _infer_medsam_native_fast(req_payload, device)
            else:
                res = infer(req_payload, device, allow_mock)
            res["model_name"] = m["name"]
            res["available"] = True
            res["stats"] = compute_pixel_stats(res["mask_png"], res.get("gt_png"))
            results.append(res)
        except Exception as err:
            results.append({
                "model_id": mid,
                "model_name": m["name"],
                "available": True,
                "error": str(err),
            })
    return {"task_id": task_id, "results": results}


def get_benchmarks() -> dict[str, Any]:
    summary_path = ROOT / "results" / "benchmark_summary.csv"
    registry_path = ROOT / "results" / "experiment_registry.csv"
    rows: list[dict[str, Any]] = []
    if summary_path.is_file():
        with summary_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row.get("model_id") == "swin_unet" and row.get("status") == "PENDING":
                    continue
                parsed = dict(row)
                for num_key in (
                    "all_dice", "all_iou", "all_precision", "all_recall", "all_hd95",
                    "gt_positive_dice", "gt_positive_iou", "gt_positive_precision",
                    "gt_positive_recall", "gt_positive_hd95",
                ):
                    val = parsed.get(num_key, "")
                    parsed[num_key] = float(val) if val not in ("", None) else None
                rows.append(parsed)
    rows.extend(octa500.octa_benchmark_rows())
    rows.extend(segmote_service.segmote_benchmark_rows())
    rows.extend(traditional_service.faz_benchmark_rows())
    existing_ids = {r["experiment_id"] for r in rows}
    rows.extend(member_b_service.benchmark_rows(existing_ids))
    registry_rows = []
    if registry_path.is_file():
        with registry_path.open(newline="", encoding="utf-8") as stream:
            registry_rows = list(csv.DictReader(stream))
    passed = sum(1 for r in rows if r.get("status") == "PASS")
    return {
        "total_planned": len(rows),
        "completed": passed,
        "pending": len(rows) - passed,
        "rows": rows,
        "registry": registry_rows,
        "medsam_ablation": segmote_service.medsam_ablation_payload(),
    }
