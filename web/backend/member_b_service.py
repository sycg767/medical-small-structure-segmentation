"""Web inference and benchmark service for Member B's four delivered neural models."""

from __future__ import annotations

import csv
import hashlib
import importlib
import importlib.util
import json
import os
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from shared.contracts import SPEC_VERSION, validate_image, validate_mask
from shared.metrics import evaluate
from shared.paths import ROOT
from web.app import decode, png_uri

HANDOFF_ENV = "MEDSEG_B_HANDOFF_ROOT"
DEFAULT_HANDOFF_ROOT = ROOT / "outputs" / "member_b_delivery" / "B-handoff"

MEMBER_B_MODELS: tuple[str, ...] = ("unet", "nnunet", "unetplusplus", "segformer_b2")
EXTRA_MEMBER_B_MODELS: tuple[str, ...] = ("nnunet", "unetplusplus", "segformer_b2")

WEB_TO_B_TASK: dict[str, str] = {
    "chase_db1": "chase_db1",
    "duke_dme": "duke_dme",
    "ultrasound": "ultrasound",
    "octa500_faz": "octa500_3m_faz",
}
B_TO_WEB_TASK: dict[str, str] = {v: k for k, v in WEB_TO_B_TASK.items()}

MODEL_META: dict[str, dict[str, Any]] = {
    "unet": {
        "id": "unet",
        "name": "U-Net",
        "category": "经典 CNN 基线",
        "owner": "成员 B",
        "prompt_required": False,
        "summary": "随机初始化的经典编码器-解码器卷积网络，采用 224×224 Hann 窗滑窗融合，全自动无提示推理。",
    },
    "nnunet": {
        "id": "nnunet",
        "name": "nnU-Net 2D",
        "category": "自适应 CNN 主模型",
        "owner": "成员 B",
        "prompt_required": False,
        "summary": "成员 B 主推自适应 2D nnU-Net（四任务平均 Dice 0.7228，FAZ 0.9800），原生分辨率高斯滑窗全自动推理。",
    },
    "unetplusplus": {
        "id": "unetplusplus",
        "name": "U-Net++",
        "category": "深监督改进",
        "owner": "成员 B",
        "prompt_required": False,
        "summary": "密集跳跃连接 U-Net++；超声任务集成深监督、阴性加权、困难负样本挖掘与面积过滤（B-EXP-032），全自动推理。",
    },
    "segformer_b2": {
        "id": "segformer_b2",
        "name": "SegFormer-B2",
        "category": "视觉 Transformer",
        "owner": "成员 B",
        "prompt_required": False,
        "summary": "基于 MiT-B2 层次化编码器与全 MLP 解码头的视觉 Transformer 分割网络（替代原计划 Swin-Unet），全自动推理。",
    },
}

_REQUIRED_DEPS: dict[str, tuple[tuple[str, str], ...]] = {
    "unet": (("torch", "PyTorch"),),
    "unetplusplus": (("torch", "PyTorch"),),
    "segformer_b2": (("torch", "PyTorch"), ("transformers", "transformers")),
    "nnunet": (
        ("torch", "PyTorch"),
        ("nnunetv2", "nnunetv2"),
        ("acvl_utils", "acvl-utils"),
        ("dynamic_network_architectures", "dynamic-network-architectures"),
        ("batchgenerators", "batchgenerators"),
        ("batchgeneratorsv2", "batchgeneratorsv2"),
    ),
}

_PREDICTOR_CACHE: OrderedDict[tuple[str, str, str, str, tuple[int, int]], tuple[Any, str, str]] = OrderedDict()
_MAX_CACHED_PREDICTORS = 6


def handoff_root() -> Path:
    override = os.environ.get(HANDOFF_ENV)
    if override:
        p = Path(override).expanduser()
        return p if p.is_absolute() else ROOT / p
    return DEFAULT_HANDOFF_ROOT


def _ensure_b_models() -> Any:
    root = handoff_root().resolve()
    if not (root / "b_models" / "__init__.py").is_file():
        raise FileNotFoundError(f"未找到成员 B 推理包：{root / 'b_models'}")
    root_str = str(root)
    if root_str not in sys.path:
        # Append to tail so host `models` and `shared` packages are never shadowed.
        sys.path.append(root_str)
    return importlib.import_module("b_models")


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _missing_dependencies(model_id: str) -> list[str]:
    missing: list[str] = []
    for module_name, label in _REQUIRED_DEPS.get(model_id, ()):
        if importlib.util.find_spec(module_name) is None:
            missing.append(label)
    return missing


def _resolve_checkpoint_path(root: Path, cfg: dict[str, Any]) -> Path:
    rel = Path(cfg["checkpoint_path"])
    override = os.environ.get("MEDSEG_CHECKPOINT_ROOT")
    if override and rel.parts and rel.parts[0] == "checkpoints":
        base = Path(override).expanduser()
        if not base.is_absolute():
            base = ROOT / base
        candidate = base.joinpath(*rel.parts[1:])
        if candidate.is_file():
            return candidate
    return rel if rel.is_absolute() else root / rel


def _resolve_and_validate_config(model_id: str, web_task_id: str) -> tuple[Path, dict[str, Any], str, Path]:
    if model_id not in MEMBER_B_MODELS:
        raise ValueError(f"未知成员 B 模型：{model_id}")
    b_task_id = WEB_TO_B_TASK.get(web_task_id)
    if b_task_id is None:
        raise ValueError(f"成员 B 模型不支持任务：{web_task_id}")
    root = handoff_root()
    b_models = _ensure_b_models()
    name = f"{model_id}_{b_task_id}"
    cfg_path = root / "configs" / f"{name}.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"缺少成员 B 任务配置：{cfg_path.name}")
    raw = cfg_path.read_bytes()
    cfg = json.loads(raw.decode("utf-8-sig"))
    expected_exp, expected_digest = b_models.VERSIONS[name]
    if (
        cfg.get("model_id"),
        cfg.get("task_id"),
        str(cfg.get("spec_version")),
        cfg.get("experiment_id", expected_exp),
    ) != (model_id, b_task_id, SPEC_VERSION, expected_exp):
        raise ValueError(f"成员 B 配置标识不匹配：{cfg_path.name}")
    settings_body = {k: v for k, v in cfg.items() if k not in ("checkpoint_path", "experiment_id")}
    settings_digest = hashlib.sha256(
        json.dumps(settings_body, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    if settings_digest != expected_digest:
        raise ValueError(f"成员 B 推理配置摘要不符（{expected_exp}）：{cfg_path.name}")
    ckpt_path = _resolve_checkpoint_path(root, cfg)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"缺少成员 B 权重文件：{ckpt_path.name}")
    return cfg_path, cfg, hashlib.sha256(raw).hexdigest(), ckpt_path


def remap_segformer_state_dict(state: dict[str, Any], target_keys: set[str]) -> dict[str, Any]:
    """Map transformers <=5.2 SegFormer keys to transformers >=5.14 modular stage keys when needed.

    Leaves checkpoints untouched on disk so SHA-256 verification remains exact.
    """
    expects_stages = any(".segformer.stages." in k for k in target_keys)
    has_stages = any(".segformer.stages." in k for k in state)
    if not expects_stages or has_stages:
        return state
    remapped: dict[str, Any] = {}
    for key, tensor in state.items():
        new_key = re.sub(
            r"segformer\.encoder\.patch_embeddings\.(\d+)\.",
            r"segformer.stages.\1.patch_embeddings.",
            key,
        )
        new_key = re.sub(
            r"segformer\.encoder\.block\.(\d+)\.(\d+)\.",
            r"segformer.stages.\1.blocks.\2.",
            new_key,
        )
        new_key = re.sub(
            r"segformer\.encoder\.layer_norm\.(\d+)\.",
            r"segformer.stages.\1.layer_norm.",
            new_key,
        )
        for old_frag, new_frag in (
            (".layer_norm_1.", ".layernorm_before."),
            (".layer_norm_2.", ".layernorm_after."),
            (".attention.self.query.", ".attention.q_proj."),
            (".attention.self.key.", ".attention.k_proj."),
            (".attention.self.value.", ".attention.v_proj."),
            (".attention.output.dense.", ".attention.o_proj."),
            (".attention.self.sr.", ".attention.sequence_reduction.sequence_reduction."),
            (".attention.self.layer_norm.", ".attention.sequence_reduction.layer_norm."),
            (".mlp.dense1.", ".mlp.fc1."),
            (".mlp.dense2.", ".mlp.fc2."),
            ("decode_head.linear_c.", "decode_head.linear_projections."),
        ):
            new_key = new_key.replace(old_frag, new_frag)
        remapped[new_key] = tensor
    return remapped


def handles(model_id: str | None, task_id: str | None) -> bool:
    if model_id not in MEMBER_B_MODELS or task_id not in WEB_TO_B_TASK:
        return False
    # Handle all 4 Member B models when B-handoff is available; otherwise let standard registry handle unet.
    if model_id == "unet" and task_id != "octa500_faz" and not (handoff_root() / "b_models" / "__init__.py").is_file():
        return False
    return True


def status(model_id: str, web_task_id: str) -> dict[str, Any]:
    missing = _missing_dependencies(model_id)
    if missing:
        return {
            "available": False,
            "reason": f"缺少运行依赖：{', '.join(missing)}",
            "config_path": None,
            "checkpoint_sha256": None,
        }
    try:
        cfg_path, cfg, _, _ = _resolve_and_validate_config(model_id, web_task_id)
        exp_id = cfg.get("experiment_id", "")
        label = f"{exp_id} · configs/{cfg_path.name}" if exp_id else f"configs/{cfg_path.name}"
        return {
            "available": True,
            "reason": "",
            "config_path": label,
            "checkpoint_sha256": cfg["checkpoint_sha256"],
        }
    except (OSError, ValueError, KeyError, TypeError, ImportError) as err:
        return {
            "available": False,
            "reason": str(err),
            "config_path": None,
            "checkpoint_sha256": None,
        }


def catalog(task_ids: tuple[str, ...]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for mid in EXTRA_MEMBER_B_MODELS:
        entries.append({
            **MODEL_META[mid],
            "web_visible": True,
            "tasks": {tid: status(mid, tid) for tid in task_ids},
        })
    return entries


def _load_predictor(model_id: str, web_task_id: str, device: str) -> tuple[Any, str, str]:
    missing = _missing_dependencies(model_id)
    if missing:
        raise ImportError(f"{model_id} 缺少依赖：{', '.join(missing)}")
    _, cfg, config_sha, ckpt_path = _resolve_and_validate_config(model_id, web_task_id)
    stat = ckpt_path.stat()
    ckpt_sig = (stat.st_size, stat.st_mtime_ns)
    b_task_id = WEB_TO_B_TASK[web_task_id]

    import torch

    b_models = _ensure_b_models()
    tiling = importlib.import_module("b_models.tiling")
    requested = tiling.resolve_device(device)
    cache_key = (model_id, b_task_id, str(requested), config_sha, ckpt_sig)
    cached = _PREDICTOR_CACHE.get(cache_key)
    if cached is not None:
        _PREDICTOR_CACHE.move_to_end(cache_key)
        return cached

    actual_sha = _file_sha256(ckpt_path)
    if actual_sha != cfg["checkpoint_sha256"]:
        raise ValueError(f"成员 B 权重 SHA256 校验失败：{ckpt_path.name}")

    backend = importlib.import_module(f"b_models.{model_id}")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if model_id == "nnunet":
        predictor = backend.build_predictor(cfg, state, requested)
    else:
        net = backend.build(cfg)
        if model_id == "segformer_b2":
            state = remap_segformer_state_dict(state, set(net.state_dict().keys()))
        net.load_state_dict(state, strict=True)
        predictor = tiling.TiledPredictor(net.to(requested).eval(), requested, cfg)

    entry = (predictor, config_sha, actual_sha)
    _PREDICTOR_CACHE[cache_key] = entry
    while len(_PREDICTOR_CACHE) > _MAX_CACHED_PREDICTORS:
        _, (old_pred, _, _) = _PREDICTOR_CACHE.popitem(last=False)
        try:
            old_pred.model.to("cpu")
        except Exception:
            pass
    return entry


def infer_model(
    payload: dict[str, Any],
    device: str,
    activate_gpu: Callable[[str, Any, str], None] | None = None,
) -> dict[str, Any]:
    model_id = payload["model"]
    task_id = payload["task"]
    if payload.get("boxes"):
        raise ValueError("成员 B 模型为全自动分割，不接受框提示")

    image = decode(payload["image"])
    validate_image(image)
    gt = decode(payload["gt"], is_mask=True) if payload.get("gt") else None
    if gt is not None:
        if gt.shape != image.shape[:2]:
            raise ValueError("真实标注的尺寸与原图不一致")
        validate_mask(gt, image.shape[:2])

    predictor, config_sha, ckpt_sha = _load_predictor(model_id, task_id, device)

    import torch

    target = torch.device(device)
    if activate_gpu is not None and target.type == "cuda":
        activate_gpu(f"member_b:{model_id}:{task_id}:{ckpt_sha[:12]}", predictor.model, device)
        predictor.device = target
    elif target.type == "cuda":
        if next(predictor.model.parameters()).device != target:
            predictor.model.to(target)
        predictor.device = target

    if target.type == "cuda":
        torch.cuda.synchronize(target)
    start = time.perf_counter()
    prediction = predictor.predict(image, prompt=None)
    if target.type == "cuda":
        torch.cuda.synchronize(target)
    elapsed_ms = (time.perf_counter() - start) * 1000
    validate_mask(prediction, image.shape[:2])

    return {
        "mask_png": png_uri(prediction * 255),
        "gt_png": png_uri(gt * 255) if gt is not None else None,
        "metrics": evaluate(prediction, gt) if gt is not None else None,
        "task_id": task_id,
        "model_id": model_id,
        "model_name": MODEL_META[model_id]["name"],
        "config_sha256": config_sha,
        "checkpoint_sha256": ckpt_sha,
        "prompt_source": "none",
        "boxes": (),
        "inference_ms": elapsed_ms,
        "device": device,
        "mock": False,
    }


def benchmark_rows(existing_ids: set[str] | None = None) -> list[dict[str, Any]]:
    """Load verified full-test metrics for Member B's delivered experiments."""
    root = handoff_root()
    versions_path = root / "versions.csv"
    if not versions_path.is_file():
        return []
    skip = existing_ids or set()
    rows: list[dict[str, Any]] = []
    with versions_path.open(encoding="utf-8-sig", newline="") as stream:
        for rec in csv.DictReader(stream):
            exp_id = rec["experiment"]
            if exp_id in skip:
                continue
            model_id = rec["model_id"]
            web_task_id = B_TO_WEB_TASK.get(rec["task_id"])
            if model_id not in MEMBER_B_MODELS or web_task_id is None:
                continue
            summary_path = root / rec["summary"]
            if not summary_path.is_file():
                continue
            summary = json.loads(summary_path.read_bytes())
            all_g = summary["all"]
            pos_g = summary["gt_positive"]
            am = all_g["metrics"]
            pm = pos_g["metrics"]
            is_baseline = model_id == "unet"
            rows.append({
                "experiment_id": exp_id,
                "kind": "baseline" if is_baseline else "extension",
                "owner": "B",
                "model_id": model_id,
                "task_id": web_task_id,
                "prompt_protocol": "none",
                "status": "PASS",
                "result_path": f"outputs/member_b_delivery/B-handoff/{rec['summary']}",
                "evidence_source": "local_full_test",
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
