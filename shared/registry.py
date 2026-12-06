"""Resolve model configuration and load one registered adapter."""

import hashlib
import importlib
import json
from functools import lru_cache

from shared.contracts import MODEL_IDS, SPEC_VERSION, TASK_IDS
from shared.paths import ROOT, weight_path


def settings(model, task):
    if model not in MODEL_IDS or task not in TASK_IDS:
        raise ValueError("未知模型或任务 ID")
    path = ROOT / "configs" / f"{model}_{task}.json"
    if not (ROOT / "models" / model / "adapter.py").is_file():
        raise FileNotFoundError("尚未收到适配器")
    if not path.is_file():
        raise FileNotFoundError("尚未收到该任务配置")
    raw = path.read_bytes()
    cfg = json.loads(raw.decode("utf-8-sig"))
    if (cfg["model_id"], cfg["task_id"], str(cfg["spec_version"])) != (model, task, SPEC_VERSION):
        raise ValueError("任务配置的模型、任务或版本不匹配")
    checkpoint = cfg["checkpoint_path"]
    if checkpoint is not None:
        checkpoint = weight_path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError("缺少该任务权重")
    elif model in {"unet", "swin_unet", "medsam"}:
        raise FileNotFoundError("配置未指定必需权重")
    return path, checkpoint, cfg["checkpoint_sha256"], hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=1)
def load(model, task, device, config_path, checkpoint_path, config_hash, weight_stat, expected_sha256):
    if checkpoint_path:
        with checkpoint_path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected_sha256:
            raise ValueError("权重 SHA256 与任务配置不符")
    adapter = importlib.import_module(f"models.{model}.adapter")
    return adapter.load_model(task_id=task, device=device, checkpoint_path=checkpoint_path, config_path=config_path)


