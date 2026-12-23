"""Formal adaptive-threshold adapter for all three frozen segmentation tasks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from models.traditional import build_config, predict_array
from shared.contracts import TASK_IDS

MODEL_ID = "adaptive_threshold"


class AdaptiveThresholdPredictor:
    def __init__(self, config: dict):
        self.config = build_config(MODEL_ID, config["task_id"], config)

    def predict(self, image: np.ndarray, prompt=None) -> np.ndarray:
        if prompt is not None:
            raise ValueError("adaptive_threshold does not accept prompts")
        return predict_array(image, self.config, MODEL_ID)


def load_model(
    *,
    task_id: str,
    device: str,
    checkpoint_path=None,
    config_path=None,
) -> AdaptiveThresholdPredictor:
    if task_id not in TASK_IDS:
        raise ValueError(f"adaptive_threshold adapter does not support task {task_id}")
    if device != "cpu":
        raise ValueError("adaptive_threshold supports CPU only; use device='cpu'")
    if checkpoint_path is not None:
        raise ValueError("adaptive_threshold has no checkpoint; pass checkpoint_path=None")
    if config_path is None:
        raise ValueError("a formal task config_path is required")
    payload = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    if payload.get("task_id") != task_id:
        raise ValueError("config task_id does not match the requested task")
    return AdaptiveThresholdPredictor(payload)
