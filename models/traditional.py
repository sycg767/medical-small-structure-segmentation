"""Shared CPU image utilities for the Otsu and adaptive-threshold adapters."""
from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    binary_opening,
    gaussian_filter,
    label,
    median_filter,
    uniform_filter,
)

from shared.contracts import SPEC_VERSION, TASK_IDS, validate_image, validate_mask

MODEL_IDS = ("otsu", "adaptive_threshold")
CHANNELS = {"gray", "red", "green", "blue"}

DEFAULT_PREPROCESS = {
    "channel": "gray",
    "clahe": {"enabled": False, "clip_limit": 2.0, "tile_grid_size": [8, 8]},
    "denoise": {"median_kernel": 0},
    "invert": False,
    "gaussian_sigma": 0.0,
}
DEFAULT_POSTPROCESS = {
    "min_component_area": 0,
    "morphology": None,
    "fov_mask": {"enabled": False, "min_intensity": 20, "fill_holes": True, "largest_component": True},
    "global_contrast_gate": {
        "enabled": False,
        "min_dynamic_range": 0.0,
        "max_foreground_fraction": 1.0,
    },
}
DEFAULT_THRESHOLD = {
    "otsu": {"method": "otsu"},
    "adaptive_threshold": {"method": "adaptive_gaussian", "block_size": 31, "c": 3.0},
}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def build_config(model_id: str, task_id: str, override: dict[str, Any]) -> dict[str, Any]:
    """Validate one formal task config and fill only the documented defaults."""
    if model_id not in MODEL_IDS:
        raise ValueError(f"unsupported model: {model_id}")
    if task_id not in TASK_IDS:
        raise ValueError(f"unsupported task: {task_id}")
    if not isinstance(override, dict):
        raise ValueError("config override must be a mapping")
    if str(override.get("spec_version", SPEC_VERSION)) != SPEC_VERSION:
        raise ValueError("config spec_version must be 1.3")
    if override.get("model_id", model_id) != model_id or override.get("task_id", task_id) != task_id:
        raise ValueError("config model_id/task_id mismatch")

    config = {
        "spec_version": SPEC_VERSION,
        "model_id": model_id,
        "task_id": task_id,
        "checkpoint_path": override.get("checkpoint_path"),
        "checkpoint_sha256": override.get("checkpoint_sha256"),
        "preprocess": _merge(DEFAULT_PREPROCESS, override.get("preprocess", {})),
        "threshold": _merge(DEFAULT_THRESHOLD[model_id], override.get("threshold", {})),
        "postprocess": _merge(DEFAULT_POSTPROCESS, override.get("postprocess", {})),
    }
    if config["checkpoint_path"] is not None or config["checkpoint_sha256"] is not None:
        raise ValueError(f"{model_id} is a weight-free model; checkpoints must be null")

    pre = config["preprocess"]
    if pre["channel"] not in CHANNELS:
        raise ValueError(f"unsupported channel: {pre['channel']}")
    clahe = pre["clahe"]
    if not isinstance(clahe["enabled"], bool):
        raise ValueError("clahe.enabled must be a boolean")
    if float(clahe["clip_limit"]) <= 0:
        raise ValueError("clahe.clip_limit must be positive")
    grid = clahe["tile_grid_size"]
    if not isinstance(grid, (list, tuple)) or len(grid) != 2 or any(int(x) < 1 for x in grid):
        raise ValueError("clahe.tile_grid_size must be two positive integers")
    kernel = int(pre["denoise"]["median_kernel"])
    if kernel != 0 and (kernel < 3 or kernel % 2 == 0):
        raise ValueError("denoise.median_kernel must be 0 or an odd integer >= 3")
    if not isinstance(pre["invert"], bool):
        raise ValueError("preprocess.invert must be a boolean")
    if float(pre["gaussian_sigma"]) < 0:
        raise ValueError("gaussian_sigma must be nonnegative")

    threshold = config["threshold"]
    if model_id == "otsu":
        if threshold.get("method") != "otsu":
            raise ValueError("otsu config requires threshold.method=otsu")
    else:
        if threshold.get("method") not in {"adaptive_gaussian", "adaptive_mean"}:
            raise ValueError("unsupported adaptive threshold method")
        block = int(threshold["block_size"])
        if block < 3 or block % 2 == 0:
            raise ValueError("adaptive block_size must be odd and >= 3")
        float(threshold["c"])

    post = config["postprocess"]
    if int(post["min_component_area"]) < 0:
        raise ValueError("min_component_area must be nonnegative")
    morph = post.get("morphology")
    if morph is not None:
        if not isinstance(morph, dict) or morph.get("operation") not in {"open", "close"}:
            raise ValueError("morphology.operation must be open or close")
        shape = morph.get("kernel_size", [3, 3])
        if not isinstance(shape, (list, tuple)) or len(shape) != 2 or any(int(x) < 1 for x in shape):
            raise ValueError("morphology.kernel_size must be two positive integers")
    fov = post["fov_mask"]
    if not isinstance(fov["enabled"], bool) or not isinstance(fov["fill_holes"], bool) or not isinstance(fov["largest_component"], bool):
        raise ValueError("fov_mask flags must be booleans")
    if not 0 <= int(fov["min_intensity"]) <= 255:
        raise ValueError("fov_mask.min_intensity must be in 0..255")
    gate = post["global_contrast_gate"]
    if not isinstance(gate["enabled"], bool):
        raise ValueError("global_contrast_gate.enabled must be a boolean")
    if float(gate["min_dynamic_range"]) < 0:
        raise ValueError("global_contrast_gate.min_dynamic_range must be nonnegative")
    if not 0.0 < float(gate["max_foreground_fraction"]) <= 1.0:
        raise ValueError("global_contrast_gate.max_foreground_fraction must be in (0, 1]")
    return config


def _select_channel(image: np.ndarray, channel: str) -> np.ndarray:
    if channel == "gray":
        values = (
            0.299 * image[:, :, 0].astype(np.float32)
            + 0.587 * image[:, :, 1].astype(np.float32)
            + 0.114 * image[:, :, 2].astype(np.float32)
        )
        return np.clip(np.rint(values), 0, 255).astype(np.uint8)
    index = {"red": 0, "green": 1, "blue": 2}[channel]
    return np.array(image[:, :, index], dtype=np.uint8, copy=True)


def _clahe(values: np.ndarray, clip_limit: float, grid_y: int, grid_x: int) -> np.ndarray:
    height, width = values.shape
    tile_h, tile_w = max(1, math.ceil(height / grid_y)), max(1, math.ceil(width / grid_x))
    maps = np.empty((grid_y, grid_x, 256), dtype=np.uint8)
    for row in range(grid_y):
        for col in range(grid_x):
            tile = values[row * tile_h:min((row + 1) * tile_h, height),
                          col * tile_w:min((col + 1) * tile_w, width)]
            if tile.size == 0:
                maps[row, col] = np.arange(256, dtype=np.uint8)
                continue
            hist = np.bincount(tile.ravel(), minlength=256).astype(np.float64)
            limit = max(1.0, clip_limit * tile.size / 256.0)
            excess = np.maximum(hist - limit, 0.0).sum()
            hist = np.minimum(hist, limit) + excess / 256.0
            cdf = np.cumsum(hist)
            maps[row, col] = np.clip(np.floor(255.0 * cdf / cdf[-1]), 0, 255).astype(np.uint8)

    yy, xx = np.indices((height, width), dtype=np.float32)
    fy = np.clip(yy / tile_h - 0.5, 0.0, grid_y - 1.0)
    fx = np.clip(xx / tile_w - 0.5, 0.0, grid_x - 1.0)
    row0, col0 = np.floor(fy).astype(np.intp), np.floor(fx).astype(np.intp)
    row1, col1 = np.minimum(row0 + 1, grid_y - 1), np.minimum(col0 + 1, grid_x - 1)
    wy, wx = fy - row0, fx - col0
    source = values
    top = (1.0 - wx) * maps[row0, col0, source] + wx * maps[row0, col1, source]
    bottom = (1.0 - wx) * maps[row1, col0, source] + wx * maps[row1, col1, source]
    return np.clip(np.rint((1.0 - wy) * top + wy * bottom), 0, 255).astype(np.uint8)


def preprocess(image: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    pre = config["preprocess"]
    work = _select_channel(image, pre["channel"])
    clahe = pre["clahe"]
    if clahe["enabled"]:
        grid = clahe["tile_grid_size"]
        work = _clahe(work, float(clahe["clip_limit"]), int(grid[0]), int(grid[1]))
    kernel = int(pre["denoise"]["median_kernel"])
    if kernel > 1:
        work = median_filter(work, size=kernel, mode="reflect")
    if pre["invert"]:
        work = 255 - work
    sigma = float(pre["gaussian_sigma"])
    if sigma > 0:
        blurred = gaussian_filter(work.astype(np.float32), sigma=sigma, mode="reflect")
        work = np.clip(np.rint(blurred), 0, 255).astype(np.uint8)
    return work


def otsu_threshold(work: np.ndarray) -> np.ndarray:
    hist = np.bincount(work.ravel(), minlength=256).astype(np.float64)
    total = float(work.size)
    sum_all = float(np.dot(np.arange(256, dtype=np.float64), hist))
    weight_bg = 0.0
    sum_bg = 0.0
    best, best_threshold = -1.0, 0
    for value in range(256):
        weight_bg += hist[value]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += value * hist[value]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_all - sum_bg) / weight_fg
        between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if between > best:
            best, best_threshold = between, value
    return work > best_threshold


def adaptive_threshold(work: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    settings = config["threshold"]
    block = int(settings["block_size"])
    offset = float(settings["c"])
    source = work.astype(np.float32)
    if settings["method"] == "adaptive_gaussian":
        local = gaussian_filter(source, sigma=block / 6.0, mode="reflect")
    else:
        local = uniform_filter(source, size=block, mode="reflect")
    return source > local - offset


def _fov_field(image: np.ndarray, settings: dict[str, Any]) -> np.ndarray:
    """Image-only retinal field mask; never reads a ground-truth annotation."""
    field = image[:, :, 1] >= int(settings["min_intensity"])
    if settings["fill_holes"]:
        field = binary_fill_holes(field)
    field = binary_closing(field, structure=np.ones((5, 5), dtype=bool))
    if settings["largest_component"]:
        regions, count = label(field, structure=np.ones((3, 3), dtype=bool))
        if count:
            sizes = np.bincount(regions.ravel(), minlength=count + 1)
            sizes[0] = 0
            field = regions == int(np.argmax(sizes))
    return field


def _contrast_gate(mask: np.ndarray, work: np.ndarray, settings: dict[str, Any]) -> np.ndarray:
    """Suppress global threshold artefacts on low-contrast or saturated frames."""
    if not settings["enabled"] or work is None:
        return mask
    values = work.astype(np.float32)
    low, high = np.percentile(values, (5.0, 95.0))
    if float(high - low) < float(settings["min_dynamic_range"]):
        return np.zeros(mask.shape, dtype=bool)
    if mask.size and float(mask.mean()) > float(settings["max_foreground_fraction"]):
        return np.zeros(mask.shape, dtype=bool)
    return mask


def postprocess(mask: np.ndarray, config: dict[str, Any], image: np.ndarray | None = None,
                work: np.ndarray | None = None) -> np.ndarray:
    result = mask.astype(bool)
    fov = config["postprocess"]["fov_mask"]
    if fov["enabled"]:
        if image is None:
            raise ValueError("fov_mask requires the original image")
        result &= _fov_field(image, fov)
    morph = config["postprocess"].get("morphology")
    if morph is not None:
        shape = tuple(int(x) for x in morph["kernel_size"])
        structure = np.ones(shape, dtype=bool)
        if morph["operation"] == "open":
            result = binary_opening(result, structure=structure)
        else:
            result = binary_closing(result, structure=structure)
    min_area = int(config["postprocess"]["min_component_area"])
    if min_area > 0:
        structure = np.ones((3, 3), dtype=bool)
        regions, count = label(result, structure=structure)
        sizes = np.bincount(regions.ravel(), minlength=count + 1)
        keep = sizes >= min_area
        keep[0] = False
        result = keep[regions]
    result = _contrast_gate(result, work, config["postprocess"]["global_contrast_gate"])
    return result.astype(np.uint8)


def predict_array(image: np.ndarray, config: dict[str, Any], model_id: str) -> np.ndarray:
    """Return a same-shape 0/1 uint8 mask without mutating ``image``."""
    validate_image(image)
    work = preprocess(image, config)
    if model_id == "otsu":
        binary = otsu_threshold(work)
    elif model_id == "adaptive_threshold":
        binary = adaptive_threshold(work, config)
    else:
        raise ValueError(f"unsupported model: {model_id}")
    result = postprocess(binary, config, image=image, work=work)
    validate_mask(result, image.shape[:2])
    return result
