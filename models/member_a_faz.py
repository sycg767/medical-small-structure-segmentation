"""Member A FAZ recipes on the official Web ILM_OPL input, with no learned weights.

The four threshold recipes preserve tools/run_a_faz.py; V3 reuses
models/member_a_v3.faz. All geometric priors operate at the delivered 304x304
resolution. OCTA layers are not ordinary RGB colour channels.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from models.traditional import _clahe, adaptive_threshold, otsu_threshold
from shared.contracts import SPEC_VERSION, validate_image, validate_mask

TASK_ID = "octa500_faz"
DATASET_VERSION = "OCTA-500_3M_FAZ_v1"
CHANNEL = "OCTA(ILM_OPL)"
METHODS = {
    "otsu": ("otsu", "otsu", "otsu_octa500_faz.json"),
    "adaptive": ("adaptive_threshold", "adaptive_threshold", "adaptive_threshold_octa500_faz.json"),
    "otsu_plus": ("otsu_v2", "otsu", "otsu_octa500_faz_enhanced_v1.json"),
    "adaptive_plus": ("adaptive_threshold_v2", "adaptive_threshold", "adaptive_threshold_octa500_faz_enhanced_v1.json"),
    "v3": ("member_a_v3", "member_a_v3", "member_a_v3_octa500_faz.json"),
}


def candidate_grids():
    """Freeze the original grids before reading any official test labels."""
    return {
        "otsu": [dict(method="otsu", enhanced=False)],
        "adaptive": [dict(method="adaptive", enhanced=False, block=b, offset=k)
                     for b in (61, 121, 201) for k in (10, 25, 40, 55)],
        "otsu_plus": [dict(method="otsu", enhanced=True, sigma=s) for s in (1, 2, 3, 4, 6)],
        "adaptive_plus": [dict(method="adaptive", enhanced=True, sigma=s, clahe=True, block=b, offset=k)
                          for s in (2, 4) for b in (121, 201) for k in (15, 25, 35, 45)],
        "v3": [dict(ratio=r, smooth=s) for r in (.38, .48, .58, .68, .78, .88)
               for s in (1.5, 2.5, 3.5, 5)],
    }


def make_config(method, settings):
    return dict(model_id=METHODS[method][1], task_id=TASK_ID, spec_version=SPEC_VERSION,
                checkpoint_path=None, checkpoint_sha256=None, dataset_version=DATASET_VERSION,
                input_channel=CHANNEL, input_channel_index=1, recipe_shape=[304, 304],
                faz_method=method, settings=settings)


def validate_config(config, model_id=None):
    method = config.get("faz_method")
    if method not in METHODS:
        raise ValueError("Unknown FAZ recipe")
    web_id, base, _ = METHODS[method]
    if (config.get("task_id"), config.get("model_id"), str(config.get("spec_version"))) != (TASK_ID, base, SPEC_VERSION):
        raise ValueError("FAZ model/task/version mismatch")
    if model_id is not None and model_id != web_id:
        raise ValueError("Requested FAZ model differs from the config")
    if (config.get("input_channel") != CHANNEL or config.get("input_channel_index") != 1
            or config.get("recipe_shape") != [304, 304]
            or config.get("dataset_version") != DATASET_VERSION):
        raise ValueError("Unexpected FAZ input protocol")
    if config.get("checkpoint_path") is not None or config.get("checkpoint_sha256") is not None:
        raise ValueError("Classical FAZ methods have no checkpoint")
    if config.get("settings") not in candidate_grids()[method]:
        raise ValueError("FAZ parameters are outside the frozen member A grid")


def central_component(mask):
    mask = nd.binary_opening(mask, iterations=2)
    labels, count = nd.label(mask)
    if not count:
        return mask
    y, x = np.ogrid[:mask.shape[0], :mask.shape[1]]
    weights = np.exp(-((y - 151.5)**2 + (x - 151.5)**2) / (2 * 23**2))
    scores = np.bincount(labels.ravel(), weights.ravel())[1:]
    selected = labels == (1 + scores.argmax())
    return nd.binary_fill_holes(nd.binary_closing(selected, iterations=3))


class FazPredictor:
    def __init__(self, config):
        validate_config(config)
        self.config = config

    def predict(self, image, prompt=None):
        validate_image(image)
        if prompt is not None:
            raise ValueError("Classical FAZ methods do not accept prompts")
        gray = image[:, :, 1].copy()
        shape = gray.shape
        if shape != (304, 304):
            gray = np.asarray(Image.fromarray(gray).resize((304, 304), Image.Resampling.BILINEAR)).copy()
        method, settings = self.config["faz_method"], self.config["settings"]
        if method == "v3":
            from models.member_a_v3 import faz

            mask = faz(gray.astype(np.float32), **settings)
        else:
            if settings.get("clahe"):
                gray = _clahe(gray, 2., 4, 4)
            if settings.get("sigma"):
                gray = nd.gaussian_filter(gray.astype("f"), settings["sigma"]).round().astype("uint8")
            inverted = 255 - gray
            if settings["method"] == "otsu":
                mask = otsu_threshold(inverted)
            else:
                mask = adaptive_threshold(inverted, {"threshold": dict(
                    method="adaptive_mean", block_size=settings["block"], c=-settings["offset"])})
            if settings["enhanced"]:
                mask = central_component(mask)
        mask = mask.astype(np.uint8)
        if shape != (304, 304):
            mask = np.asarray(Image.fromarray(mask).resize((shape[1], shape[0]), Image.Resampling.NEAREST)).copy()
        validate_mask(mask, shape)
        return mask


def load_model(*, task_id, device, checkpoint_path=None, config_path=None):
    if task_id != TASK_ID or device != "cpu" or checkpoint_path is not None or config_path is None:
        raise ValueError("FAZ requires the matching task, a config, CPU and no checkpoint")
    return FazPredictor(json.loads(Path(config_path).read_text(encoding="utf-8-sig")))
