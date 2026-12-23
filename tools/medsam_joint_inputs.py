"""Recompute image-only prompts from the frozen C-007/010/011 configurations."""

import json

import numpy as np
import torch
from PIL import Image

from models.medsam.automatic_prompts import candidate_prompt
from models.medsam.learned_prompts import BoxLocalizer, input_pixels, propose
from shared.contracts import Prompt, validate_prompt
from shared.dataset import dataset_path, sha256
from shared.paths import ROOT
from tools.calibrate_medsam_heat_gate import heat_score


def read_image(root, row, hashes):
    key = row["image_path"]
    path = dataset_path(root, key, "images")
    if sha256(path) != hashes[key]:
        raise ValueError("Input image digest changed")
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


@torch.no_grad()
def image_prompts(root, rows, hashes, strategy):
    """Match CPU gate batches and GPU proposal generation of the frozen baseline."""
    learned = "localizer_path" in strategy
    if learned:
        weights = ROOT / strategy["localizer_path"]
        if sha256(weights) != strategy["localizer_sha256"]:
            raise ValueError("Localizer digest changed")
        state = torch.load(weights, map_location="cpu", weights_only=True)["state_dict"]
        scorer = BoxLocalizer().eval()
        scorer.load_state_dict(state)
        locator = BoxLocalizer().to(strategy["box_device"]).eval()
        locator.load_state_dict(state)
    result = {}
    size = strategy.get("score_batch_size", 1)
    for start in range(0, len(rows), size):
        batch = rows[start:start + size]
        images = [read_image(root, r, hashes) for r in batch]
        if learned:
            pixels = torch.from_numpy(np.stack([input_pixels(x) for x in images]))[:, None].float() / 255
            scores = heat_score(scorer(pixels)[0]).tolist()
        for i, (row, image) in enumerate(zip(batch, images)):
            if not learned:
                prompt = candidate_prompt(image, strategy)
            elif scores[i] < strategy["score_threshold"]:
                prompt = Prompt((), "auto")
            else:
                logits, _ = locator(pixels[i:i+1].to(strategy["box_device"]))
                prompt = propose(logits[0, 0].sigmoid().cpu().numpy(), image.shape[:2],
                                 padding=strategy["padding"], max_boxes=strategy["max_boxes"],
                                 fallback_size=strategy["fallback_size"])
            validate_prompt(prompt, image.shape[:2])
            result[row["sample_id"]] = prompt
    return result


def save_json(path, content):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)
