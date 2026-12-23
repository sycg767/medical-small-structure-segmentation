"""Coarse localization and image-level rejection for MedSAM box prompts."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import find_objects, label
from torch import nn

from shared.contracts import Prompt

INPUT_SHAPE = (128, 192)


def input_pixels(image):
    height, width = INPUT_SHAPE
    return np.array(Image.fromarray(image[:, :, 0]).resize((width, height), Image.Resampling.BILINEAR))


def _block(in_channels, out_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(4, out_channels),
        nn.SiLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, out_channels),
        nn.SiLU(),
    )


class BoxLocalizer(nn.Module):
    """Learn a coarse target heatmap and whether the target is present."""

    def __init__(self):
        super().__init__()
        self.stem = _block(1, 12, stride=2)
        self.encoder1 = _block(12, 24, stride=2)
        self.encoder2 = _block(24, 40, stride=2)
        self.encoder3 = _block(40, 64, stride=2)
        self.decoder2 = _block(64 + 40, 32)
        self.decoder1 = _block(32 + 24, 24)
        self.decoder0 = _block(24 + 12, 12)
        self.heat = nn.Conv2d(12, 1, 1)
        self.presence = nn.Sequential(nn.Linear(128, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, images):
        fine = self.stem(images)
        middle = self.encoder1(fine)
        coarse = self.encoder2(middle)
        deep = self.encoder3(coarse)
        presence = self.presence(torch.cat((deep.mean((2, 3)), deep.amax((2, 3))), dim=1)).squeeze(1)

        decoded = self.decoder2(torch.cat((F.interpolate(deep, size=coarse.shape[-2:], mode="nearest"), coarse), dim=1))
        decoded = self.decoder1(torch.cat((F.interpolate(decoded, size=middle.shape[-2:], mode="nearest"), middle), dim=1))
        decoded = self.decoder0(torch.cat((F.interpolate(decoded, size=fine.shape[-2:], mode="nearest"), fine), dim=1))
        heatmap = F.interpolate(self.heat(decoded), size=images.shape[-2:], mode="bilinear", align_corners=False)
        return heatmap, presence


def propose(heatmap, image_shape, *, padding, max_boxes, fallback_size):
    """Translate heatmap components into original-space boxes before rejection."""
    h, w = heatmap.shape
    height, width = image_shape
    regions, count = label(heatmap >= max(0.25, 0.45 * float(heatmap.max())), structure=np.ones((3, 3)))
    mass = np.bincount(regions.ravel(), weights=heatmap.ravel(), minlength=count + 1)
    sizes = np.bincount(regions.ravel(), minlength=count + 1)
    components = sorted((i for i in range(1, count + 1) if sizes[i] >= 2), key=lambda i: -mass[i])
    bounds = []
    if components:
        slices = find_objects(regions)
        for i in components[:max_boxes]:
            if mass[i] >= 0.08 * mass[components[0]]:
                y, x = slices[i - 1]
                bounds.append((x.start, y.start, x.stop, y.stop))
    else:
        y, x = np.unravel_index(heatmap.argmax(), heatmap.shape)
        box_w, box_h = fallback_size
        bounds.append((x + 0.5 - box_w * w / 2, y + 0.5 - box_h * h / 2,
                       x + 0.5 + box_w * w / 2, y + 0.5 + box_h * h / 2))

    boxes = []
    for left, top, right, bottom in bounds:
        px = max(1.5, (right - left) * padding)
        py = max(1.5, (bottom - top) * padding)
        boxes.append((max(0, math.floor((left - px) * width / w)),
                      max(0, math.floor((top - py) * height / h)),
                      min(width, math.ceil((right + px) * width / w)),
                      min(height, math.ceil((bottom + py) * height / h))))
    return Prompt(tuple(boxes), "auto")
