"""Candidate-box verification for the ultrasound validation experiments."""

import torch
import torch.nn.functional as F
from torch import nn

from models.medsam.learned_prompts import _block

CROP_SHAPE = (64, 80)


def normalized_boxes(boxes, shape):
    height, width = shape
    return [[left / width, top / height, right / width, bottom / height]
            for left, top, right, bottom in boxes]


def proposal_crops(images, boxes):
    """Extract a fixed-size crop with twice the box width and height for context."""
    affine = torch.zeros((len(boxes), 2, 3), dtype=images.dtype, device=images.device)
    affine[:, 0, 0] = 2 * (boxes[:, 2] - boxes[:, 0])
    affine[:, 1, 1] = 2 * (boxes[:, 3] - boxes[:, 1])
    affine[:, 0, 2] = boxes[:, 0] + boxes[:, 2] - 1
    affine[:, 1, 2] = boxes[:, 1] + boxes[:, 3] - 1
    grid = F.affine_grid(affine, (len(boxes), 1, *CROP_SHAPE), align_corners=False)
    return F.grid_sample(images, grid, padding_mode="border", align_corners=False)


class BoxVerifier(nn.Module):
    """Estimate whether a candidate crop contains the labeled target."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(_block(1, 12, stride=2), _block(12, 24, stride=2),
                                      _block(24, 40, stride=2), _block(40, 64, stride=2))
        self.output = nn.Sequential(nn.Linear(132, 48), nn.SiLU(), nn.Dropout(0.20), nn.Linear(48, 1))

    def forward(self, crops, boxes):
        features = self.features(crops)
        pooled = torch.cat((features.mean((2, 3)), features.amax((2, 3)), boxes), dim=1)
        return self.output(pooled).squeeze(1)


def present_score(probabilities):
    pixels = probabilities.flatten(1)
    return pixels.topk(max(1, pixels.shape[1] // 256), dim=1).values.mean(1)
