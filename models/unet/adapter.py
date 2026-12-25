"""Standalone U-Net v1.3 inference adapter aligned with Member B's delivered checkpoints."""

from __future__ import annotations

import hashlib
import json
from itertools import product
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from shared.contracts import Prompt, SPEC_VERSION, TASK_IDS, validate_image, validate_mask
from shared.paths import ROOT, weight_path


class DoubleConv(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, mid_channels: int | None = None):
        if mid_channels is None:
            mid_channels = out_channels
        super().__init__(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class Down(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.MaxPool2d(2, stride=2),
            DoubleConv(in_channels, out_channels),
        )


class Up(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class OutConv(nn.Sequential):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__(nn.Conv2d(in_channels, num_classes, kernel_size=1))


class UNet(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 1, bilinear: bool = True, base_c: int = 32):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.bilinear = bilinear
        self.in_conv = DoubleConv(in_channels, base_c)
        self.down1 = Down(base_c, base_c * 2)
        self.down2 = Down(base_c * 2, base_c * 4)
        self.down3 = Down(base_c * 4, base_c * 8)
        factor = 2 if bilinear else 1
        self.down4 = Down(base_c * 8, base_c * 16 // factor)
        self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear)
        self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear)
        self.up3 = Up(base_c * 4, base_c * 2 // factor, bilinear)
        self.up4 = Up(base_c * 2, base_c, bilinear)
        self.out_conv = OutConv(base_c, num_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x1 = self.in_conv(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return {"out": self.out_conv(x)}


class UNetLogits(nn.Module):
    def __init__(self, network: UNet):
        super().__init__()
        self.network = network

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)["out"]


def _resolve_device(device: str) -> torch.device:
    if not isinstance(device, str) or not device.strip():
        raise ValueError(f"Unsupported device: {device!r}")
    try:
        target = torch.device(device)
    except (RuntimeError, ValueError) as err:
        raise ValueError(f"Unsupported device: {device!r}") from err
    if target.type not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device: {device!r}")
    if target.type == "cuda":
        if not torch.cuda.is_available() or (target.index is not None and target.index >= torch.cuda.device_count()):
            raise RuntimeError(f"Requested accelerator is unavailable: {device}")
    return target


def _tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    last = length - tile_size
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


def read_config(task_id: str, config_path: Path | str | None = None) -> dict:
    if task_id not in TASK_IDS:
        raise ValueError(f"Unsupported U-Net task: {task_id}")
    path = Path(config_path) if config_path is not None else ROOT / f"configs/unet_{task_id}.json"
    if not path.is_absolute():
        path = ROOT / path
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    if (
        str(cfg.get("spec_version")) != SPEC_VERSION
        or cfg.get("model_id") != "unet"
        or cfg.get("task_id") != task_id
    ):
        raise ValueError(f"Wrong U-Net configuration for {task_id}: {path.name}")
    if not 0.0 < float(cfg["threshold"]) < 1.0:
        raise ValueError("U-Net threshold must be between 0 and 1")
    return cfg


class UNetTiledPredictor:
    def __init__(self, model: nn.Module, device: torch.device, config: dict):
        self.model = model
        self.device = device
        self.tile_size = int(config["tile_size"])
        self.stride = int(config["tile_stride"])
        self.batch_size = int(config["inference_batch_size"])
        self.threshold = float(config["threshold"])
        self.min_area = int(config.get("min_area", 0))
        axis_weights = np.maximum(np.hanning(self.tile_size), 0.1).astype(np.float32)
        self.weights = np.outer(axis_weights, axis_weights)

    @torch.inference_mode()
    def predict(self, image: np.ndarray, *, prompt: Prompt | None = None) -> np.ndarray:
        validate_image(image)
        if prompt is not None:
            raise ValueError("U-Net uses prompt=None")
        height, width = image.shape[:2]
        tile = self.tile_size
        padded = np.pad(
            image,
            ((0, max(0, tile - height)), (0, max(0, tile - width)), (0, 0)),
            mode="edge",
        )
        shape = padded.shape[:2]
        coordinates = list(product(*(_tile_starts(side, tile, self.stride) for side in shape)))
        prob_sum = np.zeros(shape, dtype=np.float32)
        weight_sum = np.zeros(shape, dtype=np.float32)
        for index in range(0, len(coordinates), self.batch_size):
            positions = coordinates[index : index + self.batch_size]
            patches = [padded[y : y + tile, x : x + tile] for y, x in positions]
            batch = torch.from_numpy(np.stack(patches)).permute(0, 3, 1, 2).contiguous()
            batch = batch.to(device=self.device, dtype=torch.float32).div_(255.0)
            logits = self.model(batch)
            probs = logits.sigmoid()[:, 0].float().cpu().numpy()
            if not np.isfinite(probs).all():
                raise RuntimeError("U-Net returned non-finite probabilities")
            for (y, x), values in zip(positions, probs, strict=True):
                region = np.s_[y : y + tile, x : x + tile]
                prob_sum[region] += values * self.weights
                weight_sum[region] += self.weights
        probabilities = prob_sum[:height, :width] / weight_sum[:height, :width]
        mask = (probabilities >= self.threshold).astype(np.uint8)
        if np.count_nonzero(mask) < self.min_area:
            mask = np.zeros_like(mask)
        validate_mask(mask, (height, width))
        return mask


def load_model(*, task_id: str, device: str, checkpoint_path=None, config_path=None) -> UNetTiledPredictor:
    cfg = read_config(task_id, config_path)
    target = _resolve_device(device)
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else weight_path(cfg["checkpoint_path"])
    if not ckpt.is_absolute():
        ckpt = ROOT / ckpt
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing U-Net checkpoint: {ckpt}")
    with ckpt.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != cfg["checkpoint_sha256"]:
        raise ValueError(f"U-Net checkpoint SHA256 mismatch: {ckpt.name}")
    net = UNetLogits(UNet(in_channels=3, num_classes=1, base_c=int(cfg["base_channels"])))
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    return UNetTiledPredictor(net.to(target).eval(), target, cfg)
