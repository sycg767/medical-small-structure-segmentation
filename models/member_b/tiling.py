"""Shared Hann-window inference extracted from the original B experiments."""
from itertools import product
import numpy as np
import torch
from shared.contracts import validate_image, validate_mask

def resolve_device(device):
    device = torch.device(device)
    if device.type == "cuda" and (not torch.cuda.is_available() or
                                  (device.index is not None and device.index >= torch.cuda.device_count())):
        raise RuntimeError(f"Requested accelerator is unavailable: {device}")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device: {device}")
    return device


def image_batch(images, device):
    tensor = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()
    return tensor.to(device=device, dtype=torch.float32).div_(255)


def tile_starts(length, tile_size, stride):
    last = length - tile_size
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


class TiledPredictor:
    def __init__(self, model, device, config):
        self.model = model
        self.device = device
        self.tile_size = config["tile_size"]
        self.stride = config["tile_stride"]
        self.batch_size = config["inference_batch_size"]
        self.threshold = config["threshold"]
        self.min_area = config.get("min_area", 0)
        axis_weights = np.maximum(np.hanning(self.tile_size), 0.1).astype(np.float32)
        self.weights = np.outer(axis_weights, axis_weights)

    @torch.inference_mode()
    def predict(self, image, *, prompt=None):
        validate_image(image)
        if prompt is not None:
            raise ValueError("Model uses prompt=None")
        height, width = image.shape[:2]
        tile = self.tile_size
        padded = np.pad(image, ((0, max(0, tile - height)), (0, max(0, tile - width)), (0, 0)),
                        mode="edge")
        shape = padded.shape[:2]
        coordinates = list(product(*(tile_starts(side, tile, self.stride) for side in shape)))
        probability_sum = np.zeros(shape, dtype=np.float32)
        weight_sum = np.zeros(shape, dtype=np.float32)
        for index in range(0, len(coordinates), self.batch_size):
            positions = coordinates[index:index + self.batch_size]
            patches = [padded[y:y + tile, x:x + tile] for y, x in positions]
            logits = self.model(image_batch(patches, self.device))
            probabilities = logits.sigmoid()[:, 0].float().cpu().numpy()
            if not np.isfinite(probabilities).all():
                raise RuntimeError("Model returned non-finite probabilities")
            for (y, x), values in zip(positions, probabilities, strict=True):
                region = np.s_[y:y + tile, x:x + tile]
                probability_sum[region] += values * self.weights
                weight_sum[region] += self.weights
        probabilities = probability_sum[:height, :width] / weight_sum[:height, :width]
        mask = (probabilities >= self.threshold).astype(np.uint8)
        if np.count_nonzero(mask) < self.min_area:
            mask = np.zeros_like(mask)
        validate_mask(mask, (height, width))
        return mask
