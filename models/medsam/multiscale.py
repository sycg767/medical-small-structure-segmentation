"""MedSAM inference on the original image and overlapping high-resolution box crops."""

import numpy as np
import torch
import torch.nn.functional as F
from skimage.transform import resize

from models.medsam.adapter import load_model as load_base, read_config, scale_boxes
from shared.contracts import Prompt, validate_image, validate_mask, validate_prompt


def crop_geometry(shape, box, margin):
    h, w = shape
    x, y, r, b = box
    dx, dy = round((r-x)*margin), round((b-y)*margin)
    left, top = max(0, x-dx), max(0, y-dy)
    rect = left, top, min(w, r+dx), min(h, b+dy)
    return rect, (x-left, y-top, r-left, b-top)


def project_context(embedding, shape, rect):
    """Map local patch centers to original normalized pixel coordinates."""
    h, w = shape
    x, y, r, b = rect
    oh, ow = embedding.shape[-2:]
    ys = (torch.arange(oh, device=embedding.device) + .5) * ((b-y)/oh) + y
    xs = (torch.arange(ow, device=embedding.device) + .5) * ((r-x)/ow) + x
    yy, xx = torch.meshgrid(ys * (2/h) - 1, xs * (2/w) - 1, indexing="ij")
    grid = torch.stack((xx, yy), -1).unsqueeze(0)
    return F.grid_sample(embedding.float(), grid, align_corners=False, padding_mode="border")


def feather(h, w):
    # Give the centers of overlapping crops more weight without leaving uncovered borders.
    return np.maximum(.05, np.outer(np.hanning(h), np.hanning(w))).astype(np.float32)


def encode_input(image, device):
    pixels = resize(image, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True).astype(np.uint8)
    x = (pixels.astype(np.float32) - float(pixels.min())) / max(float(pixels.max()-pixels.min()), 1e-8)
    return torch.from_numpy(x).permute(2, 0, 1)[None].to(device)


def decode_probability(sam, embedding, boxes, shape):
    pe = sam.prompt_encoder.get_dense_pe()
    probs = []
    for box in torch.as_tensor(scale_boxes(boxes, shape), device=embedding.device):
        sparse, dense = sam.prompt_encoder(points=None, boxes=box.view(1, 1, 4), masks=None)
        logits, _ = sam.mask_decoder(image_embeddings=embedding, image_pe=pe,
                                    sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                    multimask_output=False)
        probs.append(F.interpolate(logits.sigmoid(), size=shape, mode="bilinear", align_corners=False))
    return torch.stack(probs).amax(0)[0, 0].cpu().numpy()


@torch.no_grad()
def probabilities(sam, image, prompt, policy, prepared=None):
    shape = image.shape[:2]
    validate_image(image)
    validate_prompt(prompt, shape)
    if not prompt.boxes:
        return np.zeros(shape, np.float32), None
    device = next(sam.parameters()).device
    x = encode_input(image, device) if prepared is None else prepared.to(device)
    full = sam.image_encoder(x)
    base = decode_probability(sam, full, prompt.boxes, shape)
    if not policy["tiles"]:
        return base, None
    total = np.zeros_like(base)
    weights = np.zeros_like(base)
    for box in prompt.boxes:
        rect, local_box = crop_geometry(shape, box, policy["margin"])
        x0, y0, x1, y1 = rect
        area = np.s_[y0:y1, x0:x1]
        local = sam.image_encoder(encode_input(image[area], device))
        ctx = project_context(full, shape, rect)
        fused = torch.lerp(local, ctx, policy["context"])
        p = decode_probability(sam, fused, [local_box], image[area].shape[:2])
        weight = feather(*p.shape)
        total[area] += p * weight
        weights[area] += weight
    return base, np.divide(total, weights, out=base.copy(), where=weights > 0)


def combine(base, local, weight):
    return base if local is None else (1-weight) * base + weight * local


class MultiScalePredictor:
    def __init__(self, base, policy):
        self.base = base
        self.policy = policy

    def predict(self, image: np.ndarray, *, prompt: Prompt | None = None) -> np.ndarray:
        if prompt is None:
            raise ValueError("A box prompt is required")
        pair = probabilities(self.base.model, image, prompt, self.policy)
        mask = (combine(*pair, self.policy["tile_weight"]) > self.base.threshold).astype(np.uint8)
        validate_mask(mask, image.shape[:2])
        return mask


def load_model(*, task_id, device, checkpoint_path=None, config_path=None):
    cfg = read_config(task_id, config_path)
    base = load_base(task_id=task_id, device=device, checkpoint_path=checkpoint_path, config_path=config_path)
    return MultiScalePredictor(base, cfg["inference_policy"])
