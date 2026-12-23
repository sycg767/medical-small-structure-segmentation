"""MedSAM ViT-B adapted to the team's original-space Prompt interface."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from shared.contracts import TASK_IDS, Prompt, validate_image, validate_mask, validate_prompt
from shared.paths import weight_path

ROOT = Path(__file__).resolve().parents[2]


def read_config(task_id, config_path=None):
    if task_id not in TASK_IDS:
        raise ValueError(f"Unsupported MedSAM task: {task_id}")
    path = Path(config_path) if config_path is not None else ROOT / f"configs/medsam_{task_id}.json"
    if not path.is_absolute():
        path = ROOT / path
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    if (str(config["spec_version"]) != "1.3" or config["model_id"] != "medsam"
            or config["task_id"] != task_id or config["input_size_or_patch"] != 1024):
        raise ValueError(f"Wrong MedSAM configuration for {task_id}: {path.name}")
    if not 0.0 < config["threshold"] < 1.0:
        raise ValueError("MedSAM threshold must be between 0 and 1")
    return config


def scale_boxes(boxes, shape):
    height, width = shape
    return np.asarray(boxes, dtype=np.float32) / np.array([width, height, width, height], np.float32) * 1024


class MedSAMPredictor:
    def __init__(self, model, device, threshold):
        self.model = model
        self.device = device
        self.threshold = threshold

    def predict(self, image: np.ndarray, *, prompt: Prompt | None = None) -> np.ndarray:
        return self.predict_many(image, (prompt,))[0]

    def predict_many(self, image: np.ndarray, prompts: tuple[Prompt | None, ...]) -> tuple[np.ndarray, ...]:
        """Evaluate prompt alternatives with one image encoding."""
        validate_image(image)
        shape = image.shape[:2]
        unique_boxes = {}
        for prompt in prompts:
            if prompt is None:
                raise ValueError("MedSAM requires a box prompt")
            validate_prompt(prompt, shape)
            unique_boxes.update(dict.fromkeys(prompt.boxes))
        if not unique_boxes:
            return tuple(np.zeros(shape, dtype=np.uint8) for _ in prompts)

        import torch
        from skimage.transform import resize
        from torch.nn.functional import interpolate

        # Use the official release preprocessing and probability interpolation.
        resized = resize(image, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True).astype(np.uint8)
        low, high = float(resized.min()), float(resized.max())
        normalized = (resized.astype(np.float32) - low) / max(high - low, 1e-8)
        tensor = torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0).to(self.device)
        boxes = torch.as_tensor(scale_boxes(tuple(unique_boxes), shape), device=self.device)
        with torch.inference_mode():
            embedding = self.model.image_encoder(tensor)
            dense_pe = self.model.prompt_encoder.get_dense_pe()
            for coords, box in zip(unique_boxes, boxes):
                sparse, dense = self.model.prompt_encoder(points=None, boxes=box.view(1, 1, 4), masks=None)
                logits, _ = self.model.mask_decoder(
                    image_embeddings=embedding, image_pe=dense_pe,
                    sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=False,
                )
                probability = interpolate(logits.sigmoid(), size=shape, mode="bilinear", align_corners=False)
                unique_boxes[coords] = (probability[0, 0] > self.threshold).cpu().numpy().astype(np.uint8)

        masks = []
        for prompt in prompts:
            mask = np.zeros(shape, dtype=np.uint8)
            for box in prompt.boxes:
                mask |= unique_boxes[box]
            validate_mask(mask, shape)
            masks.append(mask)
        return tuple(masks)


def load_model(*, task_id: str, device: str, checkpoint_path: str | Path | None = None,
               config_path: str | Path | None = None):
    config = read_config(task_id, config_path)
    if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device):
        raise ValueError(f"Unsupported device: {device}")
    path = weight_path(checkpoint_path or config["checkpoint_path"])
    if not path.is_file():
        raise FileNotFoundError(f"Missing MedSAM checkpoint: {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != config["checkpoint_sha256"]:
        raise ValueError("MedSAM checkpoint SHA256 does not match the task configuration")

    import torch
    from segment_anything import sam_model_registry

    target = torch.device(device)
    if target.type == "cuda" and (not torch.cuda.is_available()
            or target.index is not None and target.index >= torch.cuda.device_count()):
        raise ValueError(f"PyTorch does not support requested device: {device}")
    model = sam_model_registry["vit_b"]()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return MedSAMPredictor(model.eval().to(target), target, config["threshold"])
