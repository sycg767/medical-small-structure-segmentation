"""Public v1.3 inference contract, no model dependencies."""
from dataclasses import dataclass
from typing import Literal, Protocol
import numpy as np

SPEC_VERSION = '1.3'
TASK_IDS = ('chase_db1', 'duke_dme', 'ultrasound')
MODEL_IDS = ('otsu', 'adaptive_threshold', 'unet', 'swin_unet', 'medsam')

@dataclass(frozen=True)
class Prompt:
    boxes: tuple[tuple[int, int, int, int], ...]
    source: Literal['manual', 'auto', 'oracle']

class Predictor(Protocol):
    def predict(self, image: np.ndarray, *, prompt: Prompt | None = None) -> np.ndarray: ...

def validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3 or min(image.shape[:2]) < 1:
        raise ValueError('image must be nonempty RGB uint8 HxWx3')

def validate_mask(mask: np.ndarray, shape: tuple[int, int] | None = None) -> None:
    if not isinstance(mask, np.ndarray) or mask.dtype != np.uint8 or mask.ndim != 2 or min(mask.shape) < 1:
        raise ValueError('mask must be nonempty uint8 HxW')
    if shape is not None and mask.shape != tuple(shape):
        raise ValueError('mask shape mismatch')
    if np.any(mask > 1):
        raise ValueError('mask values must be 0 or 1')

def validate_prompt(prompt: Prompt, shape: tuple[int, int]) -> None:
    if not isinstance(prompt, Prompt) or prompt.source not in ('manual', 'auto', 'oracle') or not isinstance(prompt.boxes, tuple):
        raise ValueError('invalid Prompt')
    if not prompt.boxes and prompt.source != 'auto':
        raise ValueError('manual/oracle requires a box')
    h, w = shape
    for box in prompt.boxes:
        if not isinstance(box, tuple) or len(box) != 4 or any(not isinstance(x, (int, np.integer)) or isinstance(x, (bool, np.bool_)) for x in box):
            raise ValueError('box must contain 4 integer coordinates')
        x0,y0,x1,y1 = box
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError('box outside original image or empty')
