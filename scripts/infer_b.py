"""One local RGB image to one original-size 0/255 PNG. Never overwrite an existing file."""
import argparse
import importlib
from pathlib import Path

import numpy as np
from PIL import Image

import sys
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.member_b import MODEL_IDS, TASK_IDS
from shared.contracts import validate_mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODEL_IDS, required=True)
    p.add_argument("--task", choices=TASK_IDS, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.exists():
        p.error("Choose a new PNG path")
    with Image.open(args.image) as im:
        if im.mode not in {"L", "RGB", "RGBA"}:
            p.error("Use a preprocessed 8-bit grayscale or RGB image")
        image = np.array(im.convert("RGB"))
    adapter = importlib.import_module(f"models.{args.model}.adapter")
    net = adapter.load_model(task_id=args.task, device=args.device)
    mask = net.predict(image, prompt=None)
    validate_mask(mask, image.shape[:2])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        Image.fromarray(mask * 255).save(f, format="PNG")
    print(f"Saved {mask.shape[1]}x{mask.shape[0]} mask, foreground={mask.sum()}")


if __name__ == "__main__":
    main()
