"""Run real MedSAM predictions on three original local development images."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from models.medsam.adapter import load_model, scale_boxes
from shared.contracts import Prompt, SPEC_VERSION, validate_mask
from shared.dataset import FrozenDataset, sha256

ROOT = Path(__file__).resolve().parents[1]


def dev_image(task):
    image, _, row = FrozenDataset(task, "train")[0]
    return image, row["image_path"]


def expect_error(action, exception):
    try:
        action()
    except exception as error:
        return str(error)
    raise RuntimeError(f"Expected {exception.__name__}")


def smoke(output, device, threads):
    import torch
    torch.set_num_threads(threads)
    tasks = ("chase_db1", "duke_dme", "ultrasound")
    output.mkdir(parents=True, exist_ok=False)
    for task in tasks:
        start = time.perf_counter()
        predictor = load_model(task_id=task, device=device)
        load_s = time.perf_counter() - start
        image, source = dev_image(task)
        if image.ndim == 2:
            image = np.repeat(image[:, :, None], 3, axis=2)
        height, width = image.shape[:2]
        original_hash = hashlib.sha256(image.tobytes()).hexdigest()
        cases = {
            "no_prompt": expect_error(lambda: predictor.predict(image), ValueError),
            "out_of_bounds": expect_error(lambda: predictor.predict(image, prompt=Prompt(((0, 0, width + 1, height),), "manual")), ValueError),
            "missing_weight": expect_error(lambda: load_model(task_id=task, device=device,
                                           checkpoint_path=output.resolve() / "missing.pth"), FileNotFoundError),
        }
        empty = predictor.predict(image, prompt=Prompt((), "auto"))
        validate_mask(empty, (height, width))
        if empty.any() or not np.allclose(scale_boxes(((0, 0, width, height),), (height, width)), [[0, 0, 1024, 1024]]):
            raise RuntimeError("Zero-candidate or coordinate scaling check failed")
        boxes = ((width // 4, height // 4, width * 3 // 4, height * 3 // 4),)
        if task == "chase_db1":
            boxes += ((0, 0, width // 3, height // 3),)
        if device.startswith("cuda"):
            torch.cuda.synchronize(predictor.device)
            torch.cuda.reset_peak_memory_stats(predictor.device)
        start = time.perf_counter()
        prediction = predictor.predict(image, prompt=Prompt(boxes, "auto"))
        if device.startswith("cuda"):
            torch.cuda.synchronize(predictor.device)
        inference_ms = (time.perf_counter() - start) * 1000
        validate_mask(prediction, (height, width))
        if hashlib.sha256(image.tobytes()).hexdigest() != original_hash:
            raise RuntimeError("Input was modified")
        path = output / f"{task}_prediction.png"
        Image.fromarray(prediction * 255).save(path)
        record = dict(task_id=task, status="PASS", protocol="development_fixed_boxes_no_gt", input_ref=source,
                      shape=[height, width], dtype=str(prediction.dtype), mask_values=np.unique(prediction).tolist(),
                      prediction_sha256=sha256(path), input_unchanged=True, boxes=boxes,
                      boxes_1024=scale_boxes(boxes, (height, width)).tolist(), zero_candidate=True,
                      errors_verified=cases, foreground_pixels=int(prediction.sum()), device=device,
                      torch_version=str(torch.__version__), shared_version=SPEC_VERSION,
                      config_sha256=sha256(ROOT / f"configs/medsam_{task}.json"), precision="float32",
                      batch_size=1, warmup=0, torch_threads=threads, load_s=load_s, inference_ms=inference_ms,
                      cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(predictor.device)
                      if device.startswith("cuda") else None)
        with (output / f"{task}.json").open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2)
        print(json.dumps(record), flush=True)
        del predictor


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    smoke(args.output, args.device, args.threads)
