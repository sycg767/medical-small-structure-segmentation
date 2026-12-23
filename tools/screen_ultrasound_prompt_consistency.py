"""Screen image-only prompt stability variants on ultrasound validation images."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models.medsam.learned_prompts import input_pixels, propose
from models.medsam.ultrasound_prompt_v2 import normalized_boxes, present_score, proposal_crops
from shared.dataset import read_manifest, release_pins, sha256
from shared.paths import data_root, task_root
from tools.run_medsam_ultrasound import write_json
from tools.train_ultrasound_prompt_v2 import DEVICE, TASK
from tools.validate_medsam_learned_prompts import read_verified
from tools.validate_ultrasound_prompt_v2 import geometry, localization_summary, verify_models

TRANSFORMS = ((0, -6), (0, 6), (-4, 0), (4, 0))
LOCATIONS = ("mean_box", "median_box", "ensemble_box")
SCORES = ("mean_consensus", "stability", "ensemble_heat")


def reflect_shift(tensor, dy, dx):
    h, w = tensor.shape[-2:]
    border = max(abs(dy), abs(dx))
    if not border:
        return tensor
    expanded = F.pad(tensor, (border,) * 4, mode="reflect")
    return expanded[..., border - dy:border - dy + h, border - dx:border - dx + w]


def consistency(reference, x):
    base = reference(x)[0].sigmoid()
    flips = reference(x.flip(-1))[0].sigmoid().flip(-1)
    maps = [base, flips]
    for dy, dx in TRANSFORMS:
        shifted = reference(reflect_shift(x, dy, dx))[0].sigmoid()
        maps.append(reflect_shift(shifted, -dy, -dx))
    scores = torch.stack([present_score(heat) for heat in maps]).mean(0)
    collection = torch.stack(maps)
    mean = collection.mean(0)
    peak = present_score(mean)
    stability = peak * (peak / scores.clamp_min(1e-6)).clamp(max=1).square()
    return mean, collection.median(dim=0).values, peak, stability


def main(directory):
    cfg = json.loads((directory / "config.json").read_bytes())
    meta = json.loads((directory / "train_meta.json").read_bytes())
    prior = directory / "validation_proposals.json"
    original = json.loads(prior.read_bytes())
    ref, updated, verifier = verify_models(directory, cfg, meta)
    ref.to(DEVICE)
    torch.set_num_threads(4)
    dataset = task_root(data_root(), TASK)
    rows, hashes, release = read_manifest(dataset, TASK, pins=release_pins(TASK))
    if cfg["release_hashes"] != release["hashes"]:
        raise ValueError("Unexpected ultrasound release")
    val = [row for row in rows if row["split"] == "val"]
    with ThreadPoolExecutor(max_workers=6) as pool, torch.inference_mode():
        for start in range(0, len(val), 24):
            batch = val[start:start + 24]
            data = list(pool.map(lambda row: read_verified(dataset, row, hashes), batch))
            x = torch.from_numpy(np.stack([input_pixels(image) for image, _ in data]))[:, None].to(DEVICE).float() / 255
            mean, middle, consensus, stability = consistency(ref, x)
            ensemble = mean * 0.75 + updated(x)[0].sigmoid() * 0.25
            maps = [heat[:, 0].cpu().numpy() for heat in (mean, middle, ensemble)]
            shared = list(zip(consensus.tolist(), stability.tolist(), present_score(ensemble).tolist()))
            all_normalized, parents, selected = [], [], []
            for i, (row, (image, gt)) in enumerate(zip(batch, data)):
                sid = row["sample_id"]
                boxes = [propose(heat[i], image.shape[:2], padding=0.04, max_boxes=1,
                                 fallback_size=cfg["fallback_size"]).boxes[0] for heat in maps]
                all_normalized.extend(normalized_boxes(boxes, image.shape[:2]))
                parents.extend([i] * len(boxes))
                selected.append((sid, gt, boxes))
            norm = torch.tensor(all_normalized, dtype=torch.float32, device=DEVICE)
            probabilities = verifier(proposal_crops(x[parents], norm), norm).sigmoid().tolist()
            for i, (sid, gt, boxes) in enumerate(selected):
                common = dict(zip(SCORES, shared[i]))
                for item in original[sid]["variants"].values():
                    item.update(common)
                for j, (name, box) in enumerate(zip(LOCATIONS, boxes)):
                    value = probabilities[i * len(LOCATIONS) + j]
                    original[sid]["variants"][name] = dict(box=box, geometry=geometry(box, gt), verifier=value,
                        heat=common["ensemble_heat"], combined=float(np.sqrt(value * common["mean_consensus"])), **common)
    write_json(directory / "consistency_proposals.json", original)
    write_json(directory / "consistency_provenance.json", dict(split="val", transforms=list(TRANSFORMS),
        input_proposals_sha256=sha256(prior), screen_source_sha256=sha256(__file__), validation_samples=len(val)))
    print(f"Screened consistency on {len(val)} validation images", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory.resolve(strict=True))
