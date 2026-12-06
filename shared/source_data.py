"""Decode the pinned medical archives with the original Phase 00 rules."""

import io
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat


def imread(archive, member):
    with Image.open(io.BytesIO(archive.read(member))) as image:
        return np.array(image)


def binary_mask(raw):
    if raw.ndim != 2 or not np.isin(raw, [0, 1, 255]).all():
        raise ValueError("Mask is not a supported 2-D binary mask")
    return raw.astype(bool), np.ones(raw.shape, dtype=bool)


def fluid_mask(raw):
    valid = np.isfinite(raw)
    values = raw[valid]
    if np.isinf(raw).any() or (values < 0).any() or (values != np.floor(values)).any():
        raise ValueError("Unexpected Duke manual fluid values")
    return valid & (raw > 0), valid


def load_duke(archive, member, fields):
    return loadmat(io.BytesIO(archive.read(member)), variable_names=fields)


def read_chase(archive, row):
    sample = row["image_id"]
    if row["annotation_ref"] != f"{sample}_1stHO.png" or row["secondary_annotation_ref"] != f"{sample}_2ndHO.png":
        raise ValueError(f"Unexpected observer mapping: {sample}")
    image = imread(archive, row["image_ref"])
    mask, valid = binary_mask(imread(archive, row["annotation_ref"]))
    return image, mask, valid


def duke_reader(archive, rows):
    expected = defaultdict(set)
    for row in rows:
        expected[row["patient_id"]].add(int(row["view_index"]) - 1)

    @lru_cache(maxsize=1)
    def volume(member, patient):
        names = ["images", "manualFluid1", "manualFluid2", "manualLayers1", "manualLayers2"]
        data = load_duke(archive, member, names)
        if any(set(np.flatnonzero(np.any(np.isfinite(data[key]), axis=(0, 1)))) != expected[patient]
               for key in names[1:]):
            raise ValueError(f"Annotated slice indexes differ from Phase 00: {patient}")
        return data["images"], data["manualFluid1"]

    def read(row):
        member, _ = row["image_ref"].split("::", 1)
        patient, index = row["patient_id"], int(row["view_index"])
        if (Path(member).name != f"Subject_{patient}.mat" or
                row["image_ref"] != f"{member}::images[:,:,{index}]" or
                row["annotation_ref"] != f"{member}::manualFluid1[:,:,{index}]"):
            raise ValueError(f"Unexpected manual reference: {row['image_id']}")
        images, fluid = volume(member, patient)
        mask, valid = fluid_mask(fluid[:, :, index - 1])
        return images[:, :, index - 1], mask, valid

    return read


