"""Rebuild the frozen PNGs from separately obtained, pinned raw archives."""

import csv
import hashlib
import io
import json
import re
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image

from shared.dataset import PINNED_FILES, RELEASES, read_manifest, release_pins, sha256, verify
from shared.paths import ROOT, task_root
from shared.source_data import binary_mask, duke_reader, imread, read_chase

ARCHIVES = {
    "chase_db1": ("CHASEDB1.zip", "CHASE_DB1"),
    "duke_dme": ("2015_BOE_Chiu2.zip", "Duke_DME"),
    "ultrasound": ("ultrasound-nerve-segmentation.zip", "Ultrasound_Nerve"),
}


def _archive(task, raw, *, legacy):
    filename, old = ARCHIVES[task]
    candidates = [raw / task / filename, raw / filename]
    if legacy:
        candidates.append(ROOT / "datasets" / old / "raw" / filename)
    for path in candidates:
        if path.is_file():
            return path
    source = json.loads((RELEASES / task / "dataset_meta.json").read_bytes())["source_url"]
    raise FileNotFoundError(f"Place the legally obtained archive at {candidates[0]} (source: {source})")


def _encode(pixels):
    stream = io.BytesIO()
    Image.fromarray(pixels).save(stream, format="PNG", compress_level=3)
    return stream.getvalue()


def _ultrasound_members(archive, rows, packaged, meta):
    path = packaged / "excluded_samples.csv"
    if sha256(path) != meta["excluded_samples_sha256"]:
        raise ValueError("Ultrasound exclusion checksum differs from the release")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        exclusions = list(csv.DictReader(stream))
    kept = {row["sample_id"] for row in rows}
    excluded = {row["sample_id"] for row in exclusions}
    if len(excluded) != len(exclusions) or kept & excluded or len(kept) != 5558 or len(excluded) != 77:
        raise ValueError("Ultrasound frozen exclusions do not reconcile")
    expected = {f"train/{sid}{suffix}.tif" for sid in kept | excluded for suffix in ("", "_mask")}
    actual = [name for name in archive.namelist() if re.fullmatch(r"train/\d+_\d+(?:_mask)?\.tif", name)]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError("Ultrasound annotated train archive differs from the frozen selection")
    if any(row["sample_id"].split("_")[0] != row["patient_id"] for row in rows + exclusions):
        raise ValueError("Ultrasound subject prefix differs from the frozen mapping")


def _source_rows(task, archive, rows, packaged, meta):
    if task == "ultrasound":
        _ultrasound_members(archive, rows, packaged, meta)
        for row in rows:
            stem = f'train/{row["sample_id"]}'
            mask, valid = binary_mask(imread(archive, stem + "_mask.tif"))
            yield row, imread(archive, stem + ".tif"), mask, valid
    elif task == "chase_db1":
        for row in rows:
            sid = row["sample_id"]
            match = re.fullmatch(r"Image_(\d{2})[LR]", sid)
            if not match or match[1] != row["patient_id"]:
                raise ValueError(f"Incorrect CHASE_DB1 eye pairing: {sid}")
            refs = dict(image_id=sid, image_ref=sid + ".jpg", annotation_ref=sid + "_1stHO.png",
                        secondary_annotation_ref=sid + "_2ndHO.png")
            yield row, *read_chase(archive, refs)
    else:
        members = {PurePosixPath(name).name: name for name in archive.namelist() if name.endswith(".mat")}
        refs = []
        for row in rows:
            match = re.fullmatch(r"Subject_(\d{2})_B(\d+)", row["sample_id"])
            if not match or match[1] != row["patient_id"]:
                raise ValueError(f"Incorrect Duke DME subject/index: {row['sample_id']}")
            index = int(match[2])
            base = members[f"Subject_{match[1]}.mat"]
            refs.append(dict(image_id=row["sample_id"], patient_id=match[1], view_index=index,
                             image_ref=f"{base}::images[:,:,{index}]", annotation_ref=f"{base}::manualFluid1[:,:,{index}]"))
        read = duke_reader(archive, refs)
        for row, ref in zip(rows, refs, strict=True):
            yield row, *read(ref)


def prepare_dataset(task, raw, destination, *, check_only=False, legacy=True):
    """Validate or materialize one exact release. Never overwrite an existing root."""
    packaged = RELEASES / task
    pins = release_pins(task)
    rows, hashes, proof = read_manifest(packaged, task, pins=pins)
    target = task_root(destination, task)
    if target.exists() and not check_only:
        return verify(target, task, pins=pins)
    meta = json.loads((packaged / "dataset_meta.json").read_bytes())
    path = _archive(task, raw, legacy=legacy)
    if sha256(path) != meta.get("raw_archive_sha256", meta.get("raw_sha256")):
        raise ValueError(f"Original archive SHA256 mismatch: {path.name}")

    stage = None
    if not check_only:
        target.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f".{task}-prepare-", dir=target.parent))
        (stage / "images").mkdir()
        (stage / "masks").mkdir()
    with ZipFile(path) as archive:
        for row, image, mask, valid in _source_rows(task, archive, rows, packaged, meta):
            shape = int(row["height"]), int(row["width"])
            if (image.dtype != np.uint8 or image.shape[:2] != shape or mask.shape != shape or not valid.all()
                    or bool(mask.any()) != (row["has_foreground"] == "1")):
                raise ValueError(f"Invalid source image or annotation: {row['sample_id']}")
            for field, pixels in (("image_path", image), ("mask_path", mask.astype(np.uint8) * 255)):
                raw_png = _encode(pixels)
                relative = row[field]
                if hashlib.sha256(raw_png).hexdigest() != hashes[relative]:
                    raise ValueError(f"Rebuilt PNG differs from the release: {relative}. Check the pinned Pillow build.")
                if stage:
                    (stage / relative).write_bytes(raw_png)
    if stage:
        for name in PINNED_FILES:
            shutil.copyfile(packaged / name, stage / name)
        if task == "ultrasound":
            shutil.copyfile(packaged / "excluded_samples.csv", stage / "excluded_samples.csv")
        result = verify(stage, task, pins=pins)
        if target.exists():
            raise FileExistsError(f"Existing dataset preserved: {target}")
        stage.rename(target)
        return result
    return {**proof, "status": "REBUILD_VERIFIED"}
