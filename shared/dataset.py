"""Frozen sample lookup and exact dataset verification, shared by all models."""

import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from shared.contracts import SPEC_VERSION, TASK_IDS, validate_image, validate_mask
from shared.paths import ROOT, data_root, task_root

SPLITS = ("train", "val", "test")
PINNED_FILES = ("dataset_meta.json", "splits.csv", "dataset_files.sha256")
FIELDS = {"sample_id", "patient_id", "image_path", "mask_path", "split", "height", "width", "has_foreground"}
DIGEST = re.compile(r"[a-f0-9]{64}")
SAFE_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*")
RELEASES = ROOT / "datasets/releases"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _relative_png(relative, directory):
    path = PurePosixPath(relative)
    if (path.as_posix() != relative or len(path.parts) < 2 or path.parts[0] != directory
            or any(not SAFE_ID.fullmatch(part) or part.endswith(".") for part in path.parts)
            or path.suffix != ".png"):
        raise ValueError(f"Invalid {directory} path: {relative!r}")
    return path


def dataset_path(root, relative, directory):
    root = Path(root).resolve(strict=True)
    path = (root / _relative_png(relative, directory)).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"File is outside dataset or not a regular file: {relative}")
    return path


def read_samples(root, split=None):
    """Return manifest rows in release order and reject patient leakage."""
    if split is not None and split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    with (Path(root) / "splits.csv").open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not FIELDS.issubset(reader.fieldnames) or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Invalid splits.csv header")
        samples, patients, rows = set(), {}, []
        for row in reader:
            sample, patient, split_name = row["sample_id"], row["patient_id"], row["split"]
            shape = int(row["height"]), int(row["width"])
            if (not SAFE_ID.fullmatch(sample) or sample.endswith(".") or sample.lower() in samples
                    or not patient.strip() or split_name not in SPLITS or min(shape) < 1
                    or row["has_foreground"] not in ("0", "1") or None in row):
                raise ValueError(f"Invalid manifest row: {sample!r}")
            samples.add(sample.lower())
            if patients.setdefault(patient, split_name) != split_name:
                raise ValueError(f"Patient crosses splits: {patient}")
            _relative_png(row["image_path"], "images")
            _relative_png(row["mask_path"], "masks")
            if split in (None, split_name):
                rows.append(row)
    return rows


def _png(path, shape, modes):
    with Image.open(path) as im:
        if im.format != "PNG" or im.mode not in modes or im.size != shape[::-1]:
            raise ValueError(f"Invalid format, mode or shape: {path.name}")
        return np.array(im)


def load_sample(root, sample):
    """Load an original-space RGB uint8 image and reference mask with values 0/1."""
    shape = int(sample["height"]), int(sample["width"])
    image = _png(dataset_path(root, sample["image_path"], "images"), shape, {"L", "RGB"})
    gt = _png(dataset_path(root, sample["mask_path"], "masks"), shape, {"L"})
    if not np.isin(gt, (0, 255)).all() or bool(gt.any()) != (sample["has_foreground"] == "1"):
        raise ValueError(f"Invalid mask values or foreground flag: {sample['sample_id']}")
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    mask = (gt != 0).astype(np.uint8)
    validate_image(image)
    validate_mask(mask, shape)
    return image, mask


def release_pins(task):
    if task not in TASK_IDS:
        raise ValueError(f"Unknown task: {task}")
    index = json.loads((RELEASES / "index.json").read_text(encoding="utf-8"))
    return index[task]["hashes"]


def read_manifest(root, task_id, *, pins, candidate=False):
    """Check metadata, sample grouping, file-list coverage and published hashes."""
    root = Path(root).resolve(strict=True)
    if set(pins) != set(PINNED_FILES):
        raise ValueError("All three published digests are required")
    for filename in PINNED_FILES:
        pinned = pins[filename]
        if not DIGEST.fullmatch(pinned) or sha256(root / filename) != pinned:
            raise ValueError(f"Release SHA256 does not match: {filename}")
    meta = json.loads((root / PINNED_FILES[0]).read_text(encoding="utf-8-sig"))
    if meta["task_id"] != task_id or str(meta["spec_version"]) != SPEC_VERSION or not meta["dataset_version"]:
        raise ValueError("Dataset version, task or spec is inconsistent")
    is_candidate = ("candidate" in meta.get("release_status", "").lower()
                    or "candidate" in meta["dataset_version"].lower())
    if is_candidate != candidate:
        raise ValueError("Candidate data requires explicit candidate verification and cannot pass formal sync")
    if meta["splits_sha256"] != pins["splits.csv"] or meta["dataset_files_sha256"] != pins["dataset_files.sha256"]:
        raise ValueError("Digests declared by metadata disagree with release")

    hashes = {}
    previous = ""
    for line in (root / "dataset_files.sha256").read_text(encoding="utf-8").splitlines():
        digest, separator, path = line.partition("  ")
        if not separator or not DIGEST.fullmatch(digest) or path <= previous:
            raise ValueError(f"Unsorted, repeated, or invalid file digest entry: {path!r}")
        hashes[path] = digest
        previous = path

    rows = read_samples(root)
    referenced = {row[field] for row in rows for field in ("image_path", "mask_path")}
    if referenced != set(hashes) or len(referenced) != 2 * len(rows):
        raise ValueError("File digest list coverage differs from splits.csv")
    counts = defaultdict(lambda: [0, set(), 0, set()])
    for row in rows:
        totals = counts[row["split"]]
        totals[0] += 1
        totals[1].add(row["patient_id"])
        if row["has_foreground"] == "1":
            totals[2] += 1
            totals[3].add(row["patient_id"])
    if set(counts) != set(SPLITS) or any(not totals[3] for totals in counts.values()):
        raise ValueError("Each split must contain a positive patient")
    actual = {split: dict(n_samples=n, n_patients=len(p), n_positive_samples=pos, n_positive_patients=len(pp))
              for split, (n, p, pos, pp) in counts.items()}
    declared = meta["split_counts"]
    if set(declared) != set(SPLITS) or any(declared[split].get(key) != value
        for split, totals in actual.items() for key, value in totals.items() if key != "n_positive_patients"):
        raise ValueError(f"Metadata counts mismatch: computed {actual}")
    for split, totals in actual.items():
        if declared[split].get("n_positive_patients", totals["n_positive_patients"]) != totals["n_positive_patients"]:
            raise ValueError(f"Metadata positive patient count mismatch: {split}")
    proof = dict(status="MANIFEST_VERIFIED", task_id=task_id, dataset_version=meta["dataset_version"],
                 hashes=pins, png_files=len(hashes), split_counts=actual)
    return rows, hashes, proof


def verify(root, task_id, *, pins, candidate=False):
    rows, hashes, proof = read_manifest(root, task_id, pins=pins, candidate=candidate)
    for row in rows:
        for field, directory in (("image_path", "images"), ("mask_path", "masks")):
            relative = row[field]
            if sha256(dataset_path(root, relative, directory)) != hashes[relative]:
                raise ValueError(f"SHA256 mismatch: {relative}")
        load_sample(root, row)
    return {**proof, "status": "CANDIDATE_VERIFIED" if candidate else "PASS"}


class FrozenDataset:
    """Sequence of image, mask and metadata tuples for one task and split."""

    def __init__(self, task_id, split, root=None):
        if task_id not in TASK_IDS:
            raise ValueError(f"Unknown task: {task_id}")
        self.root = task_root(data_root(root), task_id)
        self.samples = read_samples(self.root, split)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples[index]
        image, mask = load_sample(self.root, row)
        return image, mask, row.copy()
