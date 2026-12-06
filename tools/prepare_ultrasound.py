"""Rebuild the audited Ultrasound candidate without changing any raw files."""

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import PIL
from PIL import Image

from scripts.audit_phase00 import binary_mask, imread, pixel_hash

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "datasets/Ultrasound_Nerve/raw/ultrasound-nerve-segmentation.zip"
ARCHIVE_HASH = "f8d89d8ce64015ea7c346b2d52f730ea622151b5e46981c913005dfc46b26a99"
SPLIT_FIELDS = (
    "sample_id", "patient_id", "image_path", "mask_path", "split", "height", "width",
    "has_foreground",
)
EXCLUSION_FIELDS = (
    "raw_path", "sample_id", "patient_id", "reason", "image_pixel_sha256",
    "mask_pixel_sha256", "peer_sample_ids", "retained_sample_id",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_pair(archive, row, encodings):
    sample = row["image_id"]
    image = imread(archive, row["image_ref"])
    target, _ = binary_mask(imread(archive, row["annotation_ref"]))
    shape = int(row["height"]), int(row["width"])
    if image.dtype != np.uint8 or image.shape != shape or target.shape != shape:
        raise ValueError(f"Unexpected dimensions or dtype: {sample}")
    if pixel_hash(image) != row["image_pixel_sha256"] or pixel_hash(target.astype(np.uint8)) != row["mask_pixel_sha256"]:
        raise ValueError(f"Pixels do not match the Phase 00 evidence: {sample}")
    transitions = np.flatnonzero(np.diff(np.r_[False, target.ravel(order="F"), False]))
    runs = np.column_stack((transitions[::2] + 1, transitions[1::2] - transitions[::2])).ravel()
    if not np.array_equal(runs, np.fromstring(encodings[sample], sep=" ", dtype=int)):
        raise ValueError(f"Official CSV and TIFF mask disagree: {sample}")
    if np.count_nonzero(target) != int(row["foreground_pixels"]):
        raise ValueError(f"Foreground count disagrees: {sample}")
    return image, target


def reconcile(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["image_pixel_sha256"]].append(row)
    exclusions, group_counts = [], Counter()
    for group in groups.values():
        group.sort(key=lambda row: row["image_id"])
        conflict = len({row["mask_pixel_sha256"] for row in group}) > 1
        retained = "" if conflict else group[0]["image_id"]
        if len(group) > 1:
            group_counts["conflicting" if conflict else "matching"] += 1
        for row in group:
            reason = "include"
            if conflict:
                reason = "exclude_conflicting_exact_duplicate"
            elif row["image_id"] != retained:
                reason = "exclude_redundant_exact_duplicate"
            if reason != row["supervised_use"]:
                raise ValueError(f"Duplicate decision differs from Phase 00: {row['image_id']}")
            if reason != "include":
                exclusions.append(dict(
                    raw_path=row["image_ref"], sample_id=row["image_id"], patient_id=row["patient_id"],
                    reason=reason, image_pixel_sha256=row["image_pixel_sha256"],
                    mask_pixel_sha256=row["mask_pixel_sha256"],
                    peer_sample_ids="|".join(peer["image_id"] for peer in group if peer is not row),
                    retained_sample_id=retained,
                ))
    return sorted(exclusions, key=lambda row: row["sample_id"]), group_counts


def prepare(archive_path, mapping, duplicates, output):
    if output.exists():
        raise FileExistsError(f"Existing output kept: {output}")
    if output.name.lower() == "ultrasound":
        raise ValueError("Choose a separate candidate output directory")
    if sha256(archive_path) != ARCHIVE_HASH:
        raise ValueError("Archive does not match audited SHA256")
    rows = [r for r in read_csv(mapping) if r["dataset"] == "Ultrasound_Nerve"]
    train = sorted((r for r in rows if r["source_split"] == "official_train"), key=lambda r: r["image_id"])
    test = [r for r in rows if r["source_split"] == "official_test"]
    if len(train) != 5635 or len(test) != 5508 or len({r["image_id"] for r in train}) != 5635:
        raise ValueError("Unexpected Phase 00 mapping counts")
    assignments, timelines, split_rows = {}, defaultdict(list), []
    for row in train:
        sample = row["image_id"]
        patient, frame = re.fullmatch(r"(\d+)_(\d+)", sample).groups()
        if (patient != row["patient_id"] or int(frame) != int(row["view_index"])
                or row["patient_id_verified"] != "true" or row["proposed_split"] != row["patient_split"]):
            raise ValueError(f"Invalid subject/frame assignment: {sample}")
        timelines[patient].append(int(frame))
        split = {"train": "train", "validation": "val", "test": "test"}[row["patient_split"]]
        if assignments.setdefault(patient, split) != split:
            raise ValueError(f"Candidate patient leakage: {patient}")
        if row["supervised_use"] == "include":
            split_rows.append(dict(sample_id=sample, patient_id=patient, split=split,
                                   image_path=f"images/{sample}.png", mask_path=f"masks/{sample}.png",
                                   height=int(row["height"]), width=int(row["width"]),
                                   has_foreground=int(int(row["foreground_pixels"]) > 0)))
    if len(assignments) != 47:
        raise ValueError("Unexpected subject count")

    pair_counts = Counter()
    for pair in read_csv(duplicates):
        if pair["dataset"] != "Ultrasound_Nerve" or pair["source_a"] != "official_train" or pair["source_b"] != "official_train":
            continue
        if assignments[pair["patient_a"]] != assignments[pair["patient_b"]]:
            raise ValueError(f"Audited exact/near candidate crosses splits: {pair['image_a']}, {pair['image_b']}")
        if pair["patient_a"] != pair["patient_b"]:
            pair_counts[pair["kind"]] += 1

    exclusions, group_counts = reconcile(train)
    if len(split_rows) != 5558 or len(exclusions) != 77:
        raise ValueError("Candidate exclusions do not reconcile with 5635 input frames")
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    (output / "masks").mkdir()
    hashes = {}
    by_id = {r["sample_id"]: r for r in split_rows}
    with ZipFile(archive_path) as archive:
        actual = [n for n in archive.namelist() if n.lower().endswith((".tif", ".tiff"))]
        expected = {r["image_ref"] for r in rows} | {r["annotation_ref"] for r in train}
        if len(actual) != len(expected) or set(actual) != expected:
            raise ValueError("TIFF filenames differ from the audited mapping")
        with archive.open("train_masks.csv") as stream:
            labels = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))
        encodings = {f'{r["subject"]}_{r["img"]}': r["pixels"].strip() for r in labels}
        if len(encodings) != len(labels) or encodings.keys() != {r["image_id"] for r in train}:
            raise ValueError("Official RLE CSV does not match training TIFF IDs")
        for index, row in enumerate(train, 1):
            image, target = verify_pair(archive, row, encodings)
            if selected := by_id.get(row["image_id"]):
                for path, pixels in ((selected["image_path"], image),
                                     (selected["mask_path"], target.astype(np.uint8) * 255)):
                    Image.fromarray(pixels).save(output / path, format="PNG", compress_level=3)
                    hashes[path] = sha256(output / path)
            if index % 500 == 0:
                print(f"Verified {index}/{len(train)} training pairs", flush=True)

    write_csv(output / "excluded_samples.csv", EXCLUSION_FIELDS, exclusions)
    write_csv(output / "splits.csv", SPLIT_FIELDS, split_rows)
    with (output / "dataset_files.sha256").open("x", encoding="utf-8", newline="\n") as stream:
        for path, digest in sorted(hashes.items()):
            stream.write(f"{digest}  {path}\n")
    counts = {}
    for split in ("train", "val", "test"):
        selected = [r for r in split_rows if r["split"] == split]
        positives = [r for r in selected if r["has_foreground"]]
        counts[split] = dict(n_samples=len(selected), n_patients=len({r["patient_id"] for r in selected}),
                             n_positive_samples=len(positives), n_positive_patients=len({r["patient_id"] for r in positives}))
        if not positives:
            raise ValueError(f"Candidate split lacks positive patients: {split}")
    metadata = dict(
        spec_version="1.3", task_id="ultrasound", release_status="candidate_pending_team_confirmation",
        dataset_version="ultrasound_candidate_v1", split_version="phase00_candidate_v1", split_seed=42,
        split_method="Replay Phase 00 audited patient assignment; no new random split",
        source_url="https://www.kaggle.com/competitions/ultrasound-nerve-segmentation/data",
        citation="Morelia et al., Ultrasound Nerve Segmentation, Kaggle, 2016",
        license_or_terms="Local coursework use per user confirmation in Phase 00; redistribution unverified",
        patient_id_rule="official train subject prefix before underscore",
        label_mapping="TIFF binary mask with nonzero foreground -> PNG 255, background -> PNG 0",
        image_conversion="Grayscale uint8 TIFF to original-resolution grayscale PNG without changes; compress_level=3",
        encoder_versions={"pillow": PIL.__version__, "zlib": zlib.ZLIB_RUNTIME_VERSION},
        raw_archive_sha256=ARCHIVE_HASH, mapping_sha256=sha256(mapping), duplicates_sha256=sha256(duplicates),
        splits_sha256=sha256(output / "splits.csv"), dataset_files_sha256=sha256(output / "dataset_files.sha256"),
        excluded_samples_sha256=sha256(output / "excluded_samples.csv"), split_counts=counts,
        audit_report="reports/data_audit/ultrasound.md",
    )
    audit = dict(official_train_pairs=len(train), official_test_unannotated=len(test),
                 candidate_samples=len(split_rows), png_files=len(hashes), rle_mismatches=0,
                 raw_positive=sum(int(r["foreground_pixels"]) > 0 for r in train),
                 labels_excluded=Counter(r["reason"] for r in exclusions), exact_groups=group_counts,
                 cross_patient_same_split_pairs=pair_counts,
                 native_subject_timelines={patient: dict(min_frame=min(frames), max_frame=max(frames),
                     n_frames=len(frames), missing_within_range=sorted(set(range(min(frames), max(frames) + 1)) - set(frames)))
                     for patient, frames in sorted(timelines.items())})
    for path, data in ((output / "audit_recheck.json", audit), (output / "dataset_meta.json", metadata)):
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
    print(json.dumps({"audit": {k: v for k, v in audit.items() if k != "native_subject_timelines"},
                      "metadata": metadata}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--mapping", type=Path, default=ROOT / "reports/patient_mapping.csv")
    parser.add_argument("--duplicates", type=Path, default=ROOT / "reports/phase00_duplicate_candidates.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        prepare(args.archive, args.mapping, args.duplicates, args.output)
    except (ValueError, OSError) as error:
        sys.exit(str(error))
