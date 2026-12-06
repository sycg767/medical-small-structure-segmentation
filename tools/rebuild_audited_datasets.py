"""Reconstruct CHASE_DB1 and Duke DME from the group's existing Phase 00 mapping."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import PIL
from PIL import Image

from scripts.audit_phase00 import ARCHIVES, pixel_hash
from shared.source_data import duke_reader, read_chase
from tools.prepare_ultrasound import SPLIT_FIELDS, read_csv, write_csv
from tools.verify_dataset import sha256, verify

ROOT = Path(__file__).resolve().parents[1]
MAPPING_SHA256 = "b2d6e7cc8b298a1c6c0f3e1b22e20c74083f88342b4ea65d1bbfc8fe1ac82649"
DATASETS = {
    "chase_db1": dict(name="CHASE_DB1", cases=14, samples=28,
        raw_sha256="bb750b73633492d700e56d91578ee3cdb7e4dbd08279e7465583e9efd26790b6",
        source_url="https://researchinnovation.kingston.ac.uk/en/datasets/chasedb1-retinal-vessel-reference-dataset-4/",
        citation="Fraz et al., IEEE Transactions on Biomedical Engineering, 2012",
        license_or_terms="CC BY 4.0, retain attribution", patient_id_rule="Image_NNL/R: NN groups both eyes",
        label_mapping="First observer _1stHO.png, original binary values mapped to PNG 0/255",
        image_conversion="Decode original 8-bit JPEG to RGB PNG at native size"),
    "duke_dme": dict(name="Duke_DME", cases=10, samples=110,
        raw_sha256="c7ff12bdc1c1732f3cc694a3a23e1570d1ea5eb41203f727d20fcf3e4099d878",
        source_url="https://people.duke.edu/~sf59/Chiu_BOE_2014_dataset.htm",
        citation="Chiu et al., Biomedical Optics Express 6(4), 1172–1194, 2015, doi:10.1364/BOE.6.001172",
        license_or_terms="Research and education with citation, no image redistribution",
        patient_id_rule="Subject_NN.mat, one eye volume per participant, MATLAB 1-based slice index",
        label_mapping="manualFluid1 only; include fully annotated slices aligned to both clinicians and layer indexes; 0 background, finite positive IDs foreground",
        image_conversion="Write original uint8 OCT pixels to grayscale PNG at native size"),
}


def convert(task):
    info = DATASETS[task]
    archive_path = ROOT / ARCHIVES[info["name"]]
    mapping = ROOT / "reports/patient_mapping.csv"
    if sha256(archive_path) != info["raw_sha256"] or sha256(mapping) != MAPPING_SHA256:
        raise ValueError("Raw archive or mapping differs from the shared Phase 00 files")
    audited = [row for row in read_csv(mapping) if row["dataset"] == info["name"] and row["supervised_use"] == "include"]
    if len(audited) != info["samples"] or len({row["patient_id"] for row in audited}) != info["cases"]:
        raise ValueError("Unexpected audited counts")
    destination = (ROOT / "datasets" / task).resolve(strict=True)
    if not destination.is_relative_to((ROOT / "datasets").resolve()):
        raise ValueError("Dataset directory resolves outside the workspace")
    names = ("images", "masks", "splits.csv", "dataset_files.sha256", "dataset_meta.json")
    if any((destination / name).exists() for name in names):
        raise FileExistsError(f"Existing normalized release preserved: {destination}")
    staging = destination / ".release-staging"
    staging.mkdir(exist_ok=False)
    (staging / "images").mkdir()
    (staging / "masks").mkdir()
    rows, hashes = [], {}
    with ZipFile(archive_path) as archive:
        reader = duke_reader(archive, audited) if task == "duke_dme" else lambda row: read_chase(archive, row)
        for audit in sorted(audited, key=lambda r: r["image_id"]):
            sample = audit["image_id"]
            image, mask, valid = reader(audit)
            h, w = int(audit["height"]), int(audit["width"])
            expected_shape = (h, w, 3) if task == "chase_db1" else (h, w)
            if (image.shape != expected_shape or image.dtype != np.uint8 or mask.shape != (h, w)
                    or not valid.all() or pixel_hash(image) != audit["image_pixel_sha256"]
                    or pixel_hash(mask.astype(np.uint8)) != audit["mask_pixel_sha256"]
                    or int(mask.sum()) != int(audit["foreground_pixels"])):
                raise ValueError(f"Raw pixels or label coverage differ from Phase 00: {sample}")
            im_path, gt_path = f"images/{sample}.png", f"masks/{sample}.png"
            for relative, array in ((im_path, image), (gt_path, mask.astype(np.uint8) * 255)):
                Image.fromarray(array).save(staging / relative, format="PNG", compress_level=3)
                hashes[relative] = sha256(staging / relative)
            split = {"train": "train", "validation": "val", "test": "test"}[audit["proposed_split"]]
            rows.append(dict(sample_id=sample, patient_id=audit["patient_id"], image_path=im_path,
                             mask_path=gt_path, split=split, height=h, width=w, has_foreground=int(mask.any())))
    write_csv(staging / "splits.csv", SPLIT_FIELDS, rows)
    with (staging / "dataset_files.sha256").open("x", encoding="utf-8", newline="\n") as stream:
        stream.writelines(f"{digest}  {relative}\n" for relative, digest in sorted(hashes.items()))
    counts = {}
    for split in ("train", "val", "test"):
        subset = [r for r in rows if r["split"] == split]
        positive = [r for r in subset if r["has_foreground"]]
        counts[split] = dict(n_samples=len(subset), n_patients=len({r["patient_id"] for r in subset}),
                             n_positive_samples=len(positive), n_positive_patients=len({r["patient_id"] for r in positive}))
    meta = {**{k: v for k, v in info.items() if k not in {"name", "samples", "cases"}},
            "spec_version": "1.3", "task_id": task, "dataset_version": f"{task}_v1",
            "split_version": f"{task}_split_v1", "split_seed": None if task == "chase_db1" else 42,
            "split_method": "Replayed existing Phase 00 patient assignments, no regrouping",
            "release_status": "frozen", "mapping_sha256": MAPPING_SHA256, "split_counts": counts,
            "splits_sha256": sha256(staging / "splits.csv"),
            "dataset_files_sha256": sha256(staging / "dataset_files.sha256"),
            "audit_report": "reports/Phase00_Dataset_Eligibility_Audit.md", "encoder": f"Pillow {PIL.__version__}, PNG compress_level=3"}
    (staging / "dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    pins = {name: sha256(staging / name) for name in names[2:]}
    result = verify(staging, task, pins=pins)
    # Commit metadata last so a partial transfer never looks like a complete release.
    for name in names:
        if (destination / name).exists():
            raise FileExistsError(f"Release entry already exists: {destination / name}")
        (staging / name).rename(destination / name)
    staging.rmdir()
    return {**result, "dataset_root": f"datasets/{task}", "mapping_sha256": MAPPING_SHA256,
            "confirmation_basis": "Member C reported group confirmation and distribution of their local data files",
            "other_members_file_verification": "Not directly observed in this workspace"}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=tuple(DATASETS))
    args = cli.parse_args()
    print(json.dumps(convert(args.task), ensure_ascii=False, indent=2))
