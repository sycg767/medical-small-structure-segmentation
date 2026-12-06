"""Promote the team-confirmed local Ultrasound candidate to its formal directory."""

import argparse
import json
import shutil
from pathlib import Path

from tools.verify_dataset import sha256, verify

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "dataset_meta.json": "c6621c3b8bbe3fb877330aef29903cc42153e099f136f59fa53d0eccf9afd953",
    "splits.csv": "c3c5f051950cb0f7c4460a3497f6314b7c38d1cb158675cefabb78b25da25298",
    "dataset_files.sha256": "c0ffbeebecbc8a765716f03ae9d18625f5120876ad1ffb42680632be2c018a6c",
}


def freeze(candidate, destination, confirmation):
    if destination.exists():
        raise FileExistsError(f"Existing release preserved: {destination}")
    for name, digest in PINS.items():
        if sha256(candidate / name) != digest:
            raise ValueError(f"Candidate differs from the version submitted for confirmation: {name}")
    meta = json.loads((candidate / "dataset_meta.json").read_text(encoding="utf-8"))
    if sha256(candidate / "excluded_samples.csv") != meta["excluded_samples_sha256"]:
        raise ValueError("Exclusion list has changed")

    staging = destination.with_name(destination.name + ".freeze-staging")
    staging.mkdir(exist_ok=False)
    for name in ("images", "masks"):
        shutil.copytree(candidate / name, staging / name)
    for name in ("splits.csv", "dataset_files.sha256", "excluded_samples.csv", "audit_recheck.json"):
        shutil.copy2(candidate / name, staging / name)

    meta.update(release_status="frozen", dataset_version="ultrasound_v1",
                split_version="ultrasound_split_v1", parent_candidate_sha256=PINS["dataset_meta.json"],
                team_confirmation=confirmation)
    (staging / "dataset_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8", newline="\n")
    pins = {**PINS, "dataset_meta.json": sha256(staging / "dataset_meta.json")}
    proof = verify(staging, "ultrasound", pins=pins)
    if destination.exists():
        raise FileExistsError(f"Existing release preserved: {destination}")
    staging.rename(destination)
    return {**proof, "dataset_root": destination.relative_to(ROOT).as_posix(),
            "team_confirmation": confirmation, "parent_candidate_sha256": PINS["dataset_meta.json"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=ROOT / "datasets/ultrasound_candidate_v1")
    parser.add_argument("--confirmation", required=True, help="Record the actual group confirmation received")
    args = parser.parse_args()
    print(json.dumps(freeze(args.candidate, ROOT / "datasets/ultrasound", args.confirmation),
                     ensure_ascii=False, indent=2))
