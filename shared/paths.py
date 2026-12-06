"""Resolve project-relative defaults and optional local storage overrides."""

import os
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def local_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def data_root(value=None):
    if value is not None:
        return local_path(value)
    override = os.environ.get("MEDSEG_DATA_ROOT")
    if override:
        return local_path(override)
    # The original workspaces contain a complete Ultrasound release here.
    legacy = ROOT / "datasets"
    return legacy if (legacy / "ultrasound/dataset_meta.json").is_file() else ROOT / "data/processed"


def raw_root(value=None):
    return local_path(value or os.environ.get("MEDSEG_RAW_ROOT") or "data/raw")


def task_root(root, task):
    path = Path(root) / task
    # Keep pre-v1.4 folders usable when copied from Windows to a case-sensitive OS.
    if not path.exists():
        legacy = {"chase_db1": "CHASE_DB1", "duke_dme": "Duke_DME"}.get(task)
        if legacy and (Path(root) / legacy / "dataset_meta.json").is_file():
            return Path(root) / legacy
    return path


def weight_path(value):
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    override = os.environ.get("MEDSEG_CHECKPOINT_ROOT")
    parts = PurePosixPath(path.as_posix()).parts
    if override and parts and parts[0] == "checkpoints":
        return local_path(override).joinpath(*parts[1:])
    return ROOT / path
