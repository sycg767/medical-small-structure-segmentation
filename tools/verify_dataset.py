"""Validate a local dataset against its official release receipt."""

import argparse
import json
from pathlib import Path

from shared.contracts import TASK_IDS
from shared.dataset import sha256, verify


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASK_IDS)
    parser.add_argument("root", type=Path)
    parser.add_argument("--meta-sha256", required=True)
    parser.add_argument("--splits-sha256", required=True)
    parser.add_argument("--files-sha256", required=True)
    parser.add_argument("--candidate", action="store_true")
    args = parser.parse_args()
    pins = {"dataset_meta.json": args.meta_sha256, "splits.csv": args.splits_sha256,
            "dataset_files.sha256": args.files_sha256}
    try:
        result = verify(args.root, args.task, pins=pins, candidate=args.candidate)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"BLOCKED {args.task}: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
