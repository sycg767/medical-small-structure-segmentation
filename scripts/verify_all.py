"""Check exact local PNGs or the versioned manifests alone for CPU CI."""

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.contracts import TASK_IDS
from shared.dataset import RELEASES, read_manifest, release_pins, verify
from shared.paths import data_root, task_root


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task", choices=TASK_IDS, action="append")
    cli.add_argument("--data-root")
    cli.add_argument("--manifest-only", action="store_true")
    args = cli.parse_args()
    errors = 0
    for task in args.task or TASK_IDS:
        try:
            pins = release_pins(task)
            if args.manifest_only:
                _, _, proof = read_manifest(RELEASES / task, task, pins=pins)
            else:
                proof = verify(task_root(data_root(args.data_root), task), task, pins=pins)
        except (OSError, KeyError, ValueError) as exc:
            errors += 1
            proof = {"task_id": task, "status": "ERROR", "error": str(exc)}
        print(json.dumps(proof, ensure_ascii=False), flush=True)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
