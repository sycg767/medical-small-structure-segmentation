"""Prepare or verify all registered datasets without reassigning patients."""

import argparse
import json
import os
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.contracts import TASK_IDS
from shared.paths import data_root, raw_root
from shared.prepare_data import prepare_dataset


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task", choices=TASK_IDS, action="append")
    cli.add_argument("--raw-root")
    cli.add_argument("--data-root")
    cli.add_argument("--rebuild-check", action="store_true", help="Re-encode and check exact bytes, without writing PNGs")
    args = cli.parse_args()
    statuses = []
    for task in args.task or TASK_IDS:
        try:
            proof = prepare_dataset(task, raw_root(args.raw_root), data_root(args.data_root),
                                    check_only=args.rebuild_check, legacy=not (args.raw_root or os.environ.get("MEDSEG_RAW_ROOT")))
        except (OSError, ValueError, KeyError) as exc:
            proof = {"task_id": task, "status": "ERROR", "error": str(exc)}
        statuses.append(proof)
        print(json.dumps(proof, ensure_ascii=False), flush=True)
    return int(any(item["status"] == "ERROR" for item in statuses))


if __name__ == "__main__":
    sys.exit(main())
