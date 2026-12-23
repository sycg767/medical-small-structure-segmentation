"""Post-test diagnostic: layer x historical/frozen parameters on the same 50 cases.

This is an explanatory ablation, not a model-selection run. It never changes
production configs or registers a newly selected model. The old local dataset
and its sample list are absent, so this cannot decompose the old 40-case score.
"""

import argparse
import ast
import csv
import hashlib
import json
import platform
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from models.member_a_v3 import faz
from shared.metrics import evaluate
from web.backend.octa500 import CHANNEL_DIRS, load_octa_arrays


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    config_path = ROOT / "configs/member_a_v3_octa500_faz.json"
    config_hash = digest(config_path)
    current = json.loads(config_path.read_bytes())
    with zipfile.ZipFile(ROOT / "Member_A_Final_V3.zip") as archive:
        previous = json.loads(archive.read("project/outputs/A_V3_20261221_154434/octa500_faz/config.json"))
        old_summary = json.loads(archive.read("project/outputs/A_V3_20261221_154434/octa500_faz/summary.json"))
        original_source = archive.read("project/models/member_a_v3.py").decode("utf-8-sig")
    def faz_ast(source):
        return ast.dump(next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "faz"))
    assert faz_ast(original_source) == faz_ast((ROOT / "models/member_a_v3.py").read_text(encoding="utf-8"))
    # This matrix is frozen before examining any diagnostic scores.
    variants = {f"{layer}:{version}": dict(layer=layer, channel=i, version=version, settings=settings)
                for i, layer in enumerate(CHANNEL_DIRS)
                for version, settings in (("old", previous["settings"]), ("new", current["settings"]))}
    metadata = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                    purpose="Post-test explanation only; no deployment or parameter selection",
                    old_score=old_summary["all"]["metrics"]["dice"]["image_macro"],
                    old_test_count=40, old_test_manifest_available=False, old_input_layer_verified=False,
                    test_ids=list(map(str, range(10451, 10501))), variants=variants,
                    original_faz_function_ast_identical=True, production_config_sha256=config_hash,
                    source_sha256={p: digest(ROOT / p) for p in ["tools/analyze_a_faz_v3_gap.py", "models/member_a_v3.py", "shared/metrics.py"]},
                    environment=dict(python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__),
                    bootstrap=dict(method="paired case percentile bootstrap", draws=10000, seed=20261223))
    save(args.out / "protocol.json", metadata)
    records, scores, summaries = [], {}, {}
    for name, variant in variants.items():
        metrics = []
        for case in metadata["test_ids"]:
            image, gt, _ = load_octa_arrays(case)
            mask = faz(image[:, :, variant["channel"]].astype(np.float32), **variant["settings"]).astype(np.uint8)
            m = evaluate(mask, gt)
            records.append(dict(variant=name, sample_id=case, **m))
            metrics.append(m)
        scores[name] = np.asarray([m["dice"] for m in metrics])
        summaries[name] = dict(dice=float(scores[name].mean()), dice_std=float(scores[name].std(ddof=1)),
                               n=50, **{k: float(np.mean([m[k] for m in metrics if m[k] is not None]))
                                       if any(m[k] is not None for m in metrics) else None
                                       for k in ("iou", "precision", "recall", "hd95")})
        print(name, json.dumps(summaries[name]), flush=True)
    expected = json.loads((ROOT / "results/member_a/faz_official/A-FAZ-005/summary.json").read_bytes())
    assert abs(summaries["OCTA(ILM_OPL):new"]["dice"] - expected["all"]["metrics"]["dice"]["patient_macro"]) < 1e-12
    indices = np.random.default_rng(20261223).integers(0, 50, (10000, 50))
    contrasts = {}
    for high, low in [("OCTA(ILM_OPL):new", "OCTA(ILM_OPL):old"),
                      ("OCTA(ILM_OPL):old", "OCTA(FULL):old"),
                      ("OCTA(ILM_OPL):old", "OCTA(OPL_BM):old"),
                      ("OCTA(FULL):new", "OCTA(FULL):old")]:
        delta = scores[high] - scores[low]
        ci = np.quantile(delta[indices].mean(axis=1), [.025, .975])
        contrasts[f"{high} minus {low}"] = dict(mean_difference=float(delta.mean()),
                                               paired_bootstrap_95ci=ci.tolist())
    assert digest(config_path) == config_hash, "Production config changed"
    save(args.out / "summary.json", dict(status="PASS", cells=summaries, contrasts=contrasts,
                                         production_config_unchanged=True))
    with (args.out / "per_sample.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print("PAIRED CONTRASTS", json.dumps(contrasts), flush=True)


if __name__ == "__main__":
    main()
