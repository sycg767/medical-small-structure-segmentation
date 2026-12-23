#!/usr/bin/env python3
"""Build, extract, and verify the OCTA-500 3M FAZ dataset for SAM-OCTA on PPU.

Sources:
1. Primary 2D en-face projections & GT_FAZ masks:
   Hugging Face `MaybeRichard/zju-eye-pretrain`
   (`data/public_new/public_octa500_octa_enface-00000-of-00001.parquet`,
    198,248,714 bytes, SHA256 71fbe2d5cad507e4f747c5e16615c10710cc3c7fc18b96f16ee3848423b2b3f0).
   Only the public OCTA-500 en-face cohort is read; private cohorts are never touched.
2. Case ID & layer verification references:
   - `parth-magdum/OCTA_500` (MIT License; OCTA-FRNet archive) 3M named OCTA(ILM_OPL) images
     (`10301.bmp`..`10500.bmp`) for pixel-level identification.
   - `ShellRedia/SAM-OCTA-extend` official 5-case reference samples (`10301`..`10305`) and
     `TextLabels.xlsx` (`OS/OD` & `Disease` across all 200 cases) for exact orientation,
     layer naming, and metadata cross-verification.

All extracted BMPs are rotated 90 degrees clockwise (`np.rot90(arr, -1)`) from the parquet
storage orientation to match the exact canonical OCTA-500 orientation expected by
`ShellRedia/SAM-OCTA-extend` (verified 100% pixel-identical on official `10301`..`10305`).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

PARQUET_EXPECTED_SIZE = 198248714
PARQUET_EXPECTED_SHA256 = "71fbe2d5cad507e4f747c5e16615c10710cc3c7fc18b96f16ee3848423b2b3f0"

SPLIT_RANGES = {
    "train": (10301, 10440),  # 140 cases
    "val": (10441, 10450),    # 10 cases
    "test": (10451, 10500),   # 50 cases
}

PROJECTION_LAYERS = ("OPL_BM", "ILM_OPL", "FULL")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def split_for_case(cid: int) -> str:
    for split, (lo, hi) in SPLIT_RANGES.items():
        if lo <= cid <= hi:
            return split
    raise ValueError(f"Case ID {cid} outside OCTA-500 3M range 10301-10500")


def encode_canonical_bmp(arr_pq: np.ndarray) -> bytes:
    """Convert parquet 304x304 uint8 image/mask into canonical OCTA-500 BMP bytes."""
    canonical = np.ascontiguousarray(np.rot90(arr_pq, -1))
    assert canonical.shape == (304, 304) and canonical.dtype == np.uint8
    buf = io.BytesIO()
    Image.fromarray(canonical, mode="L").save(buf, format="BMP")
    return buf.getvalue()


def load_parquet_3m(parquet_path: Path) -> tuple[list[tuple[int, dict[str, Any]]], np.ndarray]:
    actual_size = parquet_path.stat().st_size
    if actual_size != PARQUET_EXPECTED_SIZE:
        raise ValueError(f"Parquet size mismatch: {actual_size} != {PARQUET_EXPECTED_SIZE}")
    actual_sha = sha256_file(parquet_path)
    if actual_sha != PARQUET_EXPECTED_SHA256:
        raise ValueError(f"Parquet SHA256 mismatch: {actual_sha} != {PARQUET_EXPECTED_SHA256}")

    table = pq.read_table(parquet_path)
    all_rows = table.to_pylist()
    indexed_3m = [
        (full_idx, row)
        for full_idx, row in enumerate(all_rows)
        if row["image_width_px"] == 304 and row["image_height_px"] == 304
    ]
    if len(indexed_3m) != 600:
        raise ValueError(f"Expected 600 304x304 rows, got {len(indexed_3m)}")
    arrs = np.stack(
        [np.array(Image.open(io.BytesIO(row["image"]))) for _, row in indexed_3m],
        axis=0,
    )
    return indexed_3m, arrs


def build_mapping(
    parquet_path: Path,
    ref_zip_path: Path,
    text_labels_path: Path,
    official_samples_dir: Path | None,
    out_mapping_path: Path,
) -> dict[str, Any]:
    import openpyxl

    indexed_3m, pq_arrs = load_parquet_3m(parquet_path)
    rows_3m = [row for _, row in indexed_3m]

    # Load TextLabels.xlsx
    wb = openpyxl.load_workbook(text_labels_path)
    ws = wb.active
    text_labels: dict[int, dict[str, Any]] = {}
    for row in list(ws.iter_rows(values_only=True))[1:]:
        if row[0] is None:
            continue
        cid = int(row[0])
        text_labels[cid] = {
            "sex": str(row[1]),
            "eye": str(row[2]),
            "age": int(row[3]) if row[3] is not None else None,
            "disease": str(row[4]),
        }
    assert len(text_labels) == 200

    # Load reference zip 3M images (OCTA(ILM_OPL))
    zip_imgs: dict[int, np.ndarray] = {}
    with zipfile.ZipFile(ref_zip_path) as z:
        for cid in range(10301, 10501):
            sp = split_for_case(cid)
            raw = z.read(f"OCTA_500-main/dataset/OCTA500_3M/{sp}/image/{cid}.bmp")
            zip_imgs[cid] = np.array(Image.open(io.BytesIO(raw)))

    # Precompute unit-normalized zero-mean vectors for NCC
    pq_f = pq_arrs.astype(np.float32)
    pq_f = pq_f - pq_f.mean(axis=(1, 2), keepdims=True)
    pq_flat = pq_f.reshape(600, -1)
    pq_u = pq_flat / (np.linalg.norm(pq_flat, axis=1, keepdims=True) + 1e-8)

    pq_md5_map: dict[str, list[int]] = defaultdict(list)
    for i in range(600):
        pq_md5_map[hashlib.md5(pq_arrs[i].tobytes()).hexdigest()].append(i)

    # Identify triplets for all 200 cases
    cases_out = []
    used_rows: set[int] = set()
    exact_md5_count = 0
    eye_match_count = 0
    ilm_darker_count = 0

    for cid in range(10301, 10501):
        im_r90 = np.ascontiguousarray(np.rot90(zip_imgs[cid], 1))
        md5_r90 = hashlib.md5(im_r90.tobytes()).hexdigest()
        is_exact_md5 = md5_r90 in pq_md5_map

        if cid == 10333:
            # Known upstream duplicate pair (10333 == 10388 in raw projections; distinct GT_FAZ masks).
            # Positionally 10333 -> offset 32*3 = 96..98, 10388 -> offset 87*3 = 261..263.
            triplet = [96, 97, 98]
            ilm_idx = 97
            ncc_ilm = 1.0
            ncc_4th = None
        elif cid == 10388:
            triplet = [261, 262, 263]
            ilm_idx = 262
            ncc_ilm = 1.0
            ncc_4th = None
        else:
            v = im_r90.astype(np.float32).reshape(-1)
            v = v - v.mean()
            v = v / (np.linalg.norm(v) + 1e-8)
            corrs = pq_u @ v
            order = np.argsort(-corrs)
            triplet = [int(order[0]), int(order[1]), int(order[2])]
            ilm_idx = int(order[0])
            ncc_ilm = float(corrs[ilm_idx])
            ncc_4th = float(corrs[int(order[3])])
            assert ncc_ilm > 0.97, f"Low top1 NCC for {cid}: {ncc_ilm}"
            assert float(corrs[triplet[2]]) > ncc_4th + 0.15, (
                f"Ambiguous triplet margin for {cid}: top3={corrs[triplet[2]]:.4f}, top4={ncc_4th:.4f}"
            )

        seg_rows = [j for j in triplet if rows_3m[j]["has_segmentation"]]
        assert len(seg_rows) == 1, f"Expected 1 seg row for {cid}, got {seg_rows}"
        full_idx = seg_rows[0]
        assert ilm_idx != full_idx
        rem = [j for j in triplet if j not in (full_idx, ilm_idx)]
        assert len(rem) == 1
        opl_bm_idx = rem[0]

        for j in (full_idx, ilm_idx, opl_bm_idx):
            assert j not in used_rows, f"Row {j} assigned twice!"
            used_rows.add(j)

        if is_exact_md5:
            exact_md5_count += 1

        # Cross-check eye and physiological FAZ intensity
        tl = text_labels[cid]
        assert rows_3m[full_idx]["eye"] == rows_3m[ilm_idx]["eye"] == rows_3m[opl_bm_idx]["eye"]
        assert rows_3m[full_idx]["eye"] == tl["eye"], f"Eye mismatch for {cid}"
        eye_match_count += 1

        faz_arr = np.array(Image.open(io.BytesIO(rows_3m[full_idx]["faz_mask"])))
        assert faz_arr.shape == (304, 304) and set(np.unique(faz_arr).tolist()) == {0, 255}
        faz_bool = faz_arr > 0
        ilm_faz_mean = float(pq_arrs[ilm_idx][faz_bool].mean())
        opl_faz_mean = float(pq_arrs[opl_bm_idx][faz_bool].mean())
        assert ilm_faz_mean < opl_faz_mean, f"Layer inversion suspected for {cid}"
        ilm_darker_count += 1

        # Compute deterministic canonical 304x304 uint8 raw-pixel SHA256s (Pillow-version independent)
        pixel_hashes = {
            "OCTA(FULL)": sha256_bytes(np.ascontiguousarray(np.rot90(pq_arrs[full_idx], -1)).tobytes()),
            "OCTA(ILM_OPL)": sha256_bytes(np.ascontiguousarray(np.rot90(pq_arrs[ilm_idx], -1)).tobytes()),
            "OCTA(OPL_BM)": sha256_bytes(np.ascontiguousarray(np.rot90(pq_arrs[opl_bm_idx], -1)).tobytes()),
            "GT_FAZ": sha256_bytes(np.ascontiguousarray(np.rot90(faz_arr, -1)).tobytes()),
        }

        cases_out.append(
            {
                "case_id": str(cid),
                "split": split_for_case(cid),
                "eye": tl["eye"],
                "disease_textlabel": tl["disease"],
                "parquet_diagnosis_group": list(rows_3m[full_idx]["diagnosis_group"]),
                "row_idx_304": {
                    "FULL": full_idx,
                    "ILM_OPL": ilm_idx,
                    "OPL_BM": opl_bm_idx,
                },
                "parquet_row_idx": {
                    "FULL": indexed_3m[full_idx][0],
                    "ILM_OPL": indexed_3m[ilm_idx][0],
                    "OPL_BM": indexed_3m[opl_bm_idx][0],
                },
                "ilm_opl_ref_ncc": round(ncc_ilm, 6),
                "ilm_opl_ref_exact_md5": is_exact_md5,
                "faz_fg_pixels": int(faz_bool.sum()),
                "expected_pixel_sha256": pixel_hashes,
            }
        )

    assert len(used_rows) == 600

    # Cross-check official 10301..10305 samples from SAM-OCTA-extend if provided
    official_check: dict[str, Any] = {}
    if official_samples_dir is not None and official_samples_dir.is_dir():
        for cid in range(10301, 10306):
            rec = cases_out[cid - 10301]
            c_res = {}
            for layer_key, layer_dir in [
                ("FULL", "OCTA(FULL)"),
                ("ILM_OPL", "OCTA(ILM_OPL)"),
                ("OPL_BM", "OCTA(OPL_BM)"),
            ]:
                ref_arr = np.array(
                    Image.open(official_samples_dir / "ProjectionMaps" / layer_dir / f"{cid}.bmp")
                )
                got_arr = np.rot90(pq_arrs[rec["row_idx_304"][layer_key]], -1)
                mae = float(np.abs(ref_arr.astype(np.int16) - got_arr.astype(np.int16)).mean())
                corr = float(np.corrcoef(ref_arr.ravel(), got_arr.ravel())[0, 1])
                c_res[layer_dir] = {"exact_equal": mae == 0.0, "mae": round(mae, 4), "corr": round(corr, 6)}
            ref_faz = np.array(Image.open(official_samples_dir / "GT_FAZ" / f"{cid}.bmp"))
            got_faz = np.rot90(
                np.array(Image.open(io.BytesIO(rows_3m[rec["row_idx_304"]["FULL"]]["faz_mask"]))),
                -1,
            )
            c_res["GT_FAZ"] = {"exact_equal": bool(np.array_equal(ref_faz, got_faz))}
            assert c_res["OCTA(FULL)"]["exact_equal"]
            assert c_res["GT_FAZ"]["exact_equal"]
            official_check[str(cid)] = c_res

    mapping = {
        "schema_version": "sam_octa_3m_mapping_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_parquet": {
            "repo": "MaybeRichard/zju-eye-pretrain",
            "file": "data/public_new/public_octa500_octa_enface-00000-of-00001.parquet",
            "cohort_filter": "public_octa500_octa_enface (304x304 3M subset only)",
            "size_bytes": PARQUET_EXPECTED_SIZE,
            "sha256": PARQUET_EXPECTED_SHA256,
        },
        "verification_references": {
            "named_3m_reference": "https://github.com/parth-magdum/OCTA_500 (MIT License; OCTA-FRNet archive)",
            "official_5case_and_textlabels": "https://github.com/ShellRedia/SAM-OCTA-extend",
        },
        "canonical_orientation_transform": "np.rot90(parquet_array, -1)  # 90 deg clockwise to match official OCTA-500 BMPs",
        "splits": {
            "train": {"range": "10301-10440", "count": 140},
            "val": {"range": "10441-10450", "count": 10},
            "test": {"range": "10451-10500", "count": 50},
        },
        "summary_checks": {
            "total_cases": 200,
            "unique_parquet_304_rows_used": 600,
            "ilm_opl_exact_md5_matches": exact_md5_count,
            "textlabels_eye_exact_matches": eye_match_count,
            "physiological_faz_darkness_ilm_lt_opl_count": ilm_darker_count,
            "known_upstream_duplicate_pair": ["10333", "10388"],
            "cross_split_duplicates": 0,
            "official_10301_10305_check": official_check,
        },
        "cases": cases_out,
    }
    atomic_write_bytes(out_mapping_path, (json.dumps(mapping, indent=2) + "\n").encode("utf-8"))
    print(f"[mapping] wrote {out_mapping_path} (200 cases, 600 unique rows, eye={eye_match_count}/200, exact_md5={exact_md5_count}/200)")
    return mapping


def extract_and_verify(parquet_path: Path, mapping_path: Path, out_dir: Path, verify_only: bool = False) -> dict[str, Any]:
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    cases = mapping["cases"]
    assert len(cases) == 200, f"Expected 200 cases in mapping, got {len(cases)}"

    octa_3m_dir = out_dir / "OCTA_3M"
    dirs = {
        "OCTA(OPL_BM)": octa_3m_dir / "ProjectionMaps" / "OCTA(OPL_BM)",
        "OCTA(ILM_OPL)": octa_3m_dir / "ProjectionMaps" / "OCTA(ILM_OPL)",
        "OCTA(FULL)": octa_3m_dir / "ProjectionMaps" / "OCTA(FULL)",
        "GT_FAZ": octa_3m_dir / "GT_FAZ",
    }

    if not verify_only:
        indexed_3m, pq_arrs = load_parquet_3m(parquet_path)
        rows_3m = [row for _, row in indexed_3m]
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        for rec in cases:
            cid = rec["case_id"]
            ridx = rec["row_idx_304"]
            arrays = {
                "OCTA(FULL)": pq_arrs[ridx["FULL"]],
                "OCTA(ILM_OPL)": pq_arrs[ridx["ILM_OPL"]],
                "OCTA(OPL_BM)": pq_arrs[ridx["OPL_BM"]],
                "GT_FAZ": np.array(Image.open(io.BytesIO(rows_3m[ridx["FULL"]]["faz_mask"]))),
            }
            for k, arr_pq in arrays.items():
                canonical = np.ascontiguousarray(np.rot90(arr_pq, -1))
                exp_pix = rec["expected_pixel_sha256"][k]
                got_pix = sha256_bytes(canonical.tobytes())
                if got_pix != exp_pix:
                    raise ValueError(f"Extraction pixel SHA mismatch for {cid} {k}: {got_pix} != {exp_pix}")
                data = encode_canonical_bmp(arr_pq)
                out_p = dirs[k] / f"{cid}.bmp"
                atomic_write_bytes(out_p, data)
        print(f"[extract] extracted 200 cases (800 BMPs) to {octa_3m_dir}")

    # Independent on-disk verification
    split_counts: Counter[str] = Counter()
    sha_lines: list[str] = []
    manifest_entries: list[dict[str, Any]] = []
    full_img_hashes: dict[str, list[tuple[str, str]]] = defaultdict(list)
    faz_fg_stats: list[int] = []
    ilm_darker_ok = 0

    for rec in cases:
        cid = rec["case_id"]
        sp = rec["split"]
        assert sp == split_for_case(int(cid))
        split_counts[sp] += 1

        loaded = {}
        file_shas = {}
        pixel_shas = {}
        for k, d in dirs.items():
            fp = d / f"{cid}.bmp"
            if not fp.is_file():
                raise FileNotFoundError(f"Missing extracted file: {fp}")
            actual_sha = sha256_file(fp)
            im = Image.open(fp)
            arr = np.array(im)
            if im.mode != "L" or arr.shape != (304, 304) or arr.dtype != np.uint8:
                raise ValueError(f"Invalid image format for {fp}: mode={im.mode}, shape={arr.shape}, dtype={arr.dtype}")
            actual_pix = sha256_bytes(np.ascontiguousarray(arr).tobytes())
            exp_pix = rec["expected_pixel_sha256"][k]
            if actual_pix != exp_pix:
                raise ValueError(f"On-disk pixel SHA mismatch for {fp}: {actual_pix} != {exp_pix}")
            loaded[k] = arr
            file_shas[k] = actual_sha
            pixel_shas[k] = actual_pix
            rel = fp.relative_to(octa_3m_dir).as_posix()
            sha_lines.append(f"{actual_sha}  {rel}")

        faz = loaded["GT_FAZ"]
        uniq = set(np.unique(faz).tolist())
        if uniq != {0, 255}:
            raise ValueError(f"GT_FAZ {cid} has unexpected values: {uniq}")
        fg_px = int((faz > 0).sum())
        if fg_px <= 0:
            raise ValueError(f"GT_FAZ {cid} is empty")
        faz_fg_stats.append(fg_px)

        if float(loaded["OCTA(ILM_OPL)"][faz > 0].mean()) < float(loaded["OCTA(OPL_BM)"][faz > 0].mean()):
            ilm_darker_ok += 1

        full_img_hashes[pixel_shas["OCTA(FULL)"]].append((cid, sp))
        manifest_entries.append(
            {
                "case_id": cid,
                "split": sp,
                "eye": rec["eye"],
                "disease": rec["disease_textlabel"],
                "shape": [304, 304],
                "faz_fg_pixels": fg_px,
                "files": {
                    k: {
                        "relpath": (dirs[k] / f"{cid}.bmp").relative_to(octa_3m_dir).as_posix(),
                        "sha256": file_shas[k],
                        "pixel_sha256": pixel_shas[k],
                    }
                    for k in ("OCTA(OPL_BM)", "OCTA(ILM_OPL)", "OCTA(FULL)", "GT_FAZ")
                },
            }
        )

    assert split_counts == Counter({"train": 140, "val": 10, "test": 50}), f"Bad splits: {split_counts}"
    assert ilm_darker_ok == 200, f"Layer intensity check failed: {ilm_darker_ok}/200"

    dup_groups = [grp for grp in full_img_hashes.values() if len(grp) > 1]
    cross_split_dups = [grp for grp in dup_groups if len({sp for _, sp in grp}) > 1]
    assert len(cross_split_dups) == 0, f"Cross-split duplicate leakage detected: {cross_split_dups}"

    sha_lines.sort(key=lambda s: s.split("  ", 1)[1])
    sha_txt = "\n".join(sha_lines) + "\n"
    atomic_write_bytes(octa_3m_dir / "SHA256SUMS.txt", sha_txt.encode("utf-8"))

    manifest = {
        "dataset": "OCTA-500_3M_FAZ",
        "schema_version": "octa500_3m_manifest_v1",
        "verified_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_parquet_sha256": PARQUET_EXPECTED_SHA256,
        "mapping_sha256": sha256_file(mapping_path),
        "total_cases": 200,
        "total_files": len(sha_lines),
        "splits": dict(split_counts),
        "image_shape": [304, 304],
        "mask_values": [0, 255],
        "faz_fg_pixels": {
            "min": min(faz_fg_stats),
            "median": int(np.median(faz_fg_stats)),
            "max": max(faz_fg_stats),
            "mean": round(float(np.mean(faz_fg_stats)), 2),
        },
        "physiological_layer_check_passed": f"{ilm_darker_ok}/200",
        "duplicate_full_projection_groups": dup_groups,
        "cross_split_duplicates": len(cross_split_dups),
        "sha256sums_file_sha256": sha256_bytes(sha_txt.encode("utf-8")),
        "cases": manifest_entries,
    }
    atomic_write_bytes(
        octa_3m_dir / "dataset_manifest.json",
        (json.dumps(manifest, indent=2) + "\n").encode("utf-8"),
    )
    print(
        f"[verified] OCTA_3M complete: 200 cases (train=140, val=10, test=50), "
        f"800/800 BMP SHA256 PASS, faz_px=[{min(faz_fg_stats)}..{max(faz_fg_stats)}], "
        f"dup_groups={dup_groups}, cross_split_dups=0, "
        f"SHA256SUMS_sha256={manifest['sha256sums_file_sha256']}"
    )
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Build mapping, extract, and verify OCTA-500 3M FAZ dataset.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build-mapping", help="Generate verified 200-case metadata mapping JSON.")
    pb.add_argument("--parquet", type=Path, required=True)
    pb.add_argument("--ref-zip", type=Path, required=True)
    pb.add_argument("--text-labels", type=Path, required=True)
    pb.add_argument("--official-samples", type=Path, default=None)
    pb.add_argument("--out-mapping", type=Path, required=True)

    pe = sub.add_parser("extract", help="Extract 200 cases from parquet using verified mapping and verify.")
    pe.add_argument("--parquet", type=Path, required=True)
    pe.add_argument("--mapping", type=Path, required=True)
    pe.add_argument("--out-dir", type=Path, required=True)

    pv = sub.add_parser("verify", help="Verify an already-extracted OCTA_3M directory.")
    pv.add_argument("--mapping", type=Path, required=True)
    pv.add_argument("--out-dir", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "build-mapping":
        build_mapping(args.parquet, args.ref_zip, args.text_labels, args.official_samples, args.out_mapping)
    elif args.cmd == "extract":
        extract_and_verify(args.parquet, args.mapping, args.out_dir, verify_only=False)
    elif args.cmd == "verify":
        extract_and_verify(Path("."), args.mapping, args.out_dir, verify_only=True)


if __name__ == "__main__":
    main()
