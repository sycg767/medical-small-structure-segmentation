"""Audit original archives and write sample-level evidence without materializing patches."""

import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile, is_zipfile

import matplotlib
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from shared.source_data import binary_mask, fluid_mask, imread, load_duke

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SEED = 42
STRUCTURE8 = np.ones((3, 3), dtype=bool)
ARCHIVES = {
    "CHASE_DB1": "datasets/CHASE_DB1/raw/CHASEDB1.zip",
    "Duke_DME": "datasets/Duke_DME/raw/2015_BOE_Chiu2.zip",
    "Ultrasound_Nerve": "datasets/Ultrasound_Nerve/raw/ultrasound-nerve-segmentation.zip",
}
TASKS = {
    "CHASE_DB1": "retinal_vessel",
    "Duke_DME": "OCT_DME_fluid",
    "Ultrasound_Nerve": "brachial_plexus",
    "AROI": "OCT_intraretinal_fluid",
}
GROUP_RULES = {
    "CHASE_DB1": "Image_NNL/R: paired-eye child index",
    "Duke_DME": "Subject_NN.mat: one eye volume of one subject; MATLAB B-scan index is 1-based",
    "Ultrasound_Nerve": "official train/subject_frame.tif: numeric subject prefix",
}
CLASSES = {
    "CHASE_DB1": "0=background; 1=retinal vessel; two independent observer masks",
    "Duke_DME": "manualFluid1/2: 0=background, positive region IDs=fluid, NaN=unknown; manualLayers1/2: seven retinal layers defined by eight boundaries",
    "Ultrasound_Nerve": "0=background; 255=annotated brachial plexus",
    "AROI": "source: 5 retinal/background areas, PED, SRF/SRHM, IRF; target IRF",
}
CASES = {"CHASE_DB1": (8, 2, 4), "Duke_DME": (6, 2, 2), "Ultrasound_Nerve": (33, 7, 7)}
SPLITS = ("train", "validation", "test")
ROW_FIELDS = [
    "dataset", "task", "source_split", "image_id", "patient_id", "patient_id_verified",
    "group_rule", "view_index", "image_ref", "annotation_ref", "secondary_annotation_ref",
    "width", "height", "annotation_status", "secondary_annotation_status",
    "labeled_pixels", "foreground_pixels", "foreground_ratio", "components8",
    "largest_component_px", "image_pixel_sha256", "mask_pixel_sha256", "patient_split",
    "proposed_split", "exact_image_group_size", "supervised_use",
]


def pixel_hash(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(str((array.shape, array.dtype.str)).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def image_features(image):
    gray = Image.fromarray(image).convert("L")
    tiny = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
    bits = np.packbits((tiny[:, 1:] > tiny[:, :-1]).reshape(64))
    thumbnail = np.asarray(gray.resize((64, 64), Image.Resampling.BOX)).reshape(-1)
    return int.from_bytes(bits, "little"), thumbnail


class Audit:
    def __init__(self, dataset, archive_path):
        self.dataset = dataset
        self.archive_path = archive_path
        self.rows = []
        self.pixel_duplicate_index = defaultdict(list)
        self.features = []
        self.decoders = {}
        self.label_summaries = defaultdict(lambda: defaultdict(list))
        self.frame_counts = Counter()
        self.scope_notes = {}
        self.duplicates = []
        self.split_counts = {}

    def label_stats(self, mask_info, observer):
        if mask_info is None:
            return "unannotated", {}
        mask, valid = mask_info
        if not valid.any():
            return "unannotated", {}
        labeled = int(valid.sum())
        foreground = int(mask.sum())
        info = {"labeled_pixels": labeled, "foreground_pixels": foreground,
                "foreground_ratio": foreground / labeled}
        labels, count = ndi.label(mask, structure=STRUCTURE8)
        areas = np.bincount(labels.ravel())[1:]
        boxes = ndi.find_objects(labels)
        self.label_summaries[observer]["area_px"].extend(areas)
        self.label_summaries[observer]["bbox_width_px"].extend(x[1].stop - x[1].start for x in boxes)
        self.label_summaries[observer]["bbox_height_px"].extend(x[0].stop - x[0].start for x in boxes)
        self.label_summaries[observer]["equivalent_diameter_px"].extend(np.sqrt(4 * areas / np.pi))
        self.label_summaries[observer]["foreground_ratio"].append(info["foreground_ratio"])
        self.label_summaries[observer]["labeled_pixels"].append(labeled)
        self.label_summaries[observer]["foreground_pixels"].append(foreground)
        if self.dataset == "CHASE_DB1" and observer == "primary":
            distances = ndi.distance_transform_edt(mask)
            ridges = mask & (distances == ndi.maximum_filter(distances, size=3))
            diameter = 2 * distances[ridges] - 1
            self.label_summaries[observer]["distance_ridge_diameter_px"].extend(diameter)
        info.update(components8=count, largest_component_px=int(areas.max()) if count else 0,
                    mask_pixel_sha256=pixel_hash(np.where(valid, mask, 2).astype(np.uint8)))
        return ("annotated_positive" if foreground else "annotated_empty"), info

    def add(self, image, *, sample, patient, view, image_ref, mask_ref="", mask=None,
            alternate_ref="", alternate=None, source="original_no_split"):
        if image.ndim not in (2, 3) or image.dtype != np.uint8:
            raise ValueError(f"Unexpected image encoding: {self.dataset}/{sample}")
        for annotation in (mask, alternate):
            if annotation is not None and annotation[0].shape != image.shape[:2]:
                raise ValueError(f"Image/mask shape mismatch: {self.dataset}/{sample}")
        status, data = self.label_stats(mask, "primary")
        alternate_status, _ = self.label_stats(alternate, "secondary")
        digest = pixel_hash(image)
        row = {
            "dataset": self.dataset, "task": TASKS[self.dataset], "source_split": source,
            "image_id": sample, "patient_id": patient, "patient_id_verified": str(bool(patient)).lower(),
            "group_rule": GROUP_RULES[self.dataset] if patient else "",
            "view_index": view, "image_ref": image_ref, "annotation_ref": mask_ref,
            "secondary_annotation_ref": alternate_ref,
            "width": image.shape[1], "height": image.shape[0], "annotation_status": status,
            "secondary_annotation_status": alternate_status, "image_pixel_sha256": digest,
            "proposed_split": "excluded_unannotated" if status == "unannotated" else "",
            **data,
        }
        self.pixel_duplicate_index[digest].append(len(self.rows))
        self.features.append(image_features(image))
        self.rows.append(row)
        self.frame_counts[(patient, status)] += 1

    def inspect_duplicates(self):
        hashes = np.asarray([f[0] for f in self.features], dtype=np.uint64)
        thumbnails = np.asarray([f[1] for f in self.features], dtype=np.float32)
        centered = thumbnails - thumbnails.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(centered, axis=1)
        pairs = []
        for start in range(0, len(hashes), 192):
            stop = min(start + 192, len(hashes))
            distances = np.bitwise_count(hashes[start:stop, None] ^ hashes[None, start:])
            ii, jj = np.where(distances <= 8)
            ii += start
            jj += start
            keep = ii < jj
            pairs.extend(zip(ii[keep].tolist(), jj[keep].tolist(),
                             distances[ii[keep] - start, jj[keep] - start].tolist()))
        self.scope_notes["dhash_candidate_pairs"] = len(pairs)
        for i, j, distance in pairs:
            if self.rows[i]["image_pixel_sha256"] == self.rows[j]["image_pixel_sha256"]:
                continue
            mae = float(np.abs(thumbnails[i] - thumbnails[j]).mean())
            if mae > 6 or min(norm[i], norm[j]) == 0:
                continue
            ncc = float(centered[i] @ centered[j] / (norm[i] * norm[j]))
            if ncc >= 0.98:
                self.duplicates.append(self.duplicate_row(i, j, "near_candidate", distance, mae, ncc))
        for indices in self.pixel_duplicate_index.values():
            if len(indices) < 2:
                continue
            first = indices[0]
            for j in indices[1:]:
                self.duplicates.append(self.duplicate_row(first, j, "exact_pixels", 0, 0, 1))

    def duplicate_row(self, i, j, category, distance, mae, ncc):
        left, right = self.rows[i], self.rows[j]
        return dict(dataset=self.dataset, kind=category,
                    image_a=left["image_id"], image_b=right["image_id"],
                    patient_a=left["patient_id"], patient_b=right["patient_id"],
                    source_a=left["source_split"], source_b=right["source_split"],
                    label_a=left["annotation_status"], label_b=right["annotation_status"],
                    dhash_hamming=distance, thumbnail_mae=round(mae, 5),
                    thumbnail_ncc=round(ncc, 6))

    def propose_split(self):
        patients = sorted({r["patient_id"] for r in self.rows
                           if r["patient_id"] and r["annotation_status"] != "unannotated"})
        counts = CASES[self.dataset]
        if len(patients) != sum(counts):
            raise ValueError(f"{self.dataset}: unexpected number of annotated cases: {len(patients)}")
        patient_set = set(patients)
        links = {(d["patient_a"], d["patient_b"]) for d in self.duplicates
                 if d["patient_a"] in patient_set and d["patient_b"] in patient_set
                 and d["patient_a"] != d["patient_b"]
                 and all(d[f"label_{s}"] != "unannotated" for s in ("a", "b"))}
        for index in self.pixel_duplicate_index.values():
            linked = sorted({self.rows[k]["patient_id"] for k in index
                             if self.rows[k]["annotation_status"] != "unannotated"})
            links.update((linked[0], p) for p in linked[1:])
        frames = np.asarray([[self.frame_counts[(p, status)] for status in
                              ("annotated_positive", "annotated_empty")] for p in patients])
        expect = np.asarray(counts)[:, None] / len(patients) * frames.sum(axis=0)
        rng = np.random.default_rng(SEED)
        all_trials = (np.arange(len(patients)) for _ in range(1)) if self.dataset == "CHASE_DB1" else (
            rng.permutation(len(patients)) for _ in range(12000))
        best = None
        for order in all_trials:
            chunks = np.split(order, np.cumsum(counts)[:-1])
            assignment = {patients[k]: name for name, group in zip(SPLITS, chunks) for k in group}
            across = sum(assignment[a] != assignment[b] for a, b in links)
            observed = np.asarray([frames[group].sum(axis=0) for group in chunks])
            missing_category = int(np.count_nonzero((expect > 0) & (observed == 0)))
            score = (across, missing_category, float(np.sum(np.abs(observed - expect) / (expect + 1))))
            if best is None or score < best[0]:
                best = (score, assignment)
        score, assignment = best
        for row in self.rows:
            row["patient_split"] = assignment.get(row["patient_id"], "")
            row["supervised_use"] = "exclude_unannotated"
            if row["annotation_status"] != "unannotated":
                row["proposed_split"] = row["patient_split"]
                row["supervised_use"] = "include"
        policy = Counter()
        for indices in self.pixel_duplicate_index.values():
            group = [self.rows[k] for k in indices]
            for row in group:
                row["exact_image_group_size"] = len(group)
            labeled = [r for r in group if r["annotation_status"] != "unannotated"]
            if len(labeled) < 2:
                continue
            if len({r["mask_pixel_sha256"] for r in labeled}) > 1:
                policy["discordant_groups"] += 1
                for row in labeled:
                    row["supervised_use"] = "exclude_conflicting_exact_duplicate"
            else:
                policy["concordant_groups"] += 1
                for row in sorted(labeled, key=lambda r: r["image_id"])[1:]:
                    row["supervised_use"] = "exclude_redundant_exact_duplicate"
        self.scope_notes["annotated_exact_duplicate_group_counts"] = dict(policy)
        for duplicate in self.duplicates:
            duplicate.update(proposed_split_a=assignment.get(duplicate["patient_a"], ""),
                             proposed_split_b=assignment.get(duplicate["patient_b"], ""))
        self.scope_notes["cross_split_annotated_patient_pair_constraints"] = score[0]
        for split in SPLITS:
            selected = [r for r in self.rows if r["proposed_split"] == split]
            effective = [r for r in selected if r["supervised_use"] == "include"]
            self.split_counts[split] = {
                "patients": sorted({r["patient_id"] for r in selected}),
                "images": len(selected),
                "positive": sum(r["annotation_status"] == "annotated_positive" for r in selected),
                "empty": sum(r["annotation_status"] == "annotated_empty" for r in selected),
                "effective_patients": len({r["patient_id"] for r in effective}),
                "effective_images": len(effective),
                "effective_positive": sum(r["annotation_status"] == "annotated_positive" for r in effective),
                "effective_empty": sum(r["annotation_status"] == "annotated_empty" for r in effective),
            }

    def summary(self):
        exact = [group for group in self.pixel_duplicate_index.values() if len(group) > 1]
        results = []
        for observer, label_summary in self.label_summaries.items():
            positive = sum(x > 0 for x in label_summary["foreground_pixels"])
            total = len(label_summary["foreground_pixels"])
            sizes = Counter((r["width"], r["height"]) for r in self.rows)
            result = {
                "dataset": self.dataset, "task": TASKS[self.dataset], "evidence": "local_archive",
                "observer": observer, "label_classes": CLASSES[self.dataset],
                "raw_images": len(self.rows), "annotated_images": total,
                "unannotated_images": len(self.rows) - total, "positive_masks": positive,
                "empty_masks": total - positive,
                "verified_patients": len({r["patient_id"] for r in self.rows if r["patient_id"]}),
                "resolution_w_x_h_counts": dict((f"{w}x{h}", n) for (w, h), n in sizes.items()),
                "foreground_ratio_global": sum(label_summary["foreground_pixels"]) /
                                           sum(label_summary["labeled_pixels"]),
                "components_8_connected": len(label_summary["area_px"]),
                "exact_groups": len(exact), "exact_redundant_images": sum(len(g)-1 for g in exact),
                "near_candidate_pairs": sum(d["kind"] == "near_candidate" for d in self.duplicates),
            }
            for metric, values in label_summary.items():
                if metric != "foreground_pixels":
                    result[f"{metric}_q"] = quantiles(values)
            result["component_area_bins_px"] = dict(zip(
                ("1-16", "17-64", "65-256", "257-1024", "1025+"),
                np.histogram(label_summary["area_px"], bins=[1, 17, 65, 257, 1025, np.inf])[0].tolist(),
            ))
            results.append(result)
        return results


def quantiles(values):
    if len(values) == 0:
        return {}
    return dict(zip(("min", "p05", "p25", "p50", "p75", "p95", "max"),
                    np.round(np.percentile(values, [0, 5, 25, 50, 75, 95, 100]), 8).tolist()))


def chase(audit, archive):
    images = [n for n in archive.namelist() if n.lower().endswith(".jpg")]
    masks = {n for n in archive.namelist() if n.lower().endswith(".png")}
    if len(images) != 28 or len(masks) != 56 or len(set(images)) != len(images):
        raise ValueError("CHASE_DB1 expected counts do not match archive")
    for member in sorted(images):
        base = member.removesuffix(".jpg")
        patient, eye = re.fullmatch(r"Image_(\d{2})([LR])", base).groups()
        first, second = f"{base}_1stHO.png", f"{base}_2ndHO.png"
        masks.remove(first)
        masks.remove(second)
        opener = lambda im=member, gt=first: (imread(archive, im), *binary_mask(imread(archive, gt)))
        audit.decoders[base] = opener
        image, target, valid = opener()
        audit.add(image, sample=base, patient=patient, view=eye, image_ref=member,
                  mask_ref=first, mask=(target, valid), alternate_ref=second,
                  alternate=binary_mask(imread(archive, second)))
    if masks or {r["patient_id"] for r in audit.rows} != {f"{i:02}" for i in range(1, 15)}:
        raise ValueError("Unexpected CHASE_DB1 mask or patient IDs")
    for patient in {r["patient_id"] for r in audit.rows}:
        assert {r["view_index"] for r in audit.rows if r["patient_id"] == patient} == {"L", "R"}


def duke(audit, archive):
    members = [n for n in archive.namelist() if re.fullmatch(r"Subject_\d{2}\.mat", Path(n).name)]
    if len(members) != 10:
        raise ValueError("Unexpected number of Duke subject volumes")
    get_fields = ["images", "manualFluid1", "manualFluid2", "manualLayers1", "manualLayers2"]
    per_volume = {}
    for member in sorted(members):
        patient = re.fullmatch(r"Subject_(\d{2})\.mat", Path(member).name)[1]
        mat = load_duke(archive, member, get_fields)
        images, first, second = (mat[name] for name in get_fields[:3])
        if images.shape != first.shape or images.shape != second.shape or images.shape != (496, 768, 61):
            raise ValueError(f"Duke volume dimensions mismatch for {patient}")
        first_frames = np.any(np.isfinite(first), axis=(0, 1))
        second_frames = np.any(np.isfinite(second), axis=(0, 1))
        layers1, layers2 = (mat[name] for name in get_fields[3:])
        if layers1.shape != layers2.shape or layers1.shape != (8, 768, 61):
            raise ValueError(f"Unexpected Duke layer geometry for {patient}: {layers1.shape}, {layers2.shape}")
        layer_frames = [np.any(np.isfinite(layers), axis=(0, 1)) for layers in (layers1, layers2)]
        per_volume[patient] = {"fluid1_labeled": np.flatnonzero(first_frames).tolist(),
                               "fluid2_labeled": np.flatnonzero(second_frames).tolist(),
                               "layer1_labeled": np.flatnonzero(layer_frames[0]).tolist(),
                               "layer2_labeled": np.flatnonzero(layer_frames[1]).tolist(),
                               "manual_fluid1_pixel_codes": np.unique(first[np.isfinite(first)]).astype(int).tolist(),
                               "manual_fluid2_pixel_codes": np.unique(second[np.isfinite(second)]).astype(int).tolist()}
        for k in range(images.shape[2]):
            sample = f"Subject_{patient}_B{k+1:02}"
            def opener(n=member, index=k):
                arrays = load_duke(archive, n, get_fields[:2])
                return arrays["images"][:, :, index], *fluid_mask(arrays["manualFluid1"][:, :, index])
            audit.decoders[sample] = opener
            audit.add(images[:, :, k], sample=sample, patient=patient, view=k+1,
                      image_ref=f"{member}::images[:,:,{k+1}]",
                      mask_ref=f"{member}::manualFluid1[:,:,{k+1}]" if first_frames[k] else "",
                      alternate_ref=f"{member}::manualFluid2[:,:,{k+1}]" if second_frames[k] else "",
                      mask=fluid_mask(first[:, :, k]), alternate=fluid_mask(second[:, :, k]))
    audit.scope_notes["duke_annotated_frames_zero_based"] = per_volume


def ultrasound(audit, archive):
    images = {}
    masks = {}
    test = {}
    for n in archive.namelist():
        if found := re.fullmatch(r"(?:[^/]+/)*train/(\d+_\d+)(_mask)?\.tif", n, re.I):
            group = masks if found[2] else images
            key = found[1]
        elif found := re.fullmatch(r"(?:[^/]+/)*test/(\d+)\.tif", n, re.I):
            group, key = test, found[1]
        elif n.lower().endswith((".tif", ".tiff")):
            raise ValueError(f"Unrecognized ultrasound image path: {n}")
        else:
            continue
        if key in group:
            raise ValueError(f"Repeated ultrasound archive member for {key}")
        group[key] = n
    if images.keys() != masks.keys() or len(images) != 5635 or len(test) != 5508:
        raise ValueError(f"Ultrasound expected pair counts mismatch: {len(images)}, {len(masks)}, {len(test)}")
    with archive.open("train_masks.csv") as f:
        encoding_rows = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")))
    encodings = {f'{r["subject"]}_{r["img"]}': r["pixels"].strip() for r in encoding_rows}
    if len(encodings) != len(encoding_rows) or encodings.keys() != images.keys():
        raise ValueError("Kaggle RLE CSV IDs do not match paired TIFF IDs")
    rle_mismatches = []
    for key, member in sorted(images.items()):
        patient, frame = key.split("_")
        reference = masks[key]
        def opener(n=member, ann=reference):
            return imread(archive, n), *binary_mask(imread(archive, ann))
        audit.decoders[key] = opener
        image, target, valid = opener()
        flat = target.ravel(order="F")
        run_ends = np.flatnonzero(np.diff(np.r_[False, flat, False]))
        encoded = np.column_stack((run_ends[::2] + 1, np.diff(run_ends)[::2])).reshape(-1)
        stored = np.fromstring(encodings[key], sep=" ", dtype=int)
        if not np.array_equal(stored, encoded):
            rle_mismatches.append(key)
        audit.add(image, sample=key, patient=patient, view=frame, image_ref=member,
                  mask_ref=reference, mask=(target, valid), source="official_train")
    for key, member in sorted(test.items(), key=lambda x: int(x[0])):
        audit.add(imread(archive, member), sample=f"test/{key}", patient="", view=key,
                  image_ref=member, source="official_test")
    audit.scope_notes["rle_checked_tiff_pairs"] = len(images)
    audit.scope_notes["rle_different_from_tiff_ids"] = rle_mismatches


def examples(audit):
    positive = sorted((r for r in audit.rows if r["annotation_status"] == "annotated_positive"),
                      key=lambda r: (r["foreground_ratio"], r["image_id"]))
    if not positive:
        return []
    examples = [positive[round((len(positive)-1)*p)] for p in (0.05, 0.50, 0.95)]
    empty = sorted((r for r in audit.rows if r["annotation_status"] == "annotated_empty"),
                   key=lambda r: r["image_id"])
    if empty:
        examples.append(empty[0])
    examples = list({r["image_id"]: r for r in examples}.values())
    figure, axes = plt.subplots(len(examples), 3, figsize=(10, 2.75*len(examples)+0.5),
                                squeeze=False, layout="constrained")
    figure.suptitle(f"{audit.dataset} | native image / manual reference / aligned overlay")
    figure.supxlabel("Blue: target  |  Gray in reference: unannotated pixels  |  Dimensions in pixels", fontsize=9)
    for columns, row in zip(axes, examples):
        image, mask, valid = audit.decoders[row["image_id"]]()
        rgb = np.broadcast_to(image[..., None], (*image.shape, 3)) if image.ndim == 2 else image
        rgb = rgb[:, :, :3].copy()
        overlay = rgb.copy()
        overlay[mask] = (0.22 * rgb[mask] + 0.78 * np.array([86, 180, 233])).astype(np.uint8)
        reference = np.where(valid, mask.astype(float), 0.32)
        for axis, panel in zip(columns, (rgb, reference, overlay)):
            axis.imshow(panel, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axis.set_axis_off()
        columns[0].set_title(f'{row["image_id"]} | {row["width"]} x {row["height"]} px', fontsize=9)
        columns[1].set_title(f'Primary manual mask | {100*row["foreground_ratio"]:.3g}% target', fontsize=9)
        columns[2].set_title("Aligned overlay", fontsize=9)
    output = REPORTS / "visual_samples" / f"{audit.dataset}.png"
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return [r["image_id"] for r in examples]


def csv_value(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) if isinstance(value, (dict, list)) else value


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: csv_value(v) for k, v in row.items()} for row in rows)


def main():
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "visual_samples").mkdir(exist_ok=True)
    mapping, summaries, duplicates, evidence = [], [], [], {}
    for dataset, reader in (("CHASE_DB1", chase), ("Duke_DME", duke), ("Ultrasound_Nerve", ultrasound)):
        file = ROOT / ARCHIVES[dataset]
        if not file.is_file() or file.stat().st_size == 0 or not is_zipfile(file):
            summaries.append(dict(dataset=dataset, task=TASKS[dataset], evidence="archive_unavailable",
                                  label_classes=CLASSES[dataset]))
            continue
        audit = Audit(dataset, file)
        with file.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        print(f"{dataset}: archive verified SHA256 {digest}; auditing files", flush=True)
        with ZipFile(file) as archive:
            reader(audit, archive)
            audit.inspect_duplicates()
            audit.propose_split()
            selected_examples = examples(audit)
        mapping.extend(audit.rows)
        summaries.extend(audit.summary())
        duplicates.extend(audit.duplicates)
        evidence[dataset] = {
            "archive": ARCHIVES[dataset], "bytes": file.stat().st_size, "sha256": digest,
            "method": audit.scope_notes, "proposed_split": audit.split_counts,
            "examples": selected_examples,
        }
        print(f"{dataset}: {len(audit.rows)} images; audit complete", flush=True)
    summaries.append(dict(dataset="AROI", task=TASKS["AROI"], evidence="access_approval_missing",
                          label_classes=CLASSES["AROI"]))
    write_csv(REPORTS / "dataset_statistics.csv", summaries)
    write_csv(REPORTS / "patient_mapping.csv", mapping, ROW_FIELDS)
    write_csv(REPORTS / "phase00_duplicate_candidates.csv", duplicates,
              ["dataset", "kind", "image_a", "image_b", "patient_a", "patient_b", "source_a",
               "source_b", "label_a", "label_b", "dhash_hamming", "thumbnail_mae", "thumbnail_ncc",
               "proposed_split_a", "proposed_split_b"])
    evidence["seed"] = SEED
    with (REPORTS / "phase00_evidence.json").open("w", encoding="utf-8") as f:
        json.dump(evidence, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
