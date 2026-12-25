"""Fetch and SHA-256 verify all runtime checkpoints for the 10 live MicroSeg Studio models.

Uses only the Python standard library so it can run before ML dependencies are installed.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.paths import ROOT, weight_path

REPO_SLUG = "sycg767/medical-small-structure-segmentation"
RELEASE_TAG = "v1.5-weights"
MEMBER_B_REPO = "https://github.com/Alwz0728/B.git"
MEMBER_B_DIR = ROOT / "outputs" / "member_b_delivery"

MEDSAM_BASE = (
    "checkpoints/medsam/shared/medsam_vit_b.pth",
    "34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74",
    "https://zenodo.org/records/10689643/files/medsam_vit_b.pth?download=1",
)

SEGMOTE_WEIGHTS: tuple[tuple[str, str], ...] = (
    (
        "checkpoints/medsam/segmote/medsam_chase_db1_joint_segmote.pth",
        "567ef1998213919abc38f9d0271ca2b9a2924749d40c064e4580955d82deb4bf",
    ),
    (
        "checkpoints/medsam/segmote/medsam_duke_dme_joint_segmote.pth",
        "e0c320b89d8a46b91956942883d1d704aa02670776859d812b5327a5967c83a9",
    ),
    (
        "checkpoints/medsam/segmote/medsam_octa500_faz_joint_segmote.pth",
        "55f0dbd6247feea23cd090657ff435dc63245908885bccd8f8fba1439707b876",
    ),
    (
        "checkpoints/medsam/segmote/medsam_ultrasound_joint_segmote.pth",
        "9585d8019d44f752a6f44810d6410433198ab2dc33ab87374a973edf02e6cfa1",
    ),
)

UNET_MIRROR: tuple[tuple[str, str, str], ...] = (
    (
        "B-handoff/checkpoints/unet/chase_db1/B-EXP-001.pt",
        "checkpoints/unet/chase_db1/B-EXP-001.pt",
        "74d08e2100460518dc40cc728e517016f8a1ac4d3eb586c838021b9cd40a78dd",
    ),
    (
        "B-handoff/checkpoints/unet/duke_dme/B-EXP-002.pt",
        "checkpoints/unet/duke_dme/B-EXP-002.pt",
        "922f81f43923d721eb5a8ed0591cda7c60623c729699b4a1c5eae764f6a2f5a5",
    ),
    (
        "B-handoff/checkpoints/unet/ultrasound/B-EXP-003.pt",
        "checkpoints/unet/ultrasound/B-EXP-003.pt",
        "ac4f603d620e2faff301af2a69c4d2901b180ca594e1d7ad2fcdf03c39455a35",
    ),
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_file(path: Path, expected_sha256: str, label: str) -> bool:
    if not path.is_file():
        return False
    actual = sha256(path)
    if actual != expected_sha256:
        raise ValueError(f"{label} SHA256 mismatch: expected {expected_sha256}, got {actual}")
    return True


def download_atomic(url: str, dest: Path, expected_sha256: str, label: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    if partial.exists():
        partial.unlink()
    print(f"Downloading {label} -> {dest}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "microseg-fetch-weights/1.0"})
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token and "github.com" in url:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, partial.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        verify_file(partial, expected_sha256, label)
        partial.replace(dest)
    except Exception:
        if partial.exists():
            partial.unlink()
        raise


def ensure_medsam(verify_only: bool) -> None:
    rel, digest, url = MEDSAM_BASE
    dest = weight_path(rel)
    if verify_file(dest, digest, rel):
        print(f"PASS  {rel} ({digest[:12]})")
        return
    if verify_only:
        raise FileNotFoundError(f"Missing checkpoint: {dest}")
    download_atomic(url, dest, digest, rel)
    print(f"PASS  {rel} ({digest[:12]})")


def ensure_segmote(verify_only: bool, release_tag: str) -> None:
    for rel, digest in SEGMOTE_WEIGHTS:
        dest = weight_path(rel)
        if verify_file(dest, digest, rel):
            print(f"PASS  {rel} ({digest[:12]})")
            continue
        if verify_only:
            raise FileNotFoundError(f"Missing checkpoint: {dest}")
        asset = Path(rel).name
        url = f"https://github.com/{REPO_SLUG}/releases/download/{release_tag}/{asset}"
        try:
            download_atomic(url, dest, digest, rel)
        except Exception as err:
            if shutil.which("gh"):
                print(f"HTTP download failed ({err}); falling back to `gh release download`...", flush=True)
                dest.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    ["gh", "release", "download", release_tag, "-R", REPO_SLUG, "-p", asset, "-D", str(dest.parent), "--clobber"],
                    check=True,
                )
                verify_file(dest, digest, rel)
            else:
                raise
        print(f"PASS  {rel} ({digest[:12]})")


def ensure_member_b(verify_only: bool) -> None:
    handoff = MEMBER_B_DIR / "B-handoff"
    if not (handoff / "verify.py").is_file():
        if verify_only:
            raise FileNotFoundError(f"Missing Member B delivery: {handoff}")
        MEMBER_B_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "lfs", "install"], check=True)
        subprocess.run(["git", "clone", MEMBER_B_REPO, str(MEMBER_B_DIR)], check=True)
        subprocess.run(["git", "-C", str(MEMBER_B_DIR), "lfs", "pull"], check=True)
    elif not verify_only:
        subprocess.run(["git", "-C", str(MEMBER_B_DIR), "pull", "--ff-only"], check=True)
        subprocess.run(["git", "-C", str(MEMBER_B_DIR), "lfs", "pull"], check=True)

    subprocess.run([sys.executable, "-B", str(handoff / "verify.py")], check=True)

    for src_rel, dst_rel, digest in UNET_MIRROR:
        src = MEMBER_B_DIR / src_rel
        dst = weight_path(dst_rel)
        if not verify_file(dst, digest, dst_rel):
            if verify_only:
                raise FileNotFoundError(f"Missing mirrored U-Net checkpoint: {dst}")
            verify_file(src, digest, src_rel)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            verify_file(dst, digest, dst_rel)
        print(f"PASS  {dst_rel} ({digest[:12]})")


def install_nnunet_from_archive() -> None:
    archive = MEMBER_B_DIR / "B-handoff" / "training" / "source.zip"
    if not archive.is_file():
        raise FileNotFoundError(f"Member B training archive not found: {archive}. Fetch member_b first.")
    with tempfile.TemporaryDirectory() as tmp:
        inner = Path(tmp) / "nnUNet-master.zip"
        with zipfile.ZipFile(archive) as outer:
            inner.write_bytes(outer.read("project/experiments/B_nnUNet2d_015_018/nnUNet-master.zip"))
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation", str(inner)],
            check=True,
        )
    print("PASS  nnunetv2==2.9.0 installed from Member B archive")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        nargs="+",
        choices=("medsam", "segmote", "member_b"),
        default=("medsam", "segmote", "member_b"),
        help="Subset of checkpoint bundles to fetch/verify.",
    )
    parser.add_argument("--release-tag", default=RELEASE_TAG, help="GitHub Release tag hosting SegMoTE weights.")
    parser.add_argument("--verify-only", action="store_true", help="Verify local weights without downloading.")
    parser.add_argument(
        "--install-nnunet",
        action="store_true",
        help="Install nnunetv2==2.9.0 from Member B's bundled source archive into the current Python environment.",
    )
    args = parser.parse_args()

    selected = set(args.only)
    if "medsam" in selected:
        ensure_medsam(args.verify_only)
    if "segmote" in selected:
        ensure_segmote(args.verify_only, args.release_tag)
    if "member_b" in selected:
        ensure_member_b(args.verify_only)
    if args.install_nnunet:
        install_nnunet_from_archive()
    print("ALL REQUESTED WEIGHT CHECKS PASSED")


if __name__ == "__main__":
    main()
