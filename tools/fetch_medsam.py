"""Fetch the official MedSAM ViT-B release and verify the publisher checksum."""

import hashlib
import subprocess
from shared.paths import weight_path

URL = "https://zenodo.org/records/10689643/files/medsam_vit_b.pth?download=1"
SIZE = 375049145
PUBLISHED_MD5 = "3bb6db55bd0c9ca30b61248bca72f8d6"
DEST = weight_path("checkpoints/medsam/shared/medsam_vit_b.pth")


def digest(path, algorithm):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def verify(path):
    if path.stat().st_size != SIZE or digest(path, "md5") != PUBLISHED_MD5:
        raise ValueError("File differs from the Zenodo ViT-B release")
    print(f"Verified {SIZE} bytes\nMD5 {PUBLISHED_MD5}\nSHA256 {digest(path, 'sha256')}", flush=True)


if __name__ == "__main__":
    print(URL, flush=True)
    if DEST.is_file():
        verify(DEST)
    else:
        DEST.parent.mkdir(parents=True, exist_ok=True)
        partial = DEST.with_suffix(".pth.download")
        with partial.open("xb"):
            pass
        subprocess.run(["curl", "--fail", "--location", "--connect-timeout", "15", "--max-time", "600",
                        "--silent", "--show-error", "--output", str(partial), URL], check=True)
        verify(partial)
        partial.rename(DEST)
