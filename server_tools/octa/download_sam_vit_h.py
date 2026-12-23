#!/usr/bin/env python3
"""Resumable, SHA256-verified parallel range downloader for SAM ViT-H checkpoint.

Reuses any existing contiguous prefix from prior partial downloads, respects
server rate limits with exponential backoff, persists chunk completion state
for clean resume, verifies exact byte length and SHA256, and atomically moves
the verified checkpoint into place.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DEFAULT_FILENAME = "sam_vit_h_4b8939.pth"
EXPECTED_SIZE = 2564550879
EXPECTED_SHA256 = "a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e"

MIRROR_URLS = [
    "https://modelscope.cn/models/libfishopen/segment_anything/resolve/master/sam_vit_h_4b8939.pth",
    "https://modelscope.cn/models/yatengLG/ISAT_with_segment_anything_checkpoints/resolve/master/checkpoints/sam_vit_h_4b8939.pth",
    "https://hf-mirror.com/ybelkada/segment-anything/resolve/main/checkpoints/sam_vit_h_4b8939.pth",
    "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def seed_from_prefix(prefix_path: Path, part_path: Path, chunk_size: int) -> list[int]:
    """Copy whole leading chunks from an existing sequential partial file."""
    if not prefix_path.is_file():
        return []
    psize = prefix_path.stat().st_size
    n_full = min(psize, EXPECTED_SIZE) // chunk_size
    if n_full <= 0:
        return []
    done = []
    with prefix_path.open("rb") as src, part_path.open("r+b") as dst:
        for idx in range(n_full):
            off = idx * chunk_size
            data = src.read(chunk_size)
            if len(data) != chunk_size:
                break
            os.pwrite(dst.fileno(), data, off)
            done.append(idx)
        os.fsync(dst.fileno())
    print(f"[seed] reused {len(done)} chunks ({len(done) * chunk_size / 1048576:.1f} MiB) from {prefix_path.name}", flush=True)
    return done


def download_sam(
    out_dir: Path,
    chunk_mb: int = 8,
    workers: int = 8,
    seed_prefix: Path | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / DEFAULT_FILENAME
    if final_path.is_file() and final_path.stat().st_size == EXPECTED_SIZE:
        actual = sha256_file(final_path)
        if actual == EXPECTED_SHA256:
            print(f"[ok] already verified: {final_path} ({actual})", flush=True)
            return final_path
        raise RuntimeError(f"Existing {final_path} failed SHA256: {actual}")

    chunk_size = chunk_mb * 1024 * 1024
    num_chunks = (EXPECTED_SIZE + chunk_size - 1) // chunk_size
    part_path = out_dir / f"{DEFAULT_FILENAME}.dl.partial"
    state_path = out_dir / f"{DEFAULT_FILENAME}.dl.state.json"

    completed: set[int] = set()
    if state_path.is_file() and part_path.is_file() and part_path.stat().st_size == EXPECTED_SIZE:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("chunk_size") == chunk_size and state.get("expected_size") == EXPECTED_SIZE:
            completed = set(state.get("completed", []))
            print(f"[resume] loaded {len(completed)}/{num_chunks} completed chunks", flush=True)

    if not part_path.is_file() or part_path.stat().st_size != EXPECTED_SIZE:
        with part_path.open("wb") as f:
            f.truncate(EXPECTED_SIZE)
        completed = set()
        if seed_prefix is not None and seed_prefix.is_file():
            completed.update(seed_from_prefix(seed_prefix, part_path, chunk_size))
            state_path.write_text(
                json.dumps(
                    {
                        "chunk_size": chunk_size,
                        "expected_size": EXPECTED_SIZE,
                        "completed": sorted(completed),
                    }
                ),
                encoding="utf-8",
            )

    pending = [i for i in range(num_chunks) if i not in completed]
    print(f"[start] total={num_chunks} chunks ({chunk_mb} MiB), pending={len(pending)}, workers={workers}", flush=True)

    fd = os.open(str(part_path), os.O_RDWR)
    lock = threading.Lock()
    t0 = time.time()
    bytes_done_session = 0

    def save_state() -> None:
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "chunk_size": chunk_size,
                    "expected_size": EXPECTED_SIZE,
                    "completed": sorted(completed),
                }
            ),
            encoding="utf-8",
        )
        os.replace(tmp, state_path)

    def fetch_chunk(idx: int) -> int:
        start = idx * chunk_size
        stop = min(EXPECTED_SIZE, start + chunk_size)
        want = stop - start
        for attempt in range(10):
            url = MIRROR_URLS[attempt % 2] if attempt < 6 else MIRROR_URLS[attempt % len(MIRROR_URLS)]
            cmd = [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "15",
                "--max-time",
                "120",
                "-r",
                f"{start}-{stop - 1}",
                url,
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if res.returncode == 0 and len(res.stdout) == want:
                written = os.pwrite(fd, res.stdout, start)
                if written != want:
                    raise IOError(f"Short pwrite at chunk {idx}: {written}/{want}")
                return want
            time.sleep(min(20, 1.5 * (1.7 ** attempt)))
        raise IOError(f"Failed chunk {idx} ({start}-{stop - 1}) after retries")

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(fetch_chunk, idx): idx for idx in pending}
            for fut in as_completed(futs):
                idx = futs[fut]
                nbytes = fut.result()
                with lock:
                    completed.add(idx)
                    bytes_done_session += nbytes
                    if len(completed) % 10 == 0 or len(completed) == num_chunks:
                        save_state()
                        elapsed = max(time.time() - t0, 0.1)
                        mbps = (bytes_done_session / 1048576.0) / elapsed
                        pct = 100.0 * len(completed) / num_chunks
                        print(
                            f"[progress] {len(completed)}/{num_chunks} ({pct:.1f}%) "
                            f"session_speed={mbps:.2f} MiB/s",
                            flush=True,
                        )
        os.fsync(fd)
    finally:
        os.close(fd)

    if len(completed) != num_chunks:
        raise RuntimeError(f"Incomplete download: {len(completed)}/{num_chunks}")

    print("[verify] computing SHA256...", flush=True)
    actual = sha256_file(part_path)
    if actual != EXPECTED_SHA256:
        raise ValueError(f"SHA256 mismatch: got {actual}, expected {EXPECTED_SHA256}")

    os.replace(part_path, final_path)
    if state_path.is_file():
        state_path.unlink()
    print(f"[verified] {final_path} size={final_path.stat().st_size} sha256={actual}", flush=True)
    return final_path


def main() -> None:
    p = argparse.ArgumentParser(description="Download and verify official SAM ViT-H checkpoint.")
    p.add_argument("--out-dir", type=Path, default=Path("/root/cv-work-sam-octa/inputs"))
    p.add_argument("--chunk-mb", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed-prefix", type=Path, default=None)
    args = p.parse_args()
    download_sam(args.out_dir, chunk_mb=args.chunk_mb, workers=args.workers, seed_prefix=args.seed_prefix)


if __name__ == "__main__":
    main()
