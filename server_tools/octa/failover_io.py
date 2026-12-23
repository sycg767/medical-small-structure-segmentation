"""Local atomic closure and OSS mirror failover protocol (JSRY PPU Section 2.3).

Implements two-phase persistence:
1. Atomic local closure on `LOCAL_FAILOVER_ROOT` (`.partial` + flush + `os.fsync`
   + atomic `os.replace` + reopen & SHA256 verification).
2. Best-effort mirror to `PROJECT_ROOT` (`/workspace/research/cv-work-sam-octa`)
   using temporary file, atomic rename, size/SHA256 readback check.
3. On OSS I/O failure (`errno 5` / `EIO` / quota / mount error), transitions status
   cleanly to `RUNNING_LOCAL_FAILOVER` -> `LOCAL_COMPLETE_OSS_MIRROR_PENDING`,
   retaining verified local manifest without losing scientific state.
4. Supports deterministic replay sync (`replay_sync_to_mirror`) once OSS recovers,
   emitting a verified sync receipt and transitioning to `OSS_MIRRORED_COMPLETE`.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def atomic_write_file(dest: Path, data: bytes) -> dict[str, Any]:
    """Write bytes atomically via .partial + fsync + replace, then reopen & SHA verify."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    expected_sha = hashlib.sha256(data).hexdigest()
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dest)

    # Reopen and verify size + SHA256
    actual_size = dest.stat().st_size
    actual_sha = sha256_file(dest)
    if actual_size != len(data) or actual_sha != expected_sha:
        raise IOError(
            f"Readback verification failed for {dest}: "
            f"size={actual_size}/{len(data)}, sha={actual_sha}/{expected_sha}"
        )
    return {"path": str(dest), "size_bytes": actual_size, "sha256": actual_sha}


def atomic_copy_verified(src: Path, dest: Path, expected_sha: str | None = None) -> dict[str, Any]:
    """Copy a closed local artifact to a mirror target atomically with readback SHA check."""
    src_size = src.stat().st_size
    src_sha = expected_sha or sha256_file(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    with src.open("rb") as fin, tmp.open("wb") as fout:
        shutil.copyfileobj(fin, fout, length=4 * 1024 * 1024)
        fout.flush()
        os.fsync(fout.fileno())
    os.replace(tmp, dest)

    got_size = dest.stat().st_size
    got_sha = sha256_file(dest)
    if got_size != src_size or got_sha != src_sha:
        raise IOError(
            f"Mirror readback mismatch for {dest}: "
            f"size={got_size}/{src_size}, sha={got_sha}/{src_sha}"
        )
    return {"src": str(src), "dest": str(dest), "size_bytes": got_size, "sha256": got_sha}


def probe_oss_writable(target_dir: Path) -> dict[str, Any]:
    """Perform a real directory creation + atomic write + readback + cleanup probe."""
    probe_file = target_dir / f".oss_write_probe_{os.getpid()}"
    payload = b"sam-octa-oss-write-probe\n"
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        info = atomic_write_file(probe_file, payload)
        probe_file.unlink(missing_ok=True)
        return {"writable": True, "target": str(target_dir), "error": None, "probe_sha256": info["sha256"]}
    except OSError as exc:
        return {
            "writable": False,
            "target": str(target_dir),
            "errno": exc.errno,
            "errno_name": errno.errorcode.get(exc.errno, "UNKNOWN") if exc.errno else None,
            "error": str(exc),
        }


class FailoverRunStore:
    """Manages local atomic artifacts and OSS mirror failover state for a single run."""

    def __init__(
        self,
        local_failover_root: Path,
        oss_mirror_root: Path,
        run_id: str,
        device_name: str = "PPU-ZW810E",
        simulate_oss_failure: bool = False,
    ) -> None:
        self.local_root = Path(local_failover_root) / run_id
        self.oss_root = Path(oss_mirror_root) / run_id
        self.run_id = run_id
        self.device_name = device_name
        self.simulate_oss_failure = simulate_oss_failure
        self.local_root.mkdir(parents=True, exist_ok=True)
        self.artifacts: list[dict[str, Any]] = []
        self.oss_status = "NORMAL"
        self.oss_error: str | None = None

    def save_bytes(self, relpath: str, data: bytes) -> dict[str, Any]:
        """Phase 1: atomic local closure. Phase 2: attempt OSS mirror or transition to failover."""
        local_path = self.local_root / relpath
        local_rec = atomic_write_file(local_path, data)
        rec = {
            "relpath": relpath,
            "local_path": str(local_path),
            "size_bytes": local_rec["size_bytes"],
            "sha256": local_rec["sha256"],
            "mirrored": False,
            "mirror_path": str(self.oss_root / relpath),
        }
        try:
            if self.simulate_oss_failure:
                raise OSError(errno.EIO, "Simulated OSS Input/output error (errno 5)")
            atomic_copy_verified(local_path, self.oss_root / relpath, expected_sha=local_rec["sha256"])
            rec["mirrored"] = True
        except OSError as exc:
            self.oss_status = "RUNNING_LOCAL_FAILOVER"
            self.oss_error = str(exc)
        self._upsert_artifact(rec)
        return rec

    def _upsert_artifact(self, rec: dict[str, Any]) -> None:
        self.artifacts = [a for a in self.artifacts if a["relpath"] != rec["relpath"]]
        self.artifacts.append(rec)

    def register_existing_local(self, relpath: str) -> dict[str, Any]:
        """Register an already atomically-written local file (e.g. torch checkpoint) and try mirroring."""
        local_path = self.local_root / relpath
        if not local_path.is_file():
            raise FileNotFoundError(local_path)
        size = local_path.stat().st_size
        sha = sha256_file(local_path)
        rec = {
            "relpath": relpath,
            "local_path": str(local_path),
            "size_bytes": size,
            "sha256": sha,
            "mirrored": False,
            "mirror_path": str(self.oss_root / relpath),
        }
        try:
            if self.simulate_oss_failure:
                raise OSError(errno.EIO, "Simulated OSS Input/output error (errno 5)")
            atomic_copy_verified(local_path, self.oss_root / relpath, expected_sha=sha)
            rec["mirrored"] = True
        except OSError as exc:
            self.oss_status = "RUNNING_LOCAL_FAILOVER"
            self.oss_error = str(exc)
        self._upsert_artifact(rec)
        return rec

    def finalize_manifest(self) -> tuple[Path, dict[str, Any]]:
        """Close local manifest and mark LOCAL_COMPLETE_OSS_MIRROR_PENDING or OSS_MIRRORED_COMPLETE."""
        all_mirrored = all(a["mirrored"] for a in self.artifacts) and self.oss_status == "NORMAL"
        final_status = "OSS_MIRRORED_COMPLETE" if all_mirrored else "LOCAL_COMPLETE_OSS_MIRROR_PENDING"
        self.oss_status = final_status
        usage = shutil.disk_usage(self.local_root)
        manifest = {
            "run_id": self.run_id,
            "hostname": socket.gethostname(),
            "device": self.device_name,
            "local_failover_root": str(self.local_root),
            "oss_mirror_root": str(self.oss_root),
            "local_free_bytes": int(usage.free),
            "oss_failover_status": final_status,
            "oss_last_error": self.oss_error,
            "finalized_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "artifacts": self.artifacts,
        }
        manifest_path = self.local_root / "failover_manifest.json"
        atomic_write_file(manifest_path, (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
        return manifest_path, manifest


def replay_sync_to_mirror(manifest_path: Path, mirror_root_override: Path | None = None) -> dict[str, Any]:
    """Replay-sync every artifact in a local failover manifest to a recovered mirror target."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    target_root = Path(mirror_root_override) if mirror_root_override else Path(manifest["oss_mirror_root"])
    synced = []
    for item in manifest["artifacts"]:
        src = Path(item["local_path"])
        dest = target_root / item["relpath"]
        # Re-verify local source integrity first
        if sha256_file(src) != item["sha256"]:
            raise ValueError(f"Local source corrupted before sync: {src}")
        res = atomic_copy_verified(src, dest, expected_sha=item["sha256"])
        synced.append(res)

    receipt = {
        "run_id": manifest["run_id"],
        "synced_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target_root": str(target_root),
        "file_count": len(synced),
        "files": synced,
        "oss_failover_status": "OSS_MIRRORED_COMPLETE",
    }
    receipt_bytes = (json.dumps(receipt, indent=2) + "\n").encode("utf-8")
    atomic_write_file(manifest_path.parent / "oss_sync_receipt.json", receipt_bytes)
    atomic_write_file(target_root / "oss_sync_receipt.json", receipt_bytes)

    manifest["oss_failover_status"] = "OSS_MIRRORED_COMPLETE"
    manifest["oss_sync_receipt_path"] = str(manifest_path.parent / "oss_sync_receipt.json")
    for item in manifest["artifacts"]:
        item["mirrored"] = True
    atomic_write_file(manifest_path, (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    return receipt
