from pathlib import Path
import subprocess, sys, hashlib, os, time
from concurrent.futures import ThreadPoolExecutor

FILES = {
    "octa": ("octa.parquet", 198248714, "71fbe2d5cad507e4f747c5e16615c10710cc3c7fc18b96f16ee3848423b2b3f0",
             "https://hf-mirror.com/datasets/MaybeRichard/zju-eye-pretrain/resolve/main/data/public_new/public_octa500_octa_enface-00000-of-00001.parquet"),
    "sam": ("sam_vit_h_4b8939.pth", 2564550879, "a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e",
            "https://hf-mirror.com/ybelkada/segment-anything/resolve/main/checkpoints/sam_vit_h_4b8939.pth"),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(which):
    name, size, sha, url = FILES[which]
    final = Path(name)
    if final.is_file() and digest(final) == sha:
        return
    tmp = Path(name + ".ranges")
    block = 2 * 1024**2
    offsets = list(range(0, size, block))
    with tmp.open("w+b") as out:
        out.truncate(size)

        def fetch(start):
            stop = min(size, start + block)
            for attempt in range(6):
                result = subprocess.run(["curl","-fsSL","--connect-timeout","15","--max-time","75",
                    "--max-filesize", str(block), "-r", f"{start}-{stop-1}", url], stdout=subprocess.PIPE)
                if len(result.stdout) == stop-start and not result.returncode:
                    if os.pwrite(out.fileno(), result.stdout, start) != stop-start:
                        raise IOError("Short disk write")
                    return
                time.sleep(2**attempt)
            raise IOError(f"Failed to fetch range at {start}")

        with ThreadPoolExecutor(max_workers=6) as pool:
            for n, _ in enumerate(pool.map(fetch, offsets[::-1]),1):
                if n == 1 or n%20 == 0:
                    print(which, n, len(offsets), flush=True)
        os.fsync(out.fileno())
    if digest(tmp) != sha:
        raise ValueError("Bad file checksum")
    os.replace(tmp, final)
    print(which, "verified", sha, flush=True)


if __name__ == "__main__":
    get(sys.argv[1])
