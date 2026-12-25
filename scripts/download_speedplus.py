#!/usr/bin/env python3
"""
Fast Multi-Threaded Python Downloader & Selective Extractor for ESA SPEED+ v2
(Zenodo Record 5588480, 16.9 GB) with Zenodo-compliant GET Range headers & aria2c fallback.
"""
import os
import sys
import json
import time
import shutil
import zipfile
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ZENODO_RECORD_URL = "https://zenodo.org/records/5588480"
ZENODO_FILE_URL = "https://zenodo.org/records/5588480/files/speedplusv2.zip?download=1"
OUT_ZIP = Path("data/speedplusv2.zip")
OUT_DIR = Path("data/speedplusv2")
MARKER_FILE = OUT_DIR / ".extract_complete.json"

SYNTHETIC_LIMIT = int(os.environ.get("SPEEDPLUS_SYNTHETIC_LIMIT", "8000"))
NUM_WORKERS = int(os.environ.get("SPEEDPLUS_WORKERS", "12"))
CHUNK_SIZE = 8 * 1024 * 1024

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "*/*",
    "Referer": ZENODO_RECORD_URL,
}

def _get_remote_size(url: str) -> int:
    req = urllib.request.Request(url, headers={**HEADERS, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        cr = resp.headers.get("Content-Range", "")
        if "/" in cr:
            return int(cr.split("/")[-1])
        return int(resp.headers.get("Content-Length", 0))

def _download_chunk(url: str, start: int, end: int) -> tuple[int, bytes]:
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={**HEADERS, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
                if len(data) == (end - start + 1):
                    return start, data
        except Exception:
            time.sleep(min(2 ** attempt, 15))
    raise RuntimeError(f"Failed chunk {start}-{end}")

def fast_parallel_download(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    state_file = dest.with_suffix(".zip.chunks.json")

    try:
        total_size = _get_remote_size(url)
    except Exception as e:
        print(f"[warn] Direct Python range probe failed ({e}); falling back to aria2c/curl...")
        if shutil.which("aria2c"):
            cmd = ["aria2c", "-c", "-x", "16", "-s", "16", "-k", "1M", f"--referer={ZENODO_RECORD_URL}", url, "-d", str(dest.parent), "-o", dest.name]
            return subprocess.run(cmd).returncode == 0
        cmd = ["curl", "-L", "-C", "-", "-A", HEADERS["User-Agent"], "-e", ZENODO_RECORD_URL, url, "-o", str(dest)]
        return subprocess.run(cmd).returncode == 0

    completed = set()
    if dest.exists() and state_file.exists():
        try:
            meta = json.loads(state_file.read_text())
            if meta.get("total_size") == total_size:
                completed = set(meta.get("completed", []))
        except Exception:
            completed = set()
    elif dest.exists() and not state_file.exists():
        existing_bytes = dest.stat().st_size
        if existing_bytes == total_size:
            return True
        prefix_chunks = existing_bytes // CHUNK_SIZE
        completed = set(range(prefix_chunks))
        with open(dest, "r+b") as f:
            f.truncate(total_size)
    else:
        with open(dest, "wb") as f:
            f.truncate(total_size)

    num_chunks = (total_size + CHUNK_SIZE - 1) // CHUNK_SIZE
    pending = [c for c in range(num_chunks) if c not in completed]
    print(f"[download] Total: {total_size / 1e9:.2f} GB | Workers: {NUM_WORKERS} | Done: {len(completed)}/{num_chunks}")

    if not pending:
        return True

    t0 = time.time()
    bytes_session = 0
    with open(dest, "r+b") as f_out, ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
        futures = {pool.submit(_download_chunk, url, cid * CHUNK_SIZE, min((cid + 1) * CHUNK_SIZE - 1, total_size - 1)): cid for cid in pending}
        for idx, fut in enumerate(as_completed(futures), 1):
            start_off, data = fut.result()
            f_out.seek(start_off)
            f_out.write(data)
            completed.add(futures[fut])
            bytes_session += len(data)
            if idx % 16 == 0 or len(completed) == num_chunks:
                f_out.flush()
                state_file.write_text(json.dumps({"total_size": total_size, "completed": sorted(completed)}))
                elapsed = max(time.time() - t0, 1e-3)
                speed_mb = (bytes_session / 1e6) / elapsed
                done_gb = min((len(completed) * CHUNK_SIZE) / 1e9, total_size / 1e9)
                eta_min = max(0.0, (total_size - len(completed) * CHUNK_SIZE) / max(bytes_session / elapsed, 1.0)) / 60.0
                print(f"  [{len(completed)}/{num_chunks}] {done_gb:.2f}/{total_size/1e9:.2f} GB | {speed_mb:.2f} MB/s | ETA: {eta_min:.1f} min")

    if state_file.exists():
        state_file.unlink()
    return True

def _find_root(members):
    tops = {m.split("/", 1)[0] for m in members if "/" in m}
    if len(tops) == 1:
        only = next(iter(tops))
        if all(m.split("/", 1)[0] == only for m in members):
            return only + "/"
    return ""

def _should_keep(member: str, root: str, synth_counter: dict) -> bool:
    if member.endswith("/"):
        return False
    rel = member[len(root):] if root and member.startswith(root) else member
    if member.endswith(".json") or rel.startswith(("sunlamp/", "lightbox/")):
        return True
    if rel.startswith("synthetic/images/") and (SYNTHETIC_LIMIT == 0 or synth_counter["kept"] < SYNTHETIC_LIMIT):
        synth_counter["kept"] += 1
        return True
    return False

def main() -> int:
    if MARKER_FILE.exists():
        print(f"[skip] SPEED+ v2 already extracted at {OUT_DIR}")
        return 0
    if not fast_parallel_download(ZENODO_FILE_URL, OUT_ZIP):
        return 1
    with zipfile.ZipFile(OUT_ZIP, "r") as zf:
        if zf.testzip() is not None:
            print("[error] ZIP corrupted! Remove data/speedplusv2.zip and re-run.")
            return 1
        members = zf.namelist()
        root = _find_root(members)
        synth_counter = {"kept": 0}
        keep = [m for m in members if _should_keep(m, root, synth_counter)]
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[extract] Extracting {len(keep)}/{len(members)} files to {OUT_DIR}...")
        for i, m in enumerate(keep, 1):
            zf.extract(m, OUT_DIR)
            if i % 2000 == 0 or i == len(keep):
                print(f"  extracted {i}/{len(keep)}")
    MARKER_FILE.write_text(json.dumps({"synthetic_kept": synth_counter["kept"]}, indent=2))
    print(f"[ok] SPEED+ v2 ready at {OUT_DIR}!")
    return 0

if __name__ == "__main__":
    sys.exit(main())
