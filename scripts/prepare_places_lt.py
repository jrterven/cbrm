#!/usr/bin/env python
"""Download Places365-Standard (256x256) and prepare Places-LT folder structure.

Usage:
    python scripts/prepare_places_lt.py

This will:
1. Download Places-LT split files (train/test/val) from OLTR
2. Download Places365 categories + val annotations
3. Download Places365 train_256.tar (26 GB) and val_256.tar (525 MB)
4. Extract train and reorganize: data_256/a/airfield -> train/airfield (symlinks)
5. Extract val and reorganize: val_256/Places365_val_*.jpg -> val/<class>/ (symlinks)
6. Verify split files resolve to actual images

Final structure:
    /mnt/data/Places_LT/
        Places_LT_train.txt
        Places_LT_test.txt
        Places_LT_val.txt
        categories_places365.txt
        places365_val.txt
        train/<scene_class>/<filename>.jpg  (symlinks to data_256/<letter>/<class>/)
        val/<scene_class>/Places365_val_*.jpg  (symlinks to val_256/)
        data_256/  (raw extracted train images)
        val_256/   (raw extracted val images, flat)
"""
import os
import sys
import time
import tarfile
import urllib.request
from pathlib import Path

DATA_ROOT = Path("/mnt/data/Places_LT")
CACHE_DIR = Path("/mnt/data/.places_cache")

# URLs
LT_BASE = "https://raw.githubusercontent.com/KaihuaTang/Long-Tailed-Recognition.pytorch/master/classification/data/Places_LT"
PLACES_BASE = "https://data.csail.mit.edu/places/places365"

LT_FILES = ["Places_LT_train.txt", "Places_LT_test.txt", "Places_LT_val.txt"]


def download(url: str, dest: Path, desc: str = "") -> None:
    """Download with resume support and progress reporting."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        # Probe expected size
        try:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=30) as r:
                total = int(r.headers.get("Content-Length", "0"))
            if total > 0 and dest.stat().st_size == total:
                print(f"  [skip] {desc or dest.name} already complete ({total} bytes)")
                return
        except Exception:
            pass

    # Resume if partial file exists
    headers = {}
    mode = "wb"
    existing = 0
    if dest.exists():
        existing = dest.stat().st_size
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"
        print(f"  Resuming {desc or dest.name} from {existing} bytes")

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        total = int(r.headers.get("Content-Length", "0")) + existing
        chunk = 1024 * 1024  # 1 MB
        downloaded = existing
        t0 = time.time()
        with open(dest, mode) as f:
            while True:
                buf = r.read(chunk)
                if not buf:
                    break
                f.write(buf)
                downloaded += len(buf)
                if downloaded % (50 * chunk) == 0 or downloaded == total:
                    elapsed = time.time() - t0
                    speed = (downloaded - existing) / elapsed / 1e6 if elapsed > 0 else 0
                    pct = 100 * downloaded / total if total else 0
                    eta = (total - downloaded) / ((downloaded - existing) / elapsed) if elapsed > 0 and downloaded > existing else 0
                    print(f"  {desc}: {downloaded/1e9:.2f}/{total/1e9:.2f} GB "
                          f"({pct:.1f}%) {speed:.1f} MB/s ETA {eta/60:.1f}min", flush=True)
    print(f"  Done: {dest} ({dest.stat().st_size} bytes)")


def download_lt_splits():
    """Download Places-LT split files."""
    for fname in LT_FILES:
        url = f"{LT_BASE}/{fname}"
        dest = DATA_ROOT / fname
        download(url, dest, fname)


def download_categories_and_val_annotations():
    """Download categories_places365.txt and places365_val.txt from filelist tar."""
    needed = [DATA_ROOT / "categories_places365.txt", DATA_ROOT / "places365_val.txt"]
    if all(p.exists() for p in needed):
        print("  [skip] categories + val annotations already present")
        return

    tar_path = CACHE_DIR / "filelist_places365-standard.tar"
    download(f"{PLACES_BASE}/filelist_places365-standard.tar", tar_path, "filelist")

    print("  Extracting filelist tar...")
    with tarfile.open(tar_path) as tar:
        for m in tar.getmembers():
            base = os.path.basename(m.name)
            if base in ("categories_places365.txt", "places365_val.txt"):
                m.name = base  # flatten path
                tar.extract(m, DATA_ROOT)
                print(f"    Extracted {base}")


def load_categories():
    """Load class index -> Places365 path (e.g. 0 -> /a/airfield)."""
    cat_file = DATA_ROOT / "categories_places365.txt"
    idx_to_path = {}
    with open(cat_file) as f:
        for line in f:
            parts = line.strip().split()
            # Format: "/a/airfield 0"
            path, idx = parts[0], int(parts[1])
            idx_to_path[idx] = path  # e.g. "/a/airfield"
    return idx_to_path


def load_val_annotations():
    """Load val image filename -> class index."""
    val_file = DATA_ROOT / "places365_val.txt"
    fname_to_class = {}
    with open(val_file) as f:
        for line in f:
            parts = line.strip().split()
            # Format: "Places365_val_00000001.jpg 165"
            fname_to_class[parts[0]] = int(parts[1])
    return fname_to_class


def extract_train():
    """Download and extract train_256.tar; create train/ symlinks."""
    train_dir = DATA_ROOT / "train"
    data_256 = DATA_ROOT / "data_256"
    marker = DATA_ROOT / ".train_extracted"

    if marker.exists():
        print(f"  [skip] train already extracted")
    else:
        tar_path = CACHE_DIR / "train_256_places365standard.tar"
        download(f"{PLACES_BASE}/train_256_places365standard.tar", tar_path, "train_256")
        print(f"  Extracting train tar (~26 GB) to {data_256}...")
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path) as tar:
            tar.extractall(DATA_ROOT)
        marker.touch()
        print(f"  Train extraction complete")

    # Create symlinks: train/<class> -> data_256/<letter>/<class>
    if train_dir.exists() and any(train_dir.iterdir()):
        print(f"  [skip] train symlinks already created")
        return

    train_dir.mkdir(exist_ok=True)
    idx_to_path = load_categories()
    n = 0
    for idx, path in idx_to_path.items():
        # path like "/a/airfield" or "/a/apartment_building/outdoor"
        # LT split format uses "-" to join multi-level: "apartment_building-outdoor"
        rel = path.lstrip("/")  # e.g. "a/airfield" or "a/apartment_building/outdoor"
        parts = rel.split("/")
        # Source: data_256/<full multi-level path>
        src = data_256 / rel
        if not src.exists():
            print(f"    WARNING: source not found {src}")
            continue
        # Link name: subcategories joined with "-" (e.g. apartment_building-outdoor)
        link_name = "-".join(parts[1:])  # drop the letter prefix, join rest with -
        link = train_dir / link_name
        if not link.exists():
            link.symlink_to(src.resolve())
        n += 1
    print(f"  Created {n} train symlinks")


def extract_val():
    """Download val_256.tar; reorganize flat val into val/<class>/ symlinks."""
    val_dir = DATA_ROOT / "val"
    val_256 = DATA_ROOT / "val_256"
    marker = DATA_ROOT / ".val_extracted"

    if marker.exists():
        print(f"  [skip] val already extracted")
    else:
        tar_path = CACHE_DIR / "val_256.tar"
        download(f"{PLACES_BASE}/val_256.tar", tar_path, "val_256")
        print(f"  Extracting val tar to {val_256}...")
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path) as tar:
            tar.extractall(DATA_ROOT)
        marker.touch()
        print(f"  Val extraction complete")

    # Create symlinks: val/<class>/Places365_val_*.jpg -> val_256/Places365_val_*.jpg
    if val_dir.exists() and any(val_dir.iterdir()):
        print(f"  [skip] val symlinks already created")
        return

    val_dir.mkdir(exist_ok=True)
    idx_to_path = load_categories()
    fname_to_class = load_val_annotations()

    # Pre-create class directories (joined by - for multi-level)
    idx_to_class = {
        idx: "-".join(path.lstrip("/").split("/")[1:])  # drop letter, join with -
        for idx, path in idx_to_path.items()
    }
    for cname in set(idx_to_class.values()):
        (val_dir / cname).mkdir(exist_ok=True)

    n = 0
    for fname, cls_idx in fname_to_class.items():
        cname = idx_to_class[cls_idx]
        src = val_256 / fname
        link = val_dir / cname / fname
        if not src.exists():
            continue
        if not link.exists():
            link.symlink_to(src.resolve())
        n += 1
    print(f"  Created {n} val symlinks")


def verify():
    """Verify split files resolve to actual images."""
    print("\n=== Verification ===")
    for fname in LT_FILES:
        split_file = DATA_ROOT / fname
        if not split_file.exists():
            print(f"  {fname}: MISSING")
            continue
        with open(split_file) as f:
            lines = f.readlines()
        total = len(lines)
        found = 0
        missing = []
        for line in lines:
            parts = line.strip().split()
            img_path = DATA_ROOT / parts[0]
            if img_path.exists():
                found += 1
            elif len(missing) < 3:
                missing.append(parts[0])
        status = "OK" if found == total else "INCOMPLETE"
        print(f"  {fname}: {found}/{total} found [{status}]")
        if missing:
            print(f"    Missing examples: {missing}")


def main():
    print("=" * 60)
    print(f"  Places-LT Data Preparation")
    print(f"  Target: {DATA_ROOT}")
    print("=" * 60)

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("\n--- Step 1: Download LT split files ---")
    download_lt_splits()

    print("\n--- Step 2: Download Places365 categories + val annotations ---")
    download_categories_and_val_annotations()

    print("\n--- Step 3: Download + extract train_256 (~26 GB) ---")
    extract_train()

    print("\n--- Step 4: Download + extract val_256 (~525 MB) ---")
    extract_val()

    print("\n--- Step 5: Verify ---")
    verify()

    print("\n" + "=" * 60)
    print(f"  Done! Data at: {DATA_ROOT}")
    print("=" * 60)


if __name__ == "__main__":
    main()
