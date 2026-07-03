#!/usr/bin/env python
"""Download ImageNet from HuggingFace and prepare ImageNet-LT folder structure.

Usage:
    python scripts/prepare_imagenet_lt.py

This will:
1. Download ImageNet-1k parquet files from HuggingFace
2. Extract images to ImageFolder format with ORIGINAL filenames
3. Download ImageNet-LT split files
4. Verify that split files resolve to actual images
"""
import os
import sys
import time
import urllib.request
from pathlib import Path
from io import BytesIO

import pyarrow.parquet as pq
from PIL import Image
from huggingface_hub import hf_hub_download, HfApi

# Load HF token from .env
env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
with open(env_path) as f:
    for line in f:
        if line.startswith("HF_TOKEN="):
            os.environ["HF_TOKEN"] = line.strip().split("=", 1)[1]
            break

TOKEN = os.environ["HF_TOKEN"]
DATA_ROOT = Path("/mnt/data/ImageNet_LT")
CACHE_DIR = "/mnt/data/.hf_cache"
REPO_ID = "ILSVRC/imagenet-1k"

TRAIN_SHARDS = 294
VAL_SHARDS = 14


def hf_path_to_original(hf_path: str, synset: str) -> str:
    """Convert HF parquet path to original ImageNet filename.

    HF format:  n03954731_53652_n03954731.JPEG
    Original:   n03954731_53652.JPEG  (in folder n03954731/)
    """
    suffix = f"_{synset}.JPEG"
    if hf_path.endswith(suffix):
        return hf_path[:-len(suffix)] + ".JPEG"
    return hf_path


def get_synset_names():
    """Get label index -> synset mapping from the LT split files.

    The LT train file has entries like: train/n01440764/n01440764_190.JPEG 0
    This gives us the definitive label -> synset mapping for all 1000 classes.
    """
    lt_train = DATA_ROOT / "ImageNet_LT_train.txt"
    if not lt_train.exists():
        raise FileNotFoundError(f"Must download LT splits first: {lt_train}")

    label_to_synset = {}
    with open(lt_train) as f:
        for line in f:
            parts = line.strip().split()
            path = parts[0]          # train/n01440764/n01440764_190.JPEG
            label = int(parts[1])    # 0
            synset = path.split("/")[1]  # n01440764
            if label not in label_to_synset:
                label_to_synset[label] = synset

    return label_to_synset


def download_lt_splits():
    """Download ImageNet-LT train/test split files."""
    base_url = "https://raw.githubusercontent.com/KaihuaTang/Long-Tailed-Recognition.pytorch/master/classification/data/ImageNet_LT"
    for fname in ["ImageNet_LT_train.txt", "ImageNet_LT_test.txt"]:
        dest = DATA_ROOT / fname
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  [skip] {fname} already exists ({dest.stat().st_size} bytes)")
            continue
        url = f"{base_url}/{fname}"
        print(f"  Downloading {fname}...")
        urllib.request.urlretrieve(url, str(dest))
        print(f"  Done: {dest} ({dest.stat().st_size} bytes)")


def process_shard(split: str, shard_idx: int, total_shards: int,
                  out_dir: Path, label_to_synset: dict, is_val: bool = False) -> int:
    """Download and extract one parquet shard. Returns number of images saved."""
    shard_name = f"{split}-{shard_idx:05d}-of-{total_shards:05d}.parquet"
    marker = out_dir / f".shard_done_{shard_idx}"
    if marker.exists():
        return 0  # already processed

    # Download
    local_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=f"data/{shard_name}",
        repo_type="dataset",
        cache_dir=CACHE_DIR,
        token=TOKEN,
    )

    # Read parquet
    table = pq.read_table(local_path)
    saved = 0

    for i in range(len(table)):
        row = table.column("image")[i].as_py()
        label = table.column("label")[i].as_py()
        synset = label_to_synset[label]
        hf_path = row["path"]
        img_bytes = row["bytes"]

        original_name = hf_path_to_original(hf_path, synset)

        if is_val:
            # Val: save FLAT in val/ (no synset subfolder)
            # LT test file uses: val/ILSVRC2012_val_XXXXX.JPEG
            fpath = out_dir / original_name
        else:
            # Train: save in synset subfolder
            # LT train file uses: train/n01440764/n01440764_10026.JPEG
            class_dir = out_dir / synset
            class_dir.mkdir(exist_ok=True)
            fpath = class_dir / original_name

        if fpath.exists():
            continue

        # Save image from bytes
        with open(str(fpath), "wb") as f:
            f.write(img_bytes)
        saved += 1

    marker.touch()
    return saved


def extract_split(split: str, total_shards: int, out_dir: Path,
                  label_to_synset: dict, is_val: bool = False):
    """Download and extract all shards for a split."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check how many shards are already done
    done = sum(1 for f in out_dir.glob(".shard_done_*"))
    if done >= total_shards:
        print(f"  [skip] All {total_shards} shards already processed")
        return

    print(f"  {done}/{total_shards} shards done, continuing...")
    total_saved = 0
    t0 = time.time()

    for idx in range(total_shards):
        marker = out_dir / f".shard_done_{idx}"
        if marker.exists():
            continue

        saved = process_shard(split, idx, total_shards, out_dir,
                            label_to_synset, is_val)
        total_saved += saved
        elapsed = time.time() - t0
        done += 1
        remaining = (elapsed / done) * (total_shards - done) if done > 0 else 0
        print(f"  Shard {idx+1}/{total_shards}: +{saved} images "
              f"(ETA: {remaining/60:.0f} min)")

    print(f"  Split complete: {total_saved} new images extracted")


def verify():
    """Verify the dataset matches LT split files."""
    print("\n=== Verification ===")
    train_dir = DATA_ROOT / "train"
    val_dir = DATA_ROOT / "val"

    train_classes = len([d for d in train_dir.iterdir() if d.is_dir()]) if train_dir.exists() else 0
    val_classes = len([d for d in val_dir.iterdir() if d.is_dir()]) if val_dir.exists() else 0

    print(f"  Train: {train_classes} classes")
    print(f"  Val:   {val_classes} classes")

    # Check LT split files resolve to actual images
    lt_train = DATA_ROOT / "ImageNet_LT_train.txt"
    lt_test = DATA_ROOT / "ImageNet_LT_test.txt"

    for split_name, split_file in [("LT_train", lt_train), ("LT_test", lt_test)]:
        if not split_file.exists():
            print(f"  {split_name}: MISSING")
            continue
        with open(split_file) as f:
            lines = f.readlines()
        total = len(lines)
        found = 0
        missing_examples = []
        for line in lines:
            parts = line.strip().split()
            img_path = DATA_ROOT / parts[0]
            if img_path.exists():
                found += 1
            elif len(missing_examples) < 5:
                missing_examples.append(parts[0])
        print(f"  {split_name}: {found}/{total} images found")
        if missing_examples:
            print(f"    Missing examples: {missing_examples}")

    if train_classes >= 1000 and val_classes >= 1000:
        print("\n  ImageNet-LT dataset ready!")
    else:
        print("\n  Dataset incomplete - check errors above")


def main():
    print("=" * 60)
    print("  ImageNet-LT Data Preparation")
    print(f"  Target: {DATA_ROOT}")
    print("=" * 60)

    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    print("\n--- Step 1: Download LT split files ---")
    download_lt_splits()

    print("\n--- Step 2: Build label->synset mapping ---")
    label_to_synset = get_synset_names()
    print(f"  Mapped {len(label_to_synset)} labels to synsets")

    print("\n--- Step 3: Extract train images ({} shards) ---".format(TRAIN_SHARDS))
    extract_split("train", TRAIN_SHARDS, DATA_ROOT / "train",
                  label_to_synset, is_val=False)

    print("\n--- Step 4: Extract val images ({} shards) ---".format(VAL_SHARDS))
    extract_split("validation", VAL_SHARDS, DATA_ROOT / "val",
                  label_to_synset, is_val=True)

    print("\n--- Step 5: Verify ---")
    verify()

    print("\n" + "=" * 60)
    print("  Done! Data at:", DATA_ROOT)
    print("=" * 60)


if __name__ == "__main__":
    main()
