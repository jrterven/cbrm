#!/usr/bin/env bash
# Download and prepare ImageNet-LT data
# Usage: bash scripts/download_imagenet_lt.sh
set -euo pipefail

DATA_ROOT="/mnt/data/ImageNet_LT"
HF_TOKEN=$(grep HF_TOKEN .env | cut -d= -f2)

echo "=== ImageNet-LT Data Preparation ==="
echo "Target: ${DATA_ROOT}"
echo ""

mkdir -p "${DATA_ROOT}"

# -------------------------------------------------------
# Step 1: Download ImageNet from HuggingFace
# -------------------------------------------------------
echo "[1/4] Downloading ImageNet from HuggingFace..."
conda run --no-capture-output -n cbrm python - <<'PYEOF'
import os
os.environ["HF_TOKEN"] = os.popen("grep HF_TOKEN .env | cut -d= -f2").read().strip()

from huggingface_hub import hf_hub_download, HfApi
import tarfile

DATA_ROOT = "/mnt/data/ImageNet_LT"
CACHE_DIR = "/mnt/data/.hf_cache"

api = HfApi(token=os.environ["HF_TOKEN"])

# Download train and val splits
for split_file in ["data/train_images_0.tar.gz", "data/train_images_1.tar.gz",
                   "data/train_images_2.tar.gz", "data/train_images_3.tar.gz",
                   "data/train_images_4.tar.gz", "data/val_images.tar.gz"]:
    fname = os.path.basename(split_file)
    local = os.path.join(CACHE_DIR, fname)
    if os.path.exists(local):
        print(f"  Already downloaded: {fname}")
        continue
    print(f"  Downloading {fname}...")
    hf_hub_download(
        repo_id="ILSVRC/imagenet-1k",
        filename=split_file,
        repo_type="dataset",
        local_dir=CACHE_DIR,
        token=os.environ["HF_TOKEN"],
    )
    print(f"  Done: {fname}")

print("All files downloaded!")
PYEOF

# -------------------------------------------------------
# Step 2: Extract images
# -------------------------------------------------------
echo "[2/4] Extracting images..."
CACHE_DIR="/mnt/data/.hf_cache/data"

# Extract train
if [ ! -d "${DATA_ROOT}/train" ]; then
    mkdir -p "${DATA_ROOT}/train"
    for f in ${CACHE_DIR}/train_images_*.tar.gz; do
        echo "  Extracting $(basename $f)..."
        tar xzf "$f" -C "${DATA_ROOT}/train"
    done
    echo "  Train extracted."
else
    echo "  Train already extracted."
fi

# Extract val
if [ ! -d "${DATA_ROOT}/val" ]; then
    mkdir -p "${DATA_ROOT}/val"
    echo "  Extracting val_images.tar.gz..."
    tar xzf "${CACHE_DIR}/val_images.tar.gz" -C "${DATA_ROOT}/val"
    echo "  Val extracted."
else
    echo "  Val already extracted."
fi

# -------------------------------------------------------
# Step 3: Download ImageNet-LT split files from OLTR
# -------------------------------------------------------
echo "[3/4] Downloading ImageNet-LT split files..."
cd "${DATA_ROOT}"

if [ ! -f "ImageNet_LT_train.txt" ]; then
    wget -q "https://raw.githubusercontent.com/zhmiao/OpenLongTailRecognition-OLTR/master/data/ImageNet_LT/ImageNet_LT_train.txt"
    echo "  Downloaded ImageNet_LT_train.txt"
else
    echo "  ImageNet_LT_train.txt already exists"
fi

if [ ! -f "ImageNet_LT_test.txt" ]; then
    wget -q "https://raw.githubusercontent.com/zhmiao/OpenLongTailRecognition-OLTR/master/data/ImageNet_LT/ImageNet_LT_test.txt"
    echo "  Downloaded ImageNet_LT_test.txt"
else
    echo "  ImageNet_LT_test.txt already exists"
fi

# -------------------------------------------------------
# Step 4: Verify
# -------------------------------------------------------
echo "[4/4] Verifying..."
echo "  Train classes: $(ls ${DATA_ROOT}/train/ | wc -l)"
echo "  Val classes:   $(ls ${DATA_ROOT}/val/ | wc -l)"
echo "  Train images:  $(find ${DATA_ROOT}/train -name '*.JPEG' | wc -l)"
echo "  Val images:    $(find ${DATA_ROOT}/val -name '*.JPEG' | wc -l)"
echo "  LT train file: $(wc -l < ${DATA_ROOT}/ImageNet_LT_train.txt) entries"
echo "  LT test file:  $(wc -l < ${DATA_ROOT}/ImageNet_LT_test.txt) entries"

echo ""
echo "=== ImageNet-LT preparation complete! ==="
echo "Location: ${DATA_ROOT}"
