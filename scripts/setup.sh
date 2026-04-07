#!/usr/bin/env bash
# ============================================================
# setup.sh — Bootstrap the CBRM project environment
# Usage: bash scripts/setup.sh
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "=== CBRM Environment Setup ==="
echo "Project root: $PROJECT_ROOT"

# ---- 1. Create standard directories ----
echo "[1/4] Creating directories..."
mkdir -p "$PROJECT_ROOT/data"
mkdir -p "$PROJECT_ROOT/outputs"
mkdir -p "$PROJECT_ROOT/logs"
echo "  Created: data/ outputs/ logs/"

# ---- 2. Install Python dependencies into the cbrm conda env ----
echo "[2/4] Installing Python dependencies..."
if conda info --envs 2>/dev/null | grep -q "cbrm"; then
    echo "  Found conda env 'cbrm'. Installing packages..."
    conda run -n cbrm pip install --quiet -r "$PROJECT_ROOT/requirements.txt"
else
    echo "  WARNING: conda env 'cbrm' not found. Installing into current env."
    pip install --quiet -r "$PROJECT_ROOT/requirements.txt"
fi

# ---- 3. Install the cbrm package in editable mode ----
echo "[3/4] Installing cbrm package (editable)..."
if conda info --envs 2>/dev/null | grep -q "cbrm"; then
    conda run -n cbrm pip install --quiet -e "$PROJECT_ROOT"
else
    pip install --quiet -e "$PROJECT_ROOT"
fi

# ---- 4. Verify key imports ----
echo "[4/4] Verifying imports..."
VERIFY_CMD='
import torch, torchvision, comet_ml, hydra, omegaconf
import matplotlib, sklearn, pandas, tqdm, tensorboard
print(f"  torch={torch.__version__}  torchvision={torchvision.__version__}")
print(f"  comet_ml={comet_ml.__version__}  hydra={hydra.__version__}")
print(f"  GPUs available: {torch.cuda.device_count()}")
'
if conda info --envs 2>/dev/null | grep -q "cbrm"; then
    conda run -n cbrm python -c "$VERIFY_CMD"
else
    python -c "$VERIFY_CMD"
fi

echo ""
echo "=== Setup complete! ==="
echo "Next steps:"
echo "  1. Generate CIFAR-LT data:  conda run -n cbrm python scripts/make_cifar_lt.py"
echo "  2. Run smoke test:           bash tests/smoke_test.sh"
echo "  3. Launch experiment suite:   bash scripts/run_suite.sh cifar100lt_main"
