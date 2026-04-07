#!/usr/bin/env bash
# ============================================================
# smoke_test.sh — Quick 2-epoch smoke test for the full pipeline
#
# Usage:
#   bash tests/smoke_test.sh
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
CONDA_ENV="cbrm"

cd "$PROJECT_ROOT"

echo "=== CBRM Smoke Test ==="
echo "This will run a 2-epoch stage-1 and 2-epoch stage-2 on CIFAR-100-LT IF=100"
echo ""

# Stage 1: Balanced Softmax, 2 epochs
echo "[1/3] Stage 1: Balanced Softmax (2 epochs)..."
conda run --no-capture-output -n "$CONDA_ENV" python scripts/train_stage1.py \
    experiment=cifar100lt_bs_if100 \
    seed=1 \
    train.epochs=2 \
    train.save_every=1 \
    logging.comet.enabled=false \
    output_dir=outputs/smoke_s1

echo ""
echo "[2/3] Stage 2: CBRM-BS (2 epochs)..."
conda run --no-capture-output -n "$CONDA_ENV" python scripts/train_stage2.py \
    experiment=cifar100lt_cbrm_bs_if100_stage2 \
    seed=1 \
    stage1_checkpoint=outputs/smoke_s1/best.pt \
    train.epochs=2 \
    train.save_every=1 \
    cbrm.warmup_epochs=0 \
    logging.comet.enabled=false \
    output_dir=outputs/smoke_s2

echo ""
echo "[3/3] Evaluation..."
conda run --no-capture-output -n "$CONDA_ENV" python scripts/eval.py \
    --checkpoint outputs/smoke_s2/best.pt \
    --output outputs/smoke_s2/eval

echo ""
echo "=== Smoke Test PASSED ==="
echo "Outputs:"
echo "  Stage 1: outputs/smoke_s1/"
echo "  Stage 2: outputs/smoke_s2/"
echo "  Eval:    outputs/smoke_s2/eval/"
