#!/usr/bin/env bash
# ============================================================
# run_suite.sh — Launch a full experiment suite across 4 GPUs
#
# Usage:
#   bash scripts/run_suite.sh cifar100lt_main
#   bash scripts/run_suite.sh smoke_test
#   bash scripts/run_suite.sh cifar100lt_ablations
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
CONDA_ENV="cbrm"

SUITE="${1:-smoke_test}"
GPUS="${2:-0 1 2 3}"
SESSION="cbrm_suite"

echo "=== CBRM Experiment Suite ==="
echo "Suite:   $SUITE"
echo "GPUs:    $GPUS"
echo "Session: $SESSION"
echo ""

# Launch the Python scheduler
cd "$PROJECT_ROOT"
conda run --no-capture-output -n "$CONDA_ENV" python scripts/run_experiments.py \
    --suite "$SUITE" \
    --gpus $GPUS \
    --session "$SESSION" \
    --poll-interval 30

echo ""
echo "Suite complete. View results:"
echo "  tmux attach -t $SESSION"
echo "  python scripts/summarize_results.py --input outputs/ --output outputs/summary"
