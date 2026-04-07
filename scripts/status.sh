#!/usr/bin/env bash
# ============================================================
# status.sh — Show experiment status: tmux, GPU usage, log tails
#
# Usage:
#   bash scripts/status.sh
# ============================================================

echo "=============================================="
echo "  CBRM Experiment Status"
echo "=============================================="

echo ""
echo "--- tmux sessions ---"
tmux ls 2>/dev/null || echo "  No tmux sessions running."

echo ""
echo "--- Running Python processes ---"
ps aux | grep -E "[p]ython.*train_(stage|stage)" | head -20 || echo "  No training processes found."

echo ""
echo "--- GPU Usage ---"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "  nvidia-smi not available."

echo ""
echo "--- Recent log tails ---"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
LOG_DIR="$PROJECT_ROOT/logs"

if [[ -d "$LOG_DIR" ]]; then
    for logfile in "$LOG_DIR"/*.log; do
        if [[ -f "$logfile" ]]; then
            echo ""
            echo "  === $(basename "$logfile") (last 3 lines) ==="
            tail -3 "$logfile" 2>/dev/null | sed 's/^/    /'
        fi
    done
else
    echo "  No logs directory found."
fi

echo ""
echo "--- Output directories ---"
OUTPUT_DIR="$PROJECT_ROOT/outputs"
if [[ -d "$OUTPUT_DIR" ]]; then
    ls -1d "$OUTPUT_DIR"/*/ 2>/dev/null | head -20 | while read d; do
        name=$(basename "$d")
        best=""
        if [[ -f "$d/best.pt" ]]; then
            best=" [best.pt]"
        fi
        metrics=""
        if [[ -f "$d/final_eval/metrics.json" ]]; then
            metrics=" [eval done]"
        fi
        echo "  $name$best$metrics"
    done
else
    echo "  No outputs directory."
fi

echo ""
echo "=============================================="
