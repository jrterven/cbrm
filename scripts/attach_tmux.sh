#!/usr/bin/env bash
# ============================================================
# attach_tmux.sh — Attach to a named tmux session
#
# Usage:
#   bash scripts/attach_tmux.sh              # default: cbrm_suite
#   bash scripts/attach_tmux.sh my_session
# ============================================================

SESSION="${1:-cbrm_suite}"

if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "Attaching to tmux session: $SESSION"
    tmux attach -t "$SESSION"
else
    echo "No tmux session named '$SESSION' found."
    echo ""
    echo "Available sessions:"
    tmux ls 2>/dev/null || echo "  (none)"
fi
