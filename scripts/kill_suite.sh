#!/usr/bin/env bash
# ============================================================
# kill_suite.sh — Cleanly stop a named tmux session and its processes
#
# Usage:
#   bash scripts/kill_suite.sh              # kills 'cbrm_suite'
#   bash scripts/kill_suite.sh my_session
# ============================================================

SESSION="${1:-cbrm_suite}"

echo "Killing tmux session: $SESSION"

if tmux has-session -t "$SESSION" 2>/dev/null; then
    # Send SIGINT to all panes first for graceful shutdown
    for pane in $(tmux list-panes -s -t "$SESSION" -F "#{pane_id}" 2>/dev/null); do
        tmux send-keys -t "$pane" C-c 2>/dev/null
    done
    sleep 2
    tmux kill-session -t "$SESSION" 2>/dev/null
    echo "Session '$SESSION' killed."
else
    echo "No session named '$SESSION' found."
fi

# Also kill any orphaned training processes
echo "Checking for orphaned training processes..."
PIDS=$(pgrep -f "train_stage[12].py" 2>/dev/null || true)
if [[ -n "$PIDS" ]]; then
    echo "Found training processes: $PIDS"
    echo "Kill them? [y/N]"
    read -r response
    if [[ "$response" =~ ^[Yy]$ ]]; then
        kill $PIDS 2>/dev/null
        echo "Killed."
    fi
else
    echo "No orphaned processes found."
fi
