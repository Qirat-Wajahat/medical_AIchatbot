#!/usr/bin/env bash
# Prepare a Linux (WSL2) copy of the project for the Gunicorn benchmarks.
#
# Why a copy: Python imports from /mnt/<drive> go through the WSL 9P file bridge,
# which inflates startup time and adds noise. The copy lives on the Linux
# filesystem. .env (API key), .venv and caches are NOT copied.
#
# Usage (inside WSL, from the project directory on /mnt/...):
#   bash app/benchmarks/wsl_setup.sh                 # sync + create venv
#   bash app/benchmarks/wsl_setup.sh --baseline f914a11   # also export an original-code snapshot
set -euo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${ANNA_BENCH_DIR:-$HOME/anna_balla_bench}"
BASELINE_REF=""
if [[ "${1:-}" == "--baseline" ]]; then BASELINE_REF="${2:?commit required}"; fi

mkdir -p "$DEST/app"
tar -C "$SRC" \
    --exclude=.git --exclude=.venv --exclude=venv --exclude=.env --exclude='__pycache__' \
    --exclude='benchmarks/results' -cf - . | tar -C "$DEST/app" -xf -

if [[ -n "$BASELINE_REF" ]]; then
    rm -rf "$DEST/original" && mkdir -p "$DEST/original"
    git -C "$SRC" archive "$BASELINE_REF" | tar -C "$DEST/original" -xf -
fi

if [[ ! -x "$DEST/venv/bin/python" ]]; then
    python3 -m venv "$DEST/venv"
fi
"$DEST/venv/bin/pip" install -q --upgrade pip
"$DEST/venv/bin/pip" install -q -r "$DEST/app/requirements.txt" -r "$DEST/app/app/benchmarks/requirements.txt"

echo "Ready: $DEST"
echo "  cd $DEST/app && $DEST/venv/bin/python -m app.benchmarks.run_matrix --preset quick"
