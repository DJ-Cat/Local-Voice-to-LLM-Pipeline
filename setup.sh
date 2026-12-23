#!/bin/sh
# Creates .venv, installs dependencies and fetches the voice models.
set -e
cd "$(dirname "$0")"

PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
    for candidate in python3.13 python3.12 python3.11 python3; do
        if command -v "$candidate" >/dev/null 2>&1; then
            PYTHON="$candidate"
            break
        fi
    done
fi
[ -n "$PYTHON" ] || { echo "Python 3.11+ is required." >&2; exit 1; }

if [ ! -x .venv/bin/python ]; then
    echo "Creating .venv with $PYTHON..."
    "$PYTHON" -m venv .venv
fi
.venv/bin/pip install --upgrade pip >/dev/null
.venv/bin/pip install -r requirements-dev.txt

# The Piper voices are stored with Git LFS.
if command -v git-lfs >/dev/null 2>&1 || git lfs version >/dev/null 2>&1; then
    git lfs pull
elif head -c 100 voices/en_US-lessac-medium.onnx 2>/dev/null | grep -q "git-lfs"; then
    echo "warning: voices/*.onnx are Git LFS pointers. Install git-lfs" \
         "(brew install git-lfs) and run: git lfs pull" >&2
fi

echo "Done. Try: ./live, ./speak \"Hello\", ./talk"
