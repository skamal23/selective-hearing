#!/bin/zsh
set -euo pipefail

ROOT="${0:A:h:h}"
cd "$ROOT"
NODE_BIN="$("$ROOT/scripts/find-node.zsh" || true)"
PYTHON_BIN="$("$ROOT/scripts/find-python.zsh" || true)"

if [[ -z "$NODE_BIN" ]]; then
  echo "Node.js 20.19+ or 22.12+ is required."
  echo "Install the version in .nvmrc, then run this script again."
  exit 1
fi
export PATH="${NODE_BIN:h}:$PATH"

if [[ -z "$PYTHON_BIN" ]]; then
  echo "Python 3.11 or newer is required."
  echo "Install the version in .python-version, then run this script again."
  exit 1
fi

if ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; then
  if ! command -v brew >/dev/null; then
    echo "FFmpeg is required. Install Homebrew from https://brew.sh, then run this again."
    exit 1
  fi
  brew install ffmpeg
fi

if [[ ! -x .venv/bin/python ]] || ! .venv/bin/python "$ROOT/scripts/check-python.py"; then
  "$PYTHON_BIN" -m venv --clear .venv
fi

.venv/bin/python -m pip install --upgrade "pip>=26.1.2" "setuptools>=83"
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m selective_hearing.assets --root "$ROOT"

(
  cd desktop
  npm ci
)

if ! command -v swift >/dev/null; then
  echo "Swift 6 and macOS 14 are required for local speaker diarization."
  echo "Install the current Xcode Command Line Tools, then run this again."
  exit 1
fi

swift build --package-path native/diarizer -c release
swift build --package-path native/person-mask -c release

echo
echo "Selective Hearing is ready. Run ./run-desktop.command"
