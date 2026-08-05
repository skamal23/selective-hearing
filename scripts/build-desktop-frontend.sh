#!/bin/zsh
set -euo pipefail

ROOT="${0:A:h:h}"
NODE_BIN="$("$ROOT/scripts/find-node.zsh" || true)"

if [[ -z "$NODE_BIN" ]]; then
  echo "Selective Hearing builds require Node.js 20.19+ or 22.12+." >&2
  exit 1
fi

export PATH="${NODE_BIN:h}:$PATH"
swift build --package-path "$ROOT/native/diarizer" -c release
swift build --package-path "$ROOT/native/person-mask" -c release

cd "$ROOT/desktop"
"$NODE_BIN" node_modules/typescript/bin/tsc -b
"$NODE_BIN" node_modules/vite/bin/vite.js build
