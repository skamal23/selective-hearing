#!/bin/zsh
set -euo pipefail

ROOT="${0:A:h}"
NODE_BIN="$("$ROOT/scripts/find-node.zsh" || true)"

if [[ -z "$NODE_BIN" ]]; then
  echo "Selective Hearing requires Node.js 20.19+ or 22.12+."
  echo "Install the version in .nvmrc, then run ./scripts/bootstrap.sh."
  read -k 1 "?Press any key to close."
  exit 1
fi

export PATH="${NODE_BIN:h}:$PATH"
cd "$ROOT/desktop"
exec "$NODE_BIN" node_modules/@tauri-apps/cli/tauri.js dev
