#!/bin/zsh
set -u

ROOT="${0:A:h:h}"
candidates=()

if command -v node >/dev/null; then
  candidates+=("$(command -v node)")
fi

if command -v mise >/dev/null; then
  mise_root="$(mise where node@22.14.0 2>/dev/null || true)"
  if [[ -n "$mise_root" ]]; then
    candidates+=("$mise_root/bin/node")
  fi
fi

candidates+=(
  "/opt/homebrew/opt/node@22/bin/node"
  "/usr/local/opt/node@22/bin/node"
)

for candidate in "${candidates[@]}"; do
  if [[ -x "$candidate" ]] && "$candidate" "$ROOT/scripts/check-node.mjs" >/dev/null 2>&1; then
    print -r -- "$candidate"
    exit 0
  fi
done

exit 1
