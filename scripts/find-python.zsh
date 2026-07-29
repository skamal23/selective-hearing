#!/bin/zsh
set -u

ROOT="${0:A:h:h}"
candidates=()

if command -v python3 >/dev/null; then
  candidates+=("$(command -v python3)")
fi

if command -v mise >/dev/null; then
  mise_root="$(mise where python@3.11.14 2>/dev/null || true)"
  if [[ -n "$mise_root" ]]; then
    candidates+=("$mise_root/bin/python3")
  fi
fi

candidates+=(
  "/opt/homebrew/bin/python3.13"
  "/opt/homebrew/bin/python3.12"
  "/opt/homebrew/bin/python3.11"
  "/usr/local/bin/python3.13"
  "/usr/local/bin/python3.12"
  "/usr/local/bin/python3.11"
)

for candidate in "${candidates[@]}"; do
  if [[ -x "$candidate" ]] && "$candidate" "$ROOT/scripts/check-python.py" >/dev/null 2>&1; then
    print -r -- "$candidate"
    exit 0
  fi
done

exit 1
