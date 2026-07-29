#!/bin/zsh
set -euo pipefail

ROOT="${0:A:h:h}"
PACKAGE="$ROOT/native/person-mask"
FIXTURE="$ROOT/tests/fixtures/two-people-generated.png"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

swift build --package-path "$PACKAGE" -c release >/dev/null
BIN="$PACKAGE/.build/release/selective-hearing-person-mask"

{
  printf '%s\n' "{\"request_id\":1,\"input_path\":\"$FIXTURE\",\"output_path\":\"$TMP/left.png\",\"face_x\":0.25,\"face_y\":0.30}"
  printf '%s\n' "{\"request_id\":2,\"input_path\":\"$FIXTURE\",\"output_path\":\"$TMP/right.png\",\"face_x\":0.76,\"face_y\":0.30}"
  printf '%s\n' "{\"request_id\":3,\"input_path\":\"$FIXTURE\",\"output_path\":\"$TMP/invalid.png\",\"face_x\":1.5,\"face_y\":0.30}"
} | "$BIN" > "$TMP/responses.jsonl"

"$ROOT/.venv/bin/python" - "$TMP" <<'PY'
import json
import sys
from pathlib import Path

import cv2

root = Path(sys.argv[1])
responses = [json.loads(line) for line in (root / "responses.jsonl").read_text().splitlines()]
assert [item["request_id"] for item in responses] == [1, 2, 3]
assert responses[0]["status"] == "ok"
assert responses[1]["status"] == "ok"
assert responses[2]["status"] == "error"

left = cv2.imread(str(root / "left.png"), cv2.IMREAD_UNCHANGED)
right = cv2.imread(str(root / "right.png"), cv2.IMREAD_UNCHANGED)
assert left is not None and right is not None
assert left.shape == right.shape == (360, 640, 4)
left_alpha = left[:, :, 3]
right_alpha = right[:, :, 3]

left_face = (round(0.25 * 639), round(0.30 * 359))
right_face = (round(0.76 * 639), round(0.30 * 359))
assert left_alpha[left_face[1], left_face[0]] > 0
assert left_alpha[right_face[1], right_face[0]] == 0
assert right_alpha[right_face[1], right_face[0]] > 0
assert right_alpha[left_face[1], left_face[0]] == 0
PY

echo "person-mask protocol and identity fixture passed"
