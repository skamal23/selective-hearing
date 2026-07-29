# Contributing

Selective Hearing is an early macOS technical preview. Focused bug reports, reproducible
media edge cases, tests, and narrowly scoped improvements are welcome.

## Before Opening a Pull Request

1. Open an issue for changes that affect the processing architecture or model stack.
2. Keep source media, generated projects, model weights, and build products out of Git.
3. Add or update tests for behavior changes.
4. Run the verification commands documented in `README.md`.
5. Document any new model, dataset, or adapted source in `THIRD_PARTY_NOTICES.md`.

Do not submit source or model assets unless their redistribution terms are explicit and
compatible with this repository.

## Bug Reports

Include the macOS version, Mac model, source-video format, duration, resolution, and the
pipeline stage that failed. Do not attach private video or generated face/audio artifacts
unless you have permission to share them.
