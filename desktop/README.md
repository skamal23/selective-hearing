# Selective Hearing Desktop

This directory contains the React, TypeScript, and Tauri interface for
[Selective Hearing](../README.md).

Use the repository-level bootstrap and launcher so the frontend, Python engine, and native
helpers are prepared together:

```bash
../scripts/bootstrap.sh
../run-desktop.command
```

Frontend-only checks can be run from this directory:

```bash
npm test
npm run lint
npm run build
```
