# Decisions

## 2026-12-15 — Phase 0
- **Kit location.** Spec files were copied from the downloaded movie kit into the repo; nothing from any other project was used.
- **ml-25m.zip.** Archive passes `unzip -t` (262 MB), so it is complete; used for the full run.
- **ml-latest-small** downloaded (about 1 MB) for tests and dev mode. It has no genome files, so dev-mode content features fall back to a genre/tag vector (documented when implemented).
- **Dependencies** pinned from the installed versions; `implicit` 0.7.3 imports fine, so the NumPy ALS fallback is not needed.
