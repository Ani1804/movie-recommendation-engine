# Decisions

## 2026-12-15 — Phase 0
- **Kit location.** Spec files were copied from the downloaded movie kit into the repo; nothing from any other project was used.
- **ml-25m.zip.** Archive passes `unzip -t` (262 MB), so it is complete; used for the full run.
- **ml-latest-small** downloaded (about 1 MB) for tests and dev mode. It has no genome files, so dev-mode content features fall back to a genre/tag vector (documented when implemented).
- **Dependencies** pinned from the installed versions; `implicit` 0.7.3 imports fine, so the NumPy ALS fallback is not needed.

## 2026-12-15 — Phase 1
- **Per-dataset folders** (`data/interim/<dataset>`, `artifacts/<dataset>`) so dev (ml-latest-small) and full runs never mix. `RECSYS_DEV=0|1` env var overrides `dev_mode` for one-off full runs; config.yaml stays the source of truth.
- **Ingest handles the zip** by extracting it next to itself (gitignored `data/raw`).
- **Genome** stored as `genome.npy` + `genome_ids.npy` (sorted movieIds); absent on the small dataset, handled in Phase 4.
