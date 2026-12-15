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

## 2026-12-15 — Phases 2-3
- **Filtering** counts *positives* (rating >= 4) for both thresholds (users >= 10, items >= 20) and iterates to stability. Ratings of kept users/items (including negatives) stay in `interactions.parquet` for feature computation.
- **Ties.** MovieLens users often rate in bursts, so timestamps tie. A train-ranked positive with ts >= the user's first validation ts is dropped (`split=-1`, 47,848 on ML-25M) so train strictly precedes validation. Validation vs test allows equality at the boundary (rank breaks the tie).
- **Windows.** Each interaction gets `window` 0/1/2 from the user's `t_valid` / `t_test`; features for validation labels use window 0, features for test use windows 0+1 (the refit protocol). `trainval_csr.npz` is the refit matrix.
- **Matrix values** are binary 1.0; ALS applies alpha confidence itself.
- **EDA UMAP** uses genre multi-hot in dev (no genome in ml-latest-small) and genome in the full run.
- Content vectors: raw genome cosine was at random level (NDCG@10 0.0016 on ML-25M); mean-centring lifts it to ~0.035. Items without genome (269 of 12,126) get a zero vector rather than an imputed genre mean, which previously scored artificially high.
