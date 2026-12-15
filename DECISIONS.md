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

## 2026-12-15 — Phases 4-9, 11, 12 (design calls)
- **Reports split.** Committed reports come from the full ML-25M run; dev runs write to the gitignored `reports/dev/`. `report_dir(cfg)` chooses.
- **Retrieval sources.** Item-kNN and content retrieval use each user's *last 10 positives* (neighbour sums / mean profile). With full-history kNN the four-source union did not beat deeper ALS at equal size (union 0.637 vs ALS 0.645 at ~271 candidates). Recency kNN recovers 0.407 of positives at 100 vs 0.343 for full-history kNN and is complementary to ALS. Full-history kNN and content scores stay as ranker features and as the baseline models. Even so the union gain over ALS alone is small (see reports/candidates.md); reported honestly.
- **Union ordering.** Cap and curve use priority = min over sources of (rank / source size); a rank-fusion (RRF) ordering was tried and did not help.
- **Content vectors** are mean-centred genome vectors (see Phase 4 note above); genome-less items get zero vectors.
- **Ranker users.** Ranker training users (30K) are disjoint from the 25K evaluation users; early stopping and Optuna use a 20% user holdout of the validation-stage frame.
- **Item/user statistics** for ranker features use all users' interactions before each user's own label window (per-user cut-offs), so other users' ratings made later than the target user's window can appear in item counts. They never include the target user's labels.
- **Cold start.** Fold-in uses the trainval ALS factors; picks are drawn from trainval positives and scored against test positives with only the picks masked. The end-to-end browser pipeline (catalogue only, 6,000 items) is evaluated in Phase 11 and appended to coldstart.json.
- **Web pipeline reference** (`webpipe.py`) is float64, single-user and tie-broken by lower index, so the TypeScript engine can match it to 1e-5. The browser ranker uses picks-only features and is trained on simulated picks (k=1..10) from the validation stage.
- **Movie page** is one client route `/movie/?id=<movieId>` instead of 6,000 pre-rendered pages (keeps the static build fast and small).
- **Design skills.** Installed UI-relevant skills found: `ponytail` plugin, `artifact-design`, `dataviz`, `artifact-diagramming`. No skill named `taste` exists on this machine. All four were loaded and followed. Palette: warm near-black ground with one amber accent (dark first, light theme included); chart series use the validated dataviz categorical slots; Bricolage Grotesque for display and Instrument Sans for UI.
- **Posters.** `TMDB_API_KEY` is not set, so no posters are fetched; typographic cards are used everywhere.
- **Package pins.** `@types/node` 22 (vitest peer requirement); Next.js 16.5.1 with `output: "export"`.
