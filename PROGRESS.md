# Progress

- [x] Phase 0 — Environment & scaffold
- [x] Phase 1 — Ingest (25,000,095 ratings, 62,423 movies, genome 13,816x1,128, peak RSS 2.6 GB)
- [x] Phase 2 — EDA (9 figures, 8 findings on ML-25M; top 10% movies = 94% of ratings)
- [x] Phase 3 — Split & matrix (ML-25M: 154,019 users, 12,126 items, 10.70M train / 770K valid / 770K test)
- [x] Phase 4 — Metrics & baselines (ML-25M test NDCG@10: popularity 0.0415, item-kNN 0.0660, ALS 0.0716, content 0.0328)
- [~] Phase 5 — Candidate retrieval
- [ ] Phase 6 — Learning-to-rank
- [ ] Phase 7 — Re-ranking & explanations
- [ ] Phase 8 — Cold start
- [ ] Phase 9 — Evaluation report
- [ ] Phase 10 — Final offline run
- [ ] Phase 11 — Web export
- [ ] Phase 12 — Frontend
- [ ] Phase 13 — README & polish

## Known issues
- Candidate union gains only ~1 point recall over ALS at equal size (ALS dominates); documented in reports/candidates.md.

## Status notes
- Full-data chain (candidates -> ranker -> rerank -> coldstart -> evaluate -> export_web) runs via a scratch script; logs in artifacts/logs/chain.log. Web code is built and tested against dev data; re-run Playwright review rounds on the full export.
