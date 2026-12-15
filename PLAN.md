# PLAN.md — Movie Recommendation Engine

A production-style two-stage recommender on MovieLens 25M:
**candidate retrieval (ALS + item-kNN + content) → learning-to-rank (LightGBM LambdaRank) → diversity
re-ranking → explanations → cold start → offline evaluation → a static Next.js app where anyone picks a
few movies and gets live recommendations computed in their browser.**

The headline the project should be able to state in the end:
> "A two-stage retrieval + LambdaRank pipeline lifts NDCG@10 by X% over the best single model and Y%
> over popularity; candidate recall@300 is Z%; cold-start users get useful recommendations after 5 picks;
> MMR re-ranking raises catalogue coverage by W% for a 2% NDCG cost."

---

## 0. Repo layout

```
movie-recommendation-engine/
├── CLAUDE.md  PLAN.md  PROGRESS.md  DECISIONS.md  README.md
├── config.yaml  requirements.txt  Makefile  .gitignore  pyproject.toml
├── data/            # gitignored: raw/ interim/ processed/
├── artifacts/       # gitignored
├── reports/         # figures/ metrics/ *.md (committed)
├── src/recsys/
│   ├── config.py  io.py  ingest.py  eda.py  split.py  matrix.py
│   ├── metrics.py  baselines.py  als.py  itemknn.py  content.py
│   ├── candidates.py  features.py  ranker.py  rerank.py  explain.py
│   ├── coldstart.py  evaluate.py  export_web.py
├── tests/  (fixtures/ uses ml-latest-small or synthetic data)
└── web/             # Next.js static app (deploy on Vercel)
    ├── app/  components/  lib/engine/  lib/schemas.ts  e2e/
    └── public/data/  # committed: exported embeddings, catalogue, ranker JSON
```

## config.yaml (starting values; record changes in DECISIONS.md)

```yaml
random_state: 42
dev_mode: true                 # true = ml-latest-small / user sample; false = full ML-25M
dev_user_sample: 20000
paths: {raw: data/raw, interim: data/interim, processed: data/processed, artifacts: artifacts, reports: reports}
data:
  positive_threshold: 4.0      # rating >= 4 counts as a positive (implicit feedback)
  min_user_positives: 10
  min_item_ratings: 20
split:                         # per-user temporal split on positives
  test_last_n: 5
  valid_last_n: 5
eval:
  ks: [10, 20, 50]
  eval_user_sample: 25000      # users scored per evaluation (speed on a laptop)
als:
  factors: 64
  regularization: 0.05
  iterations: 20
  alpha: 20.0
itemknn: {neighbors: 100, shrinkage: 50}
candidates: {als: 200, itemknn: 100, content: 50, popular_genre: 30, max_total: 300}
ranker:
  objective: lambdarank
  optuna_trials: 30
  optuna_timeout_sec: 1800
rerank: {mmr_lambda: 0.8}
web:
  catalogue_size: 6000         # most-rated movies exported to the site
  embedding_decimals: 4
```

---

## Pre-flight (the user does this; verify it in Phase 0)

- The folder is a clone of `https://github.com/Ani1804/movie-recommendation-engine.git`; `git config user.name`
  and `user.email` are the user's own; `git push` works.
- Python 3.11 (`python3.11 --version`), Node 20+ (`node -v`), and `libomp` (`brew list libomp`) are installed.
- Data: `data/raw/ml-25m.zip` or `data/raw/ml-25m/` (from https://files.grouplens.org/datasets/movielens/ml-25m.zip).
  If it's missing, follow CLAUDE.md rule 10. `ml-latest-small` (https://files.grouplens.org/datasets/movielens/ml-latest-small.zip,
  about 1 MB) may be downloaded with `curl` for tests and dev mode.
- **Licence:** MovieLens is for research and non-commercial use and may not be redistributed. Never commit raw
  ratings. The web export contains only catalogue facts (title, year, genres, a few tags) and learned model
  parameters, never individual ratings. The README must cite: F. Maxwell Harper and Joseph A. Konstan. 2015.
  *The MovieLens Datasets: History and Context.* ACM TiiS 5, 4.

---

## Phase 0 — Environment & scaffold
- Check `git remote -v`; if the folder isn't a repo, `git init -b main` and add the origin above.
- `.gitignore` (data/, artifacts/, .venv/, __pycache__, *.parquet, *.npz, web/node_modules, web/.next, web/out).
- `python3.11 -m venv .venv`. `requirements.txt` (pin after install): pandas, pyarrow, duckdb, numpy, scipy,
  scikit-learn, implicit, lightgbm, optuna, shap, umap-learn, matplotlib, seaborn, pyyaml, joblib, tqdm, pytest, ruff.
- `Makefile` targets: `setup ingest eda split baselines retrieval candidates ranker rerank coldstart evaluate
  export-web web-install web-test web-build test lint all`
  (`web-test` = `cd web && npm run lint && npm run typecheck && npm run test && npx playwright test`).
- `config.py` (frozen dataclass from YAML) and `io.py`; create PROGRESS.md and DECISIONS.md.

**Acceptance:** `make setup` works; `python -c "import implicit, lightgbm, duckdb, umap"` succeeds.
**Fallback:** if `implicit` won't install or import on this Mac, write `als.py` yourself: implicit ALS with
conjugate-gradient updates (Hu, Koren & Volinsky 2008) in NumPy/SciPy, vectorised per user batch. Unit-test it
on a toy matrix and log the choice.

---

## Phase 1 — Ingest
- DuckDB: read `ratings.csv`, `movies.csv`, `tags.csv`, `links.csv`, `genome-scores.csv` and `genome-tags.csv`,
  and write Parquet to `data/interim/`. Ratings: `userId int32, movieId int32, rating float32, timestamp → datetime`.
- Movies: pull the year out of the title ("Heat (1995)"); split genres on `|`; normalise titles
  ("Matrix, The" → "The Matrix").
- Genome: pivot to a movie × 1,128 tag-relevance matrix (float32) saved as `.npy` with an id index.
- `reports/data_dictionary.md`: each table's row count, columns and missingness.

**Acceptance:** about 25M ratings, about 62K movies, and a genome matrix of about 13.8K × 1,128;
peak RAM under about 5 GB.

---

## Phase 2 — EDA
`python -m recsys.eda` → `reports/figures/eda_*.png` + `reports/eda.md`: rating distribution; ratings per
user and per item (log-log long tail); matrix sparsity; ratings over time; genre popularity over decades;
the share of ratings captured by the top 1%/10% of movies (popularity concentration); and a genome-tag
UMAP of movies coloured by main genre. Add 6–8 numeric findings.

**Acceptance:** 8+ figures; findings in eda.md use the actual numbers.

---

## Phase 3 — Problem framing & split — `split.py`, `matrix.py`
- Implicit feedback: positive = rating ≥ `positive_threshold`. Keep all ratings for feature computation.
- Filters from config (iterate until stable): users with ≥ `min_user_positives`, items with ≥ `min_item_ratings`.
- **Per-user temporal split:** for each user, sort positives by time; the last `test_last_n` are test, the
  previous `valid_last_n` are validation, the rest are train. Every interaction (including negatives)
  after a user's first validation timestamp is removed from that user's train history.
- Build contiguous int indices, `train_csr` (users × items, value = 1 + alpha·confidence later),
  and save the index maps.
- Tests: no test or validation item appears in that user's train; train times < valid times < test times
  per user; the index maps round-trip.

**Acceptance:** tests pass; `reports/metrics/split_summary.json` lists users, items, interactions per
split and density.

---

## Phase 4 — Metrics & baselines — `metrics.py`, `baselines.py`, `als.py`, `itemknn.py`, `content.py`
- `metrics.py`: Recall@K, Precision@K, NDCG@K, MAP@K, HitRate@K, MRR, catalogue coverage@K,
  intra-list diversity (1 − mean pairwise genome cosine), novelty (mean −log2 popularity), and popularity
  bias (mean popularity percentile of recommendations). Unit-test each one on hand-computed toy cases.
- Always exclude items the user has already seen in train from top-K.
- Models, tuned on validation and reported on test:
  1. Global popularity, and popularity within the last N months (recency-aware).
  2. Item-kNN: cosine similarity on the train matrix with shrinkage; score = sum of neighbour similarities.
  3. Implicit ALS (`implicit` or the fallback): grid over factors {32, 64, 128} × regularisation
     {0.01, 0.05, 0.1} × alpha {10, 20, 40} on validation NDCG@10 (smaller grid in dev mode).
  4. Content-based: user profile = mean genome vector of their positives; score = cosine to item genome vectors.
- Results: `reports/metrics/baselines.json` and a comparison table in `reports/baselines.md`.

**Acceptance:** ALS and item-kNN beat popularity on test NDCG@10. Expect popularity NDCG@10 of about
0.03–0.08 and ALS 1.5–3× that; investigate if a model is more than 10× better than popularity (leakage).

---

## Phase 5 — Candidate retrieval — `candidates.py`
- For each user, take the union of: ALS top-`als`, item-kNN top-`itemknn`, content top-`content`, and the
  most popular unseen items in the user's top-3 genres (`popular_genre`). Deduplicate and cap at
  `max_total`, keeping each source's score and rank as features.
- Measure **candidate recall@N** (the share of validation and test positives present in the candidate set)
  for each source alone and for the union, and plot recall vs candidate set size.

**Acceptance:** union candidate recall on test is clearly higher than the best single source at the same
size; `reports/candidates.md`.

---

## Phase 6 — Learning-to-rank — `features.py`, `ranker.py`
- **Training data:** candidates generated from **train-only** models for each user, labelled 1 if the item is
  one of that user's validation positives, otherwise 0. Groups = users. Evaluate on test, where candidates
  and features come from models refit on train + validation (document this "refit" protocol in
  DECISIONS.md). Subsample negatives (keep all positives plus up to 100 negatives per user) for training.
- **Features (all computed from history before the label window):**
  - retrieval: ALS score and rank, item-kNN score and rank, content cosine and rank, number of sources that
    returned the item, popular-genre flag;
  - item: log rating count, recent count (last 12 months of the window), mean rating, rating std, release
    year, years since release at the user's last interaction, genre one-hot;
  - user: number of positives, mean rating given, rating std, days active, genre entropy;
  - user × item: genre affinity (the user's share of positives in the item's genres), year distance from the
    user's median liked year, max genome similarity to the user's last 10 positives.
- LightGBM `lambdarank` with Optuna on validation NDCG@10 (trials and timeout from config), early stopping.
- Ablations: remove each feature group and record the NDCG@10 change. SHAP global importance on a sample.

**Acceptance:** ranker test NDCG@10 beats the best single model (ALS or item-kNN) by at least 5% relative.
If it doesn't, investigate label/feature timing first, then features; report the honest result.
`reports/ranker.md` with the comparison table, ablation and SHAP plots.

---

## Phase 7 — Diversity re-ranking & explanations — `rerank.py`, `explain.py`
- MMR re-ranking: score = λ·relevance − (1 − λ)·max genome similarity to items already chosen. Sweep
  λ ∈ {1.0, 0.95, 0.9, 0.8, 0.7, 0.5} and plot NDCG@10 against intra-list diversity and coverage. Choose the
  default λ as the most diverse point losing ≤ 2% NDCG, and save it to config.
- Explanations for each recommendation: "Because you liked ⟨movie⟩" (the user's highest-similarity
  positive by item-kNN or ALS cosine) plus the 2–3 genome tags shared most strongly ("dark", "heist",
  "nonlinear"). Unit-test explanation consistency.

**Acceptance:** the trade-off plot and the chosen λ are in `reports/rerank.md`.

---

## Phase 8 — Cold start — `coldstart.py`
- **New user (the web scenario):** given k picked movies (k = 1, 3, 5, 10), compute an ALS user vector by
  **fold-in** (solve a least-squares problem with item factors held fixed, as in an implicit ALS user update),
  then retrieve, rank (user features computed from the picks) and re-rank. Simulate with held-out users:
  give the model k random positives and evaluate on their remaining positives. Plot NDCG@10 vs k for
  fold-in, content-only, popularity, and a blend.
- **New item:** learn a ridge regression from genome vector → ALS item factor on warm items; evaluate on held-out
  "pretend-new" items by how well they're ranked for users who liked them.

**Acceptance:** fold-in after 5 picks clearly beats popularity; `reports/coldstart.md`.
This fold-in path is exactly what the web app runs, so keep it simple and deterministic.

---

## Phase 9 — Evaluation report — `evaluate.py`
`reports/evaluation_report.md`, generated from `reports/metrics/*.json` (no hand-typed numbers):
1. Problem and data; 2. Split protocol and leakage controls; 3. Model comparison table (all metrics @10/20/50,
with confidence intervals from 1,000 user-level bootstrap resamples); 4. Results by user activity bucket
(light, medium, heavy users) and by item popularity bucket (head, mid, tail); 5. Popularity bias and
coverage; 6. Ranker ablations and SHAP; 7. Diversity trade-off; 8. Cold start; 9. Error analysis: 5
anonymised example users with their history, recommendations and hits; 10. Limitations and next steps
(online A/B test design: metric, guardrails, sample size).

**Acceptance:** every section has numbers and figures.

---

## Phase 10 — Final offline run
Set `dev_mode: false` and run `make all` up to `evaluate` on full ML-25M. If a step exceeds about 45
minutes, reduce `eval_user_sample`, the grid or the trials (log it) rather than skipping it. Update all reports.

---

## Phase 11 — Export for the web — `export_web.py`
The site is **fully static**: recommendations for a visitor's picks are computed in their browser.
Write to `web/public/data/` (committed; total < 20 MB, each file < 8 MB):
- `catalogue.json`: the `catalogue_size` most-rated movies with id, title (normalised), year, genres, top 5
  genome tags, rating count bucket and mean-rating bucket (rounded; never raw ratings), and tmdbId from links.csv.
- `item_factors.bin` (Float32Array, little-endian, catalogue order) plus `item_factors.meta.json`
  (factors, regularisation, alpha, and the precomputed `YᵀY` matrix for fold-in). Use float16 or quantisation
  only if the size limit requires it, with parity re-checked.
- `neighbors.json`: top 50 item-kNN neighbours and similarities per catalogue item (rounded to 3 dp).
- `genome_pca.bin`: the genome matrix reduced by PCA to 32 dims for content similarity, MMR and
  explanations, plus `genome_tags.json` (top tags per movie for explanation text).
- `ranker.json` (`booster.dump_model()` of a **web ranker**: retrain LightGBM on only the features the browser
  can compute from picks + exported data; document the list and its offline NDCG next to the full ranker),
  and `ranker_features.json` (order, defaults, constants).
- `popular_by_genre.json`, the `mmr_lambda` default, and `metrics_summary.json` plus downsampled chart data for
  the model pages (metric tables, the λ trade-off curve, the cold-start curve, candidate-recall curve, SHAP top 15,
  results by bucket).
- `parity_cases.json`: 500 simulated pick sets (k = 1–10) with the Python outputs: fold-in vector, candidate ids,
  ranker scores, the final top 20 after MMR, and explanations.
- **Posters (optional):** only if `TMDB_API_KEY` is set in the environment, fetch poster paths for catalogue
  movies via the TMDB API at export time and store `poster_path` strings (not images); show the TMDB
  attribution in the app footer. Otherwise the UI uses typographic cards. Never block on this.

**Acceptance:** zod schemas in `web/lib/schemas.ts` validate every file (tested in Phase 12); sizes are within limits.

---

## Phase 12 — Next.js frontend — `web/`

### 12.1 Stack (pin exact versions)
Next.js (App Router, latest stable), strict TypeScript, Tailwind CSS, shadcn/ui (Radix: Command for search,
Dialog, Tabs, Slider, Tooltip, Badge, Sheet, Skeleton, ScrollArea), Recharts for model charts, zod, Vitest,
Playwright. `output: "export"` (fully static). npm.

### 12.2 Design skills (required)
**Before writing any UI code, list every installed skill and plugin, then load the user's `taste` skill,
`ponytail`, and every other installed UI / frontend / design skill.** Record which ones you loaded in
DECISIONS.md, follow them for every visual decision, and re-consult them in each review round. Where they
conflict with §12.3, they win. If one can't be found, log that and continue.

### 12.3 Design direction (baseline)
An **editorial, cinematic but restrained** product, like a well-designed film-journal or streaming-service
browse page, not a template.
- **Banned:** purple/blue gradients, glassmorphism, glowing borders, emoji, "✨ AI-powered" copy, vague hero
  slogans, generic dashboard cards for movie content, stock illustrations, lorem ipsum, bouncy animations.
- **Colour:** dark theme first (a near-black warm neutral) plus a light theme; one accent; posters or typographic
  cards provide the colour.
- **Typography:** an expressive display serif or a characterful sans for titles, paired with a clean sans for UI;
  tabular numerals for all metrics; a clear type scale.
- **Typographic movie card** (no poster): title set large, year and genres small, the top 2 tags as quiet labels,
  and a deterministic colour field derived from the genres. It should look designed, not like a fallback.
- **Motion:** subtle and fast (150–250 ms), with layout transitions as recommendations update; respect
  `prefers-reduced-motion`.
- **Charts** on model pages: titles that state the insight, labelled axes, minimal gridlines, direct labels.
- Accessible: keyboard navigation everywhere (search with ⌘K / Ctrl-K), focus rings, WCAG AA,
  responsive down to 390px.

### 12.4 Pages
1. `/` **Recommend:** onboarding: "Pick 5 movies you love." Use search (Command palette over the catalogue) plus
   a curated grid of 30 well-known, genre-diverse movies to tap. Picks show as removable chips. After each pick,
   recommendations update live: a top-20 grid, each with an explanation line ("Because you liked Heat · tags:
   heist, tense"), a **Diversity** slider (MMR λ) and genre filters. Add an empty state before any picks and a
   "Start over" action. Picks persist in `localStorage` (wrapped in try/catch).
2. `/movie/[id]` **Movie:** details, similar movies (item-kNN and content tabs), and the tag profile. Pre-render
   all catalogue ids with `generateStaticParams`, or use a single client route with a query param if the build gets
   too big (log the choice).
3. `/how-it-works` **System:** an architecture diagram (retrieval sources → candidate union → LambdaRank → MMR →
   explanations) as clean SVG, with a short explanation of each stage in plain language.
4. `/results` **Model performance:** tabs for Accuracy (model comparison table and NDCG@K bars with CIs),
   Candidates (recall vs N), Ranker (ablations, SHAP), Diversity (λ trade-off), Cold start (NDCG vs k picks),
   and Fairness/bias (head vs tail, light vs heavy users).
5. `/about`: dataset, licence citation, limitations, links to the GitHub repo and evaluation report.

### 12.5 Browser engine — `web/lib/engine/`
- `foldin.ts`: implicit-ALS fold-in for the picked items using `YᵀY` from meta: solve the 64×64 system
  with Cholesky.
- `retrieve.ts`: ALS dot products over the catalogue, neighbour aggregation, content cosine on the PCA vectors,
  and popular-in-genre; union and cap, exactly as in Python.
- `features.ts` + `tree.ts` (LightGBM dump-model evaluator with `<=` numerical and `==` categorical splits,
  `default_left`, missing types), `rerank.ts` (MMR), `explain.ts`.
- Run the pipeline in a **Web Worker**; target under 150 ms per update on a laptop, and measure it in a test.

### 12.6 Tests
- **Parity (Vitest, must pass)** on all 500 `parity_cases.json`: fold-in vector max abs diff < 1e-4; candidate set
  identical for ≥ 99% of cases; ranker scores |diff| < 1e-5; the final top 10 identical for ≥ 98% of cases (ties
  within 1e-6 may swap). Fix the engine; don't loosen thresholds.
- zod validation of every data file; unit tests for Cholesky, MMR and the tree evaluator.
- **Playwright:** all routes load without console errors; picking 5 preset movies produces 20 recommendations with
  explanations; the diversity slider changes the list; screenshots at 1440px and 390px, dark and light, saved to
  `web/e2e/screenshots/`.
- **Visual self-review:** look at every screenshot (Read the PNGs). Compare against §12.3 and the design skills,
  log issues in `web/DESIGN_REVIEW.md`, fix them and re-shoot. At least 2 rounds.
- `npm run lint`, `typecheck`, `test` and `build` all pass.

### 12.7 Deployment (Vercel)
Static export to `web/out/`. In the README: push → vercel.com → Add New Project → import the repo →
**Root Directory = `web`** → Deploy. Add the page title, description, an Open Graph image (rendered with
Playwright from the real Recommend page with sample picks) and a favicon.

**Acceptance:** all tests pass; `npm run build` succeeds; DESIGN_REVIEW.md shows 2+ rounds with fixes.

---

## Phase 13 — README & polish
- Run `make all` end to end once more (`dev_mode: false`), then `make lint` and `make test`.
- `README.md` (first person, as the user's project): a one-paragraph pitch; a "Live demo" placeholder link; 2–3
  screenshots; a Mermaid architecture diagram; a headline-results table (NDCG@10 and Recall@20 for popularity, item-kNN,
  ALS, content, ranker and ranker+MMR; candidate recall@300; cold-start NDCG at 5 picks; coverage); 4–6 key figures;
  how to reproduce (`make setup && make all`; `cd web && npm install && npm run dev`); Deploy steps; repo structure;
  the dataset citation and licence note; limitations; what I'd do next (online A/B test, sequence models, implicit
  signals beyond ratings).
- `RESUME_BULLETS.md`: three bullets using the real final numbers.
- Final commit `docs: final results and README`, push, and mark PROGRESS.md COMPLETE with a results summary.
