# CLAUDE.md — Movie Recommendation Engine

You are building this project **autonomously, from start to finish**. The user will not be watching.
The full specification is in `PLAN.md`. Read it completely before writing any code.

## Operating rules (read every session)

1. **Never stop to ask the user a question.** When something is ambiguous, pick the most reasonable
   option, record it in `DECISIONS.md` (date, decision, reason, alternatives), and keep going.
2. **Resume from `PROGRESS.md`.** At the start of every session (including after context compaction),
   read `PROGRESS.md` and continue from the first unchecked task. Update it after every task:
   tick the box and add a one-line note with key numbers (e.g. "test NDCG@10 0.214").
3. **Work phase by phase in the order given in `PLAN.md`.** A phase is done only when all of its
   acceptance checks pass and `make test` passes.
   **Git: commit then and there.** Commit after **every completed task**, then `git push origin main`
   straight away. See "Git rules" below.
4. **If a check fails, debug it, don't skip it.** Try up to 3 genuinely different fixes. If it still fails,
   log the issue under "Known issues" in `PROGRESS.md`, use the documented fallback in `PLAN.md`, and
   move on. Never fake a result or silently loosen a check.
5. **Never run long-lived processes in the foreground** (e.g. `npm run dev`). Verify the frontend with
   `npm run build` and Playwright tests (Playwright starts and stops its own server via `webServer`).
6. **Never** use `sudo`, force-push (`--force`, `-f`), rewrite pushed history, `rm -rf` outside `data/interim` /
   `data/processed` / `artifacts`, or edit files outside this repo.
7. **Memory budget: this is a MacBook Air (assume 8–16 GB RAM).** Read the CSVs with DuckDB and convert
   to Parquet. Store interactions as `int32` ids + `float32` values and the user–item matrix as
   `scipy.sparse.csr_matrix`. Never build a dense user × item matrix. In `dev_mode`, use the
   `ml-latest-small` dataset or a user sample for fast iteration; the final run of each phase uses ML-25M.
8. **No leakage.** Every feature used to rank an interaction must be computed only from data
   **before** that interaction's time window. `tests/test_leakage.py` enforces the time split.
9. **Frontend work:** before any UI code, list the installed skills and plugins, then load the user's
   `taste` skill, `ponytail` and every other installed UI/design skill, and follow them (PLAN.md §12.2).
   The UI must look hand-designed, not like generic AI output.
10. **Slow internet:** the user's connection is slow. If `data/raw/ml-25m.zip` (or the extracted folder) is
    missing, don't download it yourself with a long command. Build everything that doesn't need it,
    using `ml-latest-small` (about 1 MB) for tests, and check again before each phase that needs ML-25M.

## Git rules (the repo belongs to the user: commits must be authored by them)

- Remote: `origin` = `https://github.com/Ani1804/movie-recommendation-engine.git`, branch `main`.
- **Author every commit with the user's own git identity** (`git config user.name` / `user.email` as already
  set on this machine). Never change git config, never pass `--author`, never set `GIT_AUTHOR_*` or
  `GIT_COMMITTER_*` variables.
- **No AI attribution anywhere:** commit messages must not contain `Co-Authored-By`, "Claude",
  "Anthropic", "Generated with", "AI", or robot emoji. The same goes for code comments, README, docs and
  the web app. (`.claude/settings.json` also turns attribution off; this rule is a backstop.)
- Commit messages in Conventional Commits style, short and specific, the way an engineer writes them:
  `feat(retrieval): add implicit ALS candidate generator`, `fix(eval): exclude seen items from top-K`,
  `docs: add evaluation report`, `test(web): add ranker parity tests`.
  Use one logical change per commit, and stage files by name (`git add <paths>`), not `git add -A` blindly.
- Before each commit run `git status`. **Never commit** `data/`, `artifacts/`, `.venv/`, `node_modules/`,
  `.env`, credentials, `web/.next/`, `web/out/`, or any file over 50 MB. Fix `.gitignore` if any appear.
- After each commit: `git push origin main`. If the push fails (auth/network), keep committing locally,
  note it in PROGRESS.md, and retry the push at the end of the next task. Never stop for it.
- First thing in Phase 0: run `git remote -v` and `git log --oneline -5`. If the remote already has
  commits, build on top of them (`git pull --rebase origin main` first). Never overwrite existing history.

## Conventions

- Frontend lives in `web/` (Next.js + TypeScript strict); see PLAN.md Phase 12.
- Python 3.11, virtual env in `.venv`, dependencies pinned in `requirements.txt`.
- All tunable numbers (K values, factors, regularisation, split sizes, trial counts) live in `config.yaml`.
- Code goes in `src/recsys/` as importable modules; each phase has an entry point `python -m recsys.<module>`
  and a matching `make` target.
- Outputs: `artifacts/` (models, matrices, scored tables; gitignored) and `reports/` (PNG figures,
  JSON metrics, markdown summaries; committed). Figures need titles and labelled axes.
- `random_state: 42` everywhere. Type hints, short docstrings, `ruff` clean, unit tests in `tests/`.
- Log with the `logging` module, not print.

## Files you maintain

- `PROGRESS.md` — checklist of every PLAN.md phase, ticked as you go, plus "Known issues".
- `DECISIONS.md` — every judgement call you make.
- `README.md` — written in the final phase (spec in PLAN.md).
