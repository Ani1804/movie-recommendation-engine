"""Phase 6: LightGBM LambdaRank over the candidate set, with Optuna, ablations and SHAP."""
from __future__ import annotations

import logging

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import optuna  # noqa: E402
import pandas as pd  # noqa: E402

from recsys.config import Config, data_dir, load_config, report_dir  # noqa: E402
from recsys.content import item_vectors  # noqa: E402
from recsys.features import all_columns, build, feature_groups, pca_vectors  # noqa: E402
from recsys.io import read_json, setup_logging, write_json  # noqa: E402
from recsys.matrix import Split, evaluate_topk, load_split, scalar_metrics  # noqa: E402

log = logging.getLogger("ranker")
KMAX = 50


def topk_from_scores(cand: pd.DataFrame, scores: np.ndarray, users: np.ndarray, k: int = KMAX
                     ) -> np.ndarray:
    """Top-k item indices per user (rows follow `users`, which must be sorted)."""
    u = cand["u"].to_numpy()
    order = np.lexsort((-scores, u))
    su, si = u[order], cand["i"].to_numpy()[order]
    start = np.searchsorted(su, users)
    cnt = np.searchsorted(su, users, side="right") - start
    if (cnt < k).any():
        raise ValueError(f"{int((cnt < k).sum())} users have fewer than {k} candidates")
    return si[start[:, None] + np.arange(k)[None]].astype(np.int32)


def subsample(cand: pd.DataFrame, rng: np.random.Generator, max_neg: int = 100) -> np.ndarray:
    """Row mask keeping all positives and up to `max_neg` random negatives per user."""
    r = rng.random(len(cand))
    neg_rank = pd.Series(np.where(cand["label"], -1.0, r)).groupby(cand["u"].to_numpy()).rank(method="first")
    return (cand["label"].to_numpy() | (neg_rank.to_numpy() <= max_neg))


def _dataset(X: pd.DataFrame, cand: pd.DataFrame, cols: list[str]) -> lgb.Dataset:
    grp = cand.groupby("u", sort=False).size().to_numpy()  # cand is sorted by u
    return lgb.Dataset(X[cols].to_numpy(), label=cand["label"].astype(int).to_numpy(), group=grp,
                       feature_name=cols, free_raw_data=False)


def fit(params: dict, tr: tuple, va: tuple, cols: list[str], rounds: int = 600) -> lgb.Booster:
    p = {"objective": "lambdarank", "metric": "ndcg", "eval_at": [10], "verbosity": -1,
         "seed": 42, "lambdarank_truncation_level": 30, **params}
    return lgb.train(p, _dataset(*tr, cols), rounds, valid_sets=[_dataset(*va, cols)],
                     callbacks=[lgb.early_stopping(30, verbose=False)])


def ndcg10(model: lgb.Booster, X: pd.DataFrame, cand: pd.DataFrame, users: np.ndarray, truth,
           split: Split, cols: list[str]) -> float:
    top = topk_from_scores(cand, model.predict(X[cols].to_numpy(), num_iteration=model.best_iteration),
                           users)
    return float(evaluate_topk(top, users, truth, split, ks=[10])["ndcg@10"])


def run(cfg: Config) -> None:
    split = load_split(cfg)
    art = data_dir(cfg, "artifacts")
    zvecs, _ = pca_vectors(item_vectors(cfg, split), seed=cfg.seed)
    cv = pd.read_parquet(art / "cands_valid.parquet").sort_values(["u"], kind="stable").reset_index(drop=True)
    ct = pd.read_parquet(art / "cands_test.parquet").sort_values(["u"], kind="stable").reset_index(drop=True)
    Xv, Xt = build(cfg, split, "valid", cv, zvecs), build(cfg, split, "test", ct, zvecs)
    cols = all_columns(split)
    rng = np.random.default_rng(cfg.seed)
    users = np.unique(cv["u"])
    hold = np.sort(rng.choice(users, max(int(0.2 * len(users)), 1), replace=False))
    is_h = cv["u"].isin(hold).to_numpy()
    keep = subsample(cv, rng) & ~is_h
    tr = (Xv[keep].reset_index(drop=True), cv[keep].reset_index(drop=True))
    va = (Xv[is_h].reset_index(drop=True), cv[is_h].reset_index(drop=True))
    log.info("train rows %d (pos %.3f), holdout rows %d", len(tr[1]), tr[1]["label"].mean(), len(va[1]))

    def objective(trial: optuna.Trial) -> float:
        p = {"learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
             "num_leaves": trial.suggest_int("num_leaves", 15, 127, log=True),
             "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 400, log=True),
             "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
             "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0), "bagging_freq": 1,
             "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 50, log=True)}
        m = fit(p, tr, va, cols)
        return ndcg10(m, va[0], va[1], hold, split.valid, split, cols)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    r = cfg["ranker"]
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg.seed))
    study.optimize(objective, n_trials=r["optuna_trials"], timeout=r["optuna_timeout_sec"])
    best = {**study.best_params, "bagging_freq": 1}
    log.info("best valid ndcg@10 %.4f params %s (%d trials)", study.best_value, best, len(study.trials))

    model = fit(best, tr, va, cols)
    model.save_model(str(art / "ranker.txt"))
    test_users = split.eval_users
    scores = model.predict(Xt[cols].to_numpy(), num_iteration=model.best_iteration)
    np.save(art / "ranker_test_scores.npy", scores)
    res = evaluate_topk(topk_from_scores(ct, scores, test_users), test_users, split.test, split,
                        item_vectors(cfg, split))
    out = {"best_params": best, "n_trials": len(study.trials), "best_iteration": model.best_iteration,
           "valid_ndcg@10": study.best_value, "test": scalar_metrics(res), "features": cols}
    np.savez_compressed(art / "per_user_ranker.npz",
                        **{f"ranker|{m}@{k}": a for k, d in res["per_user"].items() for m, a in d.items()})

    # ---- ablations: drop one feature group, retrain with the tuned params, score on test
    abl = {}
    for g, gcols in feature_groups(split).items():
        c2 = [c for c in cols if c not in gcols]
        m2 = fit(best, tr, va, c2)
        abl[g] = ndcg10(m2, Xt, ct, test_users, split.test, split, c2)
        log.info("ablation -%s: test ndcg@10 %.4f (full %.4f)", g, abl[g], res["ndcg@10"])
    out["ablation_test_ndcg@10"] = abl

    # ---- SHAP on a sample of test rows
    import shap
    samp = Xt[cols].sample(min(5000, len(Xt)), random_state=cfg.seed)
    sv = shap.TreeExplainer(model).shap_values(samp.to_numpy())
    imp = pd.Series(np.abs(sv).mean(0), index=cols).sort_values(ascending=False)
    out["shap_top"] = imp.head(15).to_dict()
    write_json(report_dir(cfg) / "metrics" / "ranker.json", out)
    report(cfg, out, imp)


def report(cfg: Config, out: dict, imp: pd.Series) -> None:
    rd = report_dir(cfg)
    base = read_json(rd / "metrics" / "baselines.json")["test"]
    rows = {k: {m: v[m] for m in ("ndcg@10", "recall@10", "recall@20", "ndcg@20", "coverage@10")}
            for k, v in base.items() if k in ("popularity", "itemknn", "als", "content")}
    rows["ranker"] = {m: out["test"][m] for m in ("ndcg@10", "recall@10", "recall@20", "ndcg@20",
                                                    "coverage@10")}
    df = pd.DataFrame(rows).T
    best_single = max(df.loc[["itemknn", "als"], "ndcg@10"])
    lift = df.loc["ranker", "ndcg@10"] / best_single - 1
    lift_pop = df.loc["ranker", "ndcg@10"] / df.loc["popularity", "ndcg@10"] - 1
    out["lift_vs_best_single"], out["lift_vs_popularity"] = float(lift), float(lift_pop)
    write_json(rd / "metrics" / "ranker.json", out)

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    full = out["test"]["ndcg@10"]
    d = {g: (v - full) / full * 100 for g, v in out["ablation_test_ndcg@10"].items()}
    ax.barh(list(d), list(d.values()), color="#b3412f")
    ax.set(xlabel="Change in test NDCG@10 when the group is removed (%)",
           title="Retrieval scores carry most of the ranker's signal")
    fig.tight_layout()
    fig.savefig(rd / "figures" / "ranker_ablation.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    top = imp.head(15)[::-1]
    ax.barh(top.index, top.values, color="#2b6f77")
    ax.set(xlabel="Mean |SHAP value| (log-odds-like ranking score)",
           title="Top 15 features by global SHAP importance")
    fig.tight_layout()
    fig.savefig(rd / "figures" / "ranker_shap.png", dpi=130)
    plt.close(fig)
    abl = "\n".join(f"| {g} | {v:.4f} | {d[g]:+.1f}% |" for g, v in out["ablation_test_ndcg@10"].items())
    md = f"""# Learning-to-rank

LightGBM LambdaRank trained on validation-window labels with candidates from train-only models, evaluated
on the test window with models refit on train + validation. Optuna ran {out['n_trials']} trials.

{df.round(4).to_markdown()}

- Ranker NDCG@10 is **{lift:+.1%}** relative to the best single model and **{lift_pop:+.1%}** relative to
  popularity.

## Feature-group ablations (test NDCG@10, full model {full:.4f})

| group removed | NDCG@10 | change |
|---|---|---|
{abl}

![ablation](figures/ranker_ablation.png)

## SHAP

![shap](figures/ranker_shap.png)

Best parameters: `{out['best_params']}`; best iteration {out['best_iteration']}.
"""
    (rd / "ranker.md").write_text(md)


if __name__ == "__main__":
    setup_logging()
    run(load_config())
