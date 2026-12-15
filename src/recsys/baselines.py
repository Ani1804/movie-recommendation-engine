"""Phase 4: popularity, item-kNN, ALS and content baselines, tuned on validation, reported on test.

Protocol: hyper-parameters are chosen on validation (models fit on train, seen = train). Test numbers
come from models refit on train + validation positives (seen = train + validation).
"""
from __future__ import annotations

import itertools
import logging
import time

import numpy as np
import pandas as pd

from recsys.als import ALS
from recsys.config import Config, data_dir, load_config, report_dir
from recsys.content import ContentModel, item_vectors
from recsys.io import setup_logging, write_json
from recsys.itemknn import ItemKNN
from recsys.matrix import Split, evaluate_topk, load_split, recommend, scalar_metrics

log = logging.getLogger("baselines")
KMAX = 50


class Popularity:
    def __init__(self, counts: np.ndarray):
        self.counts = counts.astype(np.float32)

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.counts, (len(users), len(self.counts)))


def recent_counts(split: Split, window: int, months: int | None) -> np.ndarray:
    """Positive counts per item from interactions in split windows <= `window`, optionally recent."""
    inter = split.interactions()
    p = inter[inter["is_pos"] & inter["split"].isin([0, 1] if window else [0])]
    if months is not None:
        p = p[p["ts"] >= p["ts"].max() - months * 30 * 86400]
    return np.bincount(p["i"], minlength=split.n_items).astype(np.float32)


def run_model(model, split: Split, seen, truth, vecs) -> dict:
    users = split.eval_users
    top, _ = recommend(model.score, users, seen, KMAX)
    return evaluate_topk(top, users, truth, split, vecs)


def als_candidates(cfg: Config) -> list[dict]:
    a = cfg["als"]
    g = a["grid"]
    if cfg.dev:  # tiny data: full grid
        return [dict(zip(g, v, strict=True)) for v in itertools.product(*g.values())]
    # full data: coordinate search (alpha, then factors, then regularisation) instead of 27 fits
    return [{"stage": "coordinate"}]


def tune_als(split: Split, vecs: np.ndarray) -> tuple[dict, list[dict]]:
    cfg = split.cfg
    a = cfg["als"]
    iters, seed = a["iterations"], cfg.seed
    log_rows: list[dict] = []

    def score(p: dict) -> float:
        t0 = time.time()
        m = ALS(iterations=iters, seed=seed, **p).fit(split.train)
        r = run_model(m, split, split.train, split.valid, vecs)["ndcg@10"]
        log_rows.append({**p, "valid_ndcg@10": r, "sec": round(time.time() - t0, 1)})
        log.info("ALS %s -> %.4f", p, r)
        return r

    g = a["grid"]
    if cfg.dev:
        best = max((dict(zip(g, v, strict=True)) for v in itertools.product(*g.values())), key=score)
        return best, log_rows
    best = {"factors": a["factors"], "regularization": a["regularization"], "alpha": a["alpha"]}
    cache: dict[tuple, float] = {}

    def cached(p: dict) -> float:
        key = tuple(sorted(p.items()))
        if key not in cache:
            cache[key] = score(p)
        return cache[key]

    for name in ("alpha", "factors", "regularization"):
        best = max(({**best, name: v} for v in g[name]), key=cached)
    return best, log_rows


def run(cfg: Config) -> None:
    split = load_split(cfg)
    vecs = item_vectors(cfg, split)
    out: dict = {"valid": {}, "test": {}, "params": {}}
    per_user: dict[str, np.ndarray] = {}

    # 1. popularity (global + recency-aware, window tuned on validation)
    pop_v = Popularity(recent_counts(split, 0, None))
    out["valid"]["popularity"] = scalar_metrics(run_model(pop_v, split, split.train, split.valid, vecs))
    months = cfg["popularity"]["recent_months"]
    rec = {m: run_model(Popularity(recent_counts(split, 0, m)), split, split.train, split.valid, vecs)
           for m in months}
    best_m = max(rec, key=lambda m: rec[m]["ndcg@10"])
    out["valid"]["popularity_recent"] = scalar_metrics(rec[best_m])
    out["params"]["recent_months"] = best_m

    # 2. item-kNN
    knn_p = cfg["itemknn"]
    knn = ItemKNN(knn_p["neighbors"], knn_p["shrinkage"]).fit(split.train)
    out["valid"]["itemknn"] = scalar_metrics(run_model(knn, split, split.train, split.valid, vecs))

    # 3. ALS
    best_als, grid_log = tune_als(split, vecs)
    out["params"]["als"] = best_als
    out["params"]["als_grid"] = grid_log
    out["valid"]["als"] = scalar_metrics(
        run_model(ALS(iterations=cfg["als"]["iterations"], seed=cfg.seed, **best_als).fit(split.train),
                  split, split.train, split.valid, vecs))

    # 4. content
    cm = ContentModel(vecs).fit(split.train)
    out["valid"]["content"] = scalar_metrics(run_model(cm, split, split.train, split.valid, vecs))

    # test: refit on train + validation
    th = split.trainval
    test_models = {
        "popularity": Popularity(recent_counts(split, 1, None)),
        "popularity_recent": Popularity(recent_counts(split, 1, best_m)),
        "itemknn": ItemKNN(knn_p["neighbors"], knn_p["shrinkage"]).fit(th),
        "als": ALS(iterations=cfg["als"]["iterations"], seed=cfg.seed, **best_als).fit(th),
        "content": ContentModel(vecs).fit(th),
    }
    for name, m in test_models.items():
        r = run_model(m, split, th, split.test, vecs)
        out["test"][name] = scalar_metrics(r)
        for k, d in r["per_user"].items():
            for metric, arr in d.items():
                per_user[f"{name}|{metric}@{k}"] = arr
        log.info("test %s ndcg@10=%.4f recall@20=%.4f", name, r["ndcg@10"], r["recall@20"])
    write_json(report_dir(cfg) / "metrics" / "baselines.json", out)
    np.savez_compressed(data_dir(cfg, "artifacts") / "per_user_baselines.npz", **per_user)
    write_report(cfg, out)


def write_report(cfg: Config, out: dict) -> None:
    cols = ["ndcg@10", "recall@10", "precision@10", "map@10", "hit@10", "mrr@10", "ndcg@20",
            "recall@20", "coverage@10", "diversity@10", "novelty@10", "popbias@10"]
    df = pd.DataFrame(out["test"]).T[cols]
    lines = ["# Baselines", "", "Test metrics (models refit on train + validation; seen items excluded).", "",
             df.round(4).to_markdown(), "", "Validation NDCG@10 used for tuning:", "",
             pd.Series({k: v["ndcg@10"] for k, v in out["valid"].items()}).round(4).to_markdown(), "",
             f"Selected ALS parameters: `{out['params']['als']}`; popularity window "
             f"{out['params']['recent_months']} months."]
    (report_dir(cfg) / "baselines.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    setup_logging()
    run(load_config())
