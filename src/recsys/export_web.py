"""Phase 11: export everything the static site needs, and train/evaluate the browser ranker."""
from __future__ import annotations

import json
import logging
import os
import re

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz

from recsys import webpipe as wp
from recsys.config import ROOT, Config, data_dir, load_config, report_dir
from recsys.content import genre_matrix, item_vectors
from recsys.features import pca_vectors
from recsys.io import read_json, setup_logging, write_json
from recsys.matrix import Split, load_split
from recsys.metrics import ranking_metrics

log = logging.getLogger("export")
TOP_TAGS = 10


def load_catalogue(cfg: Config, split: Split, vecs: np.ndarray) -> dict:
    """Catalogue ordering, tag lists, genre matrix and PCA vectors shared by both stages."""
    interim = data_dir(cfg, "interim")
    n_cat = min(cfg["web"]["catalogue_size"], split.n_items)
    count = np.asarray(split.trainval.sum(0)).ravel()
    cat = np.lexsort((np.arange(split.n_items), -count))[:n_cat]  # most-rated first, ties by index
    G, genres = genre_matrix(split)
    z, _ = pca_vectors(vecs, seed=cfg.seed)
    gdir = interim / "genome.npy"
    if gdir.exists():
        gm, gid = np.load(gdir), np.load(interim / "genome_ids.npy")
        names = pd.read_parquet(interim / "genome_tags.parquet")["tag"].tolist()
        pos = np.searchsorted(gid, split.item_ids[cat])
        has = (pos < len(gid)) & (gid[np.minimum(pos, len(gid) - 1)] == split.item_ids[cat])
        d = np.zeros((n_cat, gm.shape[1]), np.float32)
        d[has] = gm[pos[has]]
        d[has] -= gm.mean(0)  # distinctive tags: relevance above the tag's average
        d = np.maximum(d, 0)
    else:  # dev dataset: genres act as tags
        names = genres
        d = G[cat].copy()
    top = np.argsort(-d, axis=1, kind="stable")[:, :TOP_TAGS]
    items = [[[int(t), round(float(d[r, t]), 2)] for t in top[r] if round(float(d[r, t]), 2) > 0]
             for r in range(n_cat)]
    dense = np.zeros((n_cat, len(names)), np.float64)
    for r, lst in enumerate(items):
        for t, v in lst:
            dense[r, t] = v
    return {"cat": cat, "G": G[cat].astype(np.float64), "genres": genres, "z": z[cat],
            "tag_names": names, "tag_items": items, "tags": dense}


def item_stats(split: Split, cat: np.ndarray, max_window: int) -> tuple[np.ndarray, np.ndarray]:
    """Rounded log count and mean rating for the catalogue from windows <= max_window."""
    h = split.interactions()
    h = h[h["window"] <= max_window]
    cnt = np.bincount(h["i"], minlength=split.n_items).astype(np.float64)
    s = np.bincount(h["i"], weights=h["rating"], minlength=split.n_items)
    mr = np.where(cnt > 0, s / np.maximum(cnt, 1), 3.5)
    return np.round(np.log1p(cnt[cat]), 2), np.round(mr[cat], 1)


def make_webdata(cfg: Config, split: Split, shared: dict, stage: str, year: np.ndarray) -> wp.WebData:
    art = data_dir(cfg, "artifacts")
    cat = shared["cat"]
    z_ = np.load(art / f"als_{stage}.npz")
    V = z_["V"].astype(np.float32)
    S = load_npz(art / f"knn_{stage}.npz").tocsr()[cat][:, cat].tolil()
    rows, cols, vals = [], [], []
    for r in range(S.shape[0]):
        c, v = np.array(S.rows[r], int), np.array(S.data[r], float)
        if len(c):
            o = np.lexsort((c, -v))[:50]
            rows += [r] * len(o)
            cols += c[o].tolist()
            vals += np.round(v[o], 3).tolist()
    Sc = csr_matrix((vals, (rows, cols)), shape=(len(cat), len(cat)))
    Sc.eliminate_zeros()
    p = read_json(report_dir(cfg) / "metrics" / "baselines.json")["params"]["als"]
    lc, mr = item_stats(split, cat, 0 if stage == "valid" else 1)
    return wp.WebData(V=V[cat].astype(np.float64), YtY=(V.astype(np.float64).T @ V.astype(np.float64)),
                      alpha=float(p["alpha"]), reg=float(p["regularization"]), S=Sc,
                      z=shared["z"].astype(np.float64), G=shared["G"], genres=shared["genres"], year=year,
                      lc=lc, mr=mr, tags=shared["tags"], tag_names=shared["tag_names"])


def simulate(W: wp.WebData, hist: csr_matrix, truth: csr_matrix, users: np.ndarray, cat: np.ndarray,
             ks: list[int], seed: int, max_users: int | None = None):
    """Yield (user, picks (catalogue idx), truth_cat (catalogue idx)) for simulated pick sets."""
    rng = np.random.default_rng(seed)
    inv = np.full(hist.shape[1], -1, np.int64)
    inv[cat] = np.arange(len(cat))
    n = 0
    for u in users:
        hp = inv[hist.indices[hist.indptr[u]:hist.indptr[u + 1]]]
        hp = hp[hp >= 0]
        tr = inv[truth.indices[truth.indptr[u]:truth.indptr[u + 1]]]
        tr = tr[tr >= 0]
        if len(hp) < 10 or len(tr) == 0:
            continue
        k = ks[rng.integers(len(ks))]
        yield u, rng.choice(hp, k, replace=False), tr
        n += 1
        if max_users and n >= max_users:
            return


def build_training(W: wp.WebData, gen) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X, y, grp = [], [], []
    for _, picks, tr in gen:
        c = wp.candidates(W, picks)
        X.append(wp.features(W, picks, c))
        y.append(np.isin(c["cand"], tr))
        grp.append(len(c["cand"]))
    return np.vstack(X), np.concatenate(y).astype(int), np.array(grp)


def train_web_ranker(cfg: Config, split: Split, shared: dict, Wv: wp.WebData) -> lgb.Booster:
    cat = shared["cat"]
    n_users = 12000 if not cfg.dev else None
    gen = simulate(Wv, split.train, split.valid, split.ranker_users, cat, list(range(1, 11)), cfg.seed, n_users)
    X, y, grp = build_training(Wv, gen)
    cut = int(0.8 * len(grp))
    r80 = grp[:cut].sum()
    names = wp.feature_names(shared["genres"])
    p = {"objective": "lambdarank", "metric": "ndcg", "eval_at": [10], "verbosity": -1, "seed": cfg.seed,
         "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 100, "feature_fraction": 0.8,
         "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "max_depth": 8}
    dt = lgb.Dataset(X[:r80], y[:r80], group=grp[:cut], feature_name=names)
    dv = lgb.Dataset(X[r80:], y[r80:], group=grp[cut:], feature_name=names)
    m = lgb.train(p, dt, 200, valid_sets=[dv], callbacks=[lgb.early_stopping(25, verbose=False)])
    log.info("web ranker: %d rows, %d users, best iter %d", len(y), len(grp), m.best_iteration)
    return m


def evaluate_web(cfg: Config, split: Split, shared: dict, Wt: wp.WebData, model: lgb.Booster,
                 lam: float, ks=(1, 3, 5, 10)) -> dict:
    cat = shared["cat"]
    n_eval = 1500 if not cfg.dev else None
    out: dict = {}
    for k in ks:
        gen = simulate(Wt, split.trainval, split.test, split.eval_users, cat, [k], cfg.seed + k, n_eval)
        tops: dict[str, list] = {"foldin": [], "popularity": [], "pipeline": [], "pipeline_mmr": []}
        truth_rows, cols = [], []
        for a, (_, picks, tr) in enumerate(gen):
            c = wp.candidates(Wt, picks)
            s_als = c["als"][0]
            tops["foldin"].append(np.lexsort((np.arange(Wt.n), -s_als))[:10])
            pop = np.where(c["seen"], -np.inf, Wt.lc)
            tops["popularity"].append(np.lexsort((np.arange(Wt.n), -pop))[:10])
            sc = model.predict(wp.features(Wt, picks, c), num_iteration=model.best_iteration)
            pool, ps = wp.rank_pool(c["cand"], sc)
            tops["pipeline"].append(pool[:10])
            tops["pipeline_mmr"].append(wp.mmr_one(pool, ps, Wt.z, lam, 10))
            truth_rows += [a] * len(tr)
            cols += tr.tolist()
        T = csr_matrix((np.ones(len(cols)), (truth_rows, cols)), shape=(a + 1, Wt.n))
        out[k] = {}
        for name, lst in tops.items():
            r = ranking_metrics(np.array(lst), T, 10)
            out[k][name] = {"ndcg@10": float(r["ndcg"].mean()), "recall@10": float(r["recall"].mean())}
        log.info("web k=%d %s", k, {n: round(v["ndcg@10"], 4) for n, v in out[k].items()})
    return out


def parity_cases(cfg: Config, split: Split, shared: dict, Wt: wp.WebData, model: lgb.Booster, lam: float,
                 n: int = 500) -> list[dict]:
    cat = shared["cat"]
    gen = simulate(Wt, split.trainval, split.test, split.eval_users, cat, list(range(1, 11)), cfg.seed + 99, n)
    cases = []
    for _, picks, _ in gen:
        c = wp.candidates(Wt, picks)
        sc = model.predict(wp.features(Wt, picks, c), num_iteration=model.best_iteration)
        pool, ps = wp.rank_pool(c["cand"], sc)
        final = wp.mmr_one(pool, ps, Wt.z, lam, 20)
        cases.append({"picks": picks.tolist(), "foldin": np.round(c["u"], 10).tolist(),
                      "candidates": c["cand"].tolist(), "scores": np.round(sc, 10).tolist(),
                      "top20": final.tolist(), "explanations": [wp.explain_one(Wt, picks, int(i)) for i in final]})
    return cases


def run(cfg: Config) -> None:
    split = load_split(cfg)
    vecs = item_vectors(cfg, split)
    out_dir = ROOT / "web" / "public" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    shared = load_catalogue(cfg, split, vecs)
    cat = shared["cat"]
    movies = split.movies.iloc[cat].reset_index(drop=True)
    yr = movies["year"].to_numpy(np.float64)
    year_fill = float(np.nanmedian(yr))
    year = np.where(np.isnan(yr), year_fill, yr)
    Wt = make_webdata(cfg, split, shared, "test", year)
    Wv = make_webdata(cfg, split, shared, "valid", year)
    lam = float(cfg["rerank"]["mmr_lambda"])
    model = train_web_ranker(cfg, split, shared, Wv)
    evals = evaluate_web(cfg, split, shared, Wt, model, lam)

    # ---- files
    links = pd.read_parquet(data_dir(cfg, "interim") / "links.parquet").set_index("movieId")
    ids = split.item_ids[cat]
    tag_names = shared["tag_names"]
    cb = lambda lc: ("<50" if lc < np.log1p(50) else "<500" if lc < np.log1p(500) else  # noqa: E731
                     "<5k" if lc < np.log1p(5000) else "5k+")
    catalogue = [{"id": int(ids[r]), "title": re.sub(r"\s*\([^)]*\)$", "", movies["title_clean"][r]).strip() or movies["title_clean"][r],
                  "year": None if np.isnan(yr[r]) else int(yr[r]), "genres": list(movies["genres_list"][r]),
                  "tags": [tag_names[t] for t, _ in shared["tag_items"][r][:5]],
                  "lc": float(Wt.lc[r]), "mr": float(Wt.mr[r]), "count": cb(Wt.lc[r]),
                  "tmdbId": (None if int(ids[r]) not in links.index or pd.isna(links.loc[int(ids[r]), "tmdbId"])
                             else int(links.loc[int(ids[r]), "tmdbId"]))} for r in range(len(cat))]
    (out_dir / "catalogue.json").write_text(json.dumps(catalogue, separators=(",", ":")))
    Wt.V.astype("<f4").tofile(out_dir / "item_factors.bin")
    write_json(out_dir / "item_factors.meta.json", {
        "items": int(Wt.n), "factors": int(Wt.V.shape[1]), "regularization": Wt.reg, "alpha": Wt.alpha,
        "YtY": Wt.YtY.tolist()})
    S = Wt.S.tolil()
    (out_dir / "neighbors.json").write_text(json.dumps(
        {"ids": [list(map(int, r)) for r in S.rows], "sims": [list(map(float, r)) for r in S.data]},
        separators=(",", ":")))
    shared["z"].astype("<f4").tofile(out_dir / "genome_pca.bin")
    (out_dir / "genome_tags.json").write_text(json.dumps(
        {"dims": int(shared["z"].shape[1]), "names": tag_names, "items": shared["tag_items"]},
        separators=(",", ":")))
    (out_dir / "ranker.json").write_text(json.dumps(model.dump_model(num_iteration=model.best_iteration),
                                                    separators=(",", ":")))
    names = wp.feature_names(shared["genres"])
    write_json(out_dir / "ranker_features.json", {
        "features": names, "genres": shared["genres"], "year_fill": year_fill, "sizes": wp.SIZES,
        "max_total": wp.MAX_TOTAL, "pool": wp.POOL, "n_tags": wp.N_TAGS})
    pbg = {g: np.lexsort((np.arange(Wt.n), -np.where(Wt.G[:, k] > 0, Wt.lc, -1)))[:40].tolist()
           for k, g in enumerate(shared["genres"])}
    write_json(out_dir / "popular_by_genre.json", pbg)
    write_json(out_dir / "mmr.json", {"lambda": lam, "lambdas": [1.0, 0.95, 0.9, 0.8, 0.7, 0.5]})
    write_json(out_dir / "parity_cases.json", parity_cases(cfg, split, shared, Wt, model, lam))
    write_json(out_dir / "metrics_summary.json", metrics_summary(cfg, evals))
    # cold-start report gets the end-to-end pipeline curve
    cs_path = report_dir(cfg) / "metrics" / "coldstart.json"
    cs = read_json(cs_path)
    cs["web_pipeline_catalogue_only"] = evals
    write_json(cs_path, cs)
    sizes = {p.name: p.stat().st_size for p in out_dir.iterdir()}
    log.info("sizes MB: %s total %.1f", {k: round(v / 1e6, 2) for k, v in sizes.items()}, sum(sizes.values()) / 1e6)
    assert sum(sizes.values()) < 20e6 and max(sizes.values()) < 8e6, "web data over the size budget"
    if os.environ.get("TMDB_API_KEY"):
        log.info("TMDB_API_KEY set but poster fetching is not implemented; typographic cards are used")


def metrics_summary(cfg: Config, web_eval: dict) -> dict:
    rd = report_dir(cfg) / "metrics"
    ev, rk, rr = read_json(rd / "evaluation.json"), read_json(rd / "ranker.json"), read_json(rd / "rerank.json")
    cs, cd = read_json(rd / "coldstart.json"), read_json(rd / "candidates.json")
    return {"dataset": "MovieLens 25M" if not cfg.dev else "MovieLens small (dev)",
            "models": ev["models"], "ci": ev["ci"], "ranker_vs_best_single": ev["ranker_vs_best_single"],
            "by_activity": ev["by_activity"], "by_item_popularity_recall20": ev["by_item_popularity_recall20"],
            "rec_share_by_item_bucket": ev["rec_share_by_item_bucket"], "ranker_ablation": rk["ablation_test_ndcg@10"],
            "shap_top": rk["shap_top"], "rerank": rr, "candidate_curves": cd["test"]["curves"],
            "candidate_union_recall": cd["test"]["union_recall_at_cap"],
            "coldstart": {k: cs["new_user"][k] for k in cs["new_user"]}, "coldstart_web_pipeline": web_eval,
            "new_item": cs["new_item"], "ranker_lift_vs_best_single": rk.get("lift_vs_best_single"),
            "web_ranker": {"features": wp.feature_names([]), "note": "browser ranker uses picks-only features"}}


if __name__ == "__main__":
    setup_logging()
    run(load_config())
