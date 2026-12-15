"""Phase 8: cold start. New users via ALS fold-in from k picks; new items via ridge on content."""
from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.sparse import csr_matrix  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

from recsys.config import Config, data_dir, load_config, report_dir  # noqa: E402
from recsys.content import item_vectors  # noqa: E402
from recsys.io import read_json, setup_logging, write_json  # noqa: E402
from recsys.matrix import Split, evaluate_topk, load_split, recommend  # noqa: E402

log = logging.getLogger("coldstart")
KS = [1, 3, 5, 10]


def fold_in(V: np.ndarray, picks: np.ndarray, alpha: float, reg: float,
            YtY: np.ndarray | None = None) -> np.ndarray:
    """Implicit-ALS user update with item factors fixed, for a batch of pick sets.

    picks (n x k) item indices. Solves (YtY + (alpha-1) sum y y^T + reg I) x = alpha sum y, which is
    the same system `implicit` solves for a user whose positives all have confidence alpha.
    """
    YtY = V.T @ V if YtY is None else YtY
    Y = V[picks].astype(np.float64)  # n x k x f
    A = YtY[None] + reg * np.eye(V.shape[1])[None] + (alpha - 1.0) * np.einsum("nkf,nkg->nfg", Y, Y)
    b = alpha * Y.sum(1)
    return np.linalg.solve(A, b[..., None])[..., 0].astype(np.float32)


def _z(S: np.ndarray) -> np.ndarray:
    return (S - S.mean(1, keepdims=True)) / np.maximum(S.std(1, keepdims=True), 1e-9)


def sample_picks(hist: csr_matrix, users: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty((len(users), k), np.int32)
    for a, u in enumerate(users):
        row = hist.indices[hist.indptr[u]:hist.indptr[u + 1]]
        out[a] = rng.choice(row, k, replace=False)
    return out


def picks_matrix(picks: np.ndarray, users: np.ndarray, shape: tuple[int, int]) -> csr_matrix:
    rows = np.repeat(users, picks.shape[1])
    return csr_matrix((np.ones(picks.size, np.float32), (rows, picks.ravel())), shape=shape)


def simulate(cfg: Config, split: Split, V: np.ndarray, vecs: np.ndarray, p: dict) -> dict:
    """NDCG@10 vs number of picks for four methods; evaluated on each user's held-out test positives."""
    nnz = np.diff(split.trainval.indptr)
    users = split.eval_users[nnz[split.eval_users] >= max(KS)]  # enough positives to draw 10 picks
    pop = np.asarray(split.trainval.sum(0)).ravel().astype(np.float32)
    logpop = np.log1p(pop)
    YtY = V.T @ V
    # blend weights tuned at k=5 on the separate ranker users (never the evaluation users)
    tune_users = split.ranker_users[nnz[split.ranker_users] >= max(KS)][:3000]
    out: dict = {m: {} for m in ("foldin", "content", "popularity", "blend")}

    def methods(picks_by_user: dict[int, np.ndarray], wc: float, wp: float) -> dict:
        def fold(u: np.ndarray) -> np.ndarray:
            return fold_in(V, np.vstack([picks_by_user[x] for x in u]), p["alpha"], p["regularization"],
                           YtY) @ V.T

        def cont(u: np.ndarray) -> np.ndarray:
            prof = vecs[np.vstack([picks_by_user[x] for x in u])].mean(1)
            return (prof / np.maximum(np.linalg.norm(prof, axis=1, keepdims=True), 1e-9)) @ vecs.T

        return {"foldin": fold, "content": cont,
                "popularity": lambda u: np.broadcast_to(pop, (len(u), len(pop))),
                "blend": lambda u: _z(fold(u)) + wc * _z(cont(u)) + wp * _z(np.tile(logpop, (len(u), 1)))}

    def run(us: np.ndarray, k: int, truth: csr_matrix, wc: float, wp: float, which: list[str]) -> dict:
        picks = sample_picks(split.trainval, us, k, cfg.seed + k)
        seen = picks_matrix(picks, us, split.train.shape)
        by_user = dict(zip(us.tolist(), picks, strict=True))
        res = {}
        for name, fn in methods(by_user, wc, wp).items():
            if name in which:
                top, _ = recommend(fn, us, seen, 10)
                res[name] = evaluate_topk(top, us, truth, split, ks=[10])
        return res

    best, grid = (0.0, 0.0), {}
    for wc in (0.0, 0.25, 0.5):
        for wp in (0.0, 0.1, 0.25):
            grid[(wc, wp)] = run(tune_users, 5, split.valid, wc, wp, ["blend"])["blend"]["ndcg@10"]
    best = max(grid, key=grid.get)
    log.info("blend weights (content, pop) = %s", best)
    for k in KS:
        res = run(users, k, split.test, *best, list(out))
        for m, r in res.items():
            out[m][k] = {"ndcg@10": r["ndcg@10"], "recall@10": r["recall@10"], "hit@10": r["hit@10"]}
        log.info("k=%d %s", k, {m: round(out[m][k]["ndcg@10"], 4) for m in out})
    out["blend_weights"] = {"content": best[0], "popularity": best[1]}
    return out


def new_item_eval(cfg: Config, split: Split, vecs: np.ndarray, p: dict) -> dict:
    """Hold out 10% of items, refit ALS without them, predict their factors from content (ridge)."""
    from recsys.als import ALS

    rng = np.random.default_rng(cfg.seed)
    n = split.n_items
    held = np.sort(rng.choice(n, max(int(0.1 * n), 20), replace=False))
    keep = np.setdiff1d(np.arange(n), held)
    mask = np.ones(n, np.float32)
    mask[held] = 0
    hist = (split.trainval @ __import__("scipy.sparse", fromlist=["diags"]).diags(mask)).tocsr()
    hist.eliminate_zeros()
    als = ALS(iterations=cfg["als"]["iterations"], seed=cfg.seed, **p).fit(hist)
    ridge = Ridge(alpha=1.0).fit(vecs[keep], als.V[keep])
    pred = ridge.predict(vecs[held]).astype(np.float32)
    tv = split.test[:, held].tocsr()
    users = np.where(np.diff(tv.indptr) > 0)[0]
    seen = split.trainval[:, held].tocsr()
    S = als.U[users] @ pred.T
    c = seen[users].tocoo()
    S[c.row, c.col] = -np.inf
    gprof = split.trainval[users] @ vecs
    gprof /= np.maximum(np.linalg.norm(gprof, axis=1, keepdims=True), 1e-9)
    Sg = gprof @ vecs[held].T
    Sg[c.row, c.col] = -np.inf

    def score(M: np.ndarray) -> dict:
        t = tv[users].toarray() > 0
        aucs, rec = [], []
        for a in range(len(users)):
            valid = np.isfinite(M[a])
            pos, neg = M[a][valid & t[a]], M[a][valid & ~t[a]]
            if len(pos) == 0 or len(neg) == 0:
                continue
            aucs.append((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())
            top = np.argsort(-np.where(valid, M[a], -np.inf))[:10]
            rec.append(t[a][top].sum() / t[a].sum())
        return {"auc": float(np.mean(aucs)), "recall@10": float(np.mean(rec)), "users": len(aucs)}

    return {"held_out_items": len(held), "ridge_factors": score(S), "content_profile": score(Sg),
            "random_expected": {"auc": 0.5, "recall@10": min(10 / len(held), 1.0)}}


def run(cfg: Config) -> None:
    split = load_split(cfg)
    art = data_dir(cfg, "artifacts")
    vecs = item_vectors(cfg, split)
    p = read_json(report_dir(cfg) / "metrics" / "baselines.json")["params"]["als"]
    V = np.load(art / "als_test.npz")["V"]
    out = {"new_user": simulate(cfg, split, V, vecs, p), "new_item": new_item_eval(cfg, split, vecs, p)}
    write_json(report_dir(cfg) / "metrics" / "coldstart.json", out)
    report(cfg, out)


def report(cfg: Config, out: dict) -> None:
    rd = report_dir(cfg)
    nu = out["new_user"]
    names = {"foldin": "ALS fold-in", "content": "Content only", "popularity": "Popularity", "blend": "Blend"}
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m, lab in names.items():
        ax.plot(KS, [nu[m][k]["ndcg@10"] for k in KS], "-o", label=lab)
    ax.set(xlabel="Number of movies picked", ylabel="NDCG@10 on held-out test positives",
           title="Fold-in overtakes popularity after a few picks", xticks=KS)
    ax.legend()
    fig.tight_layout()
    fig.savefig(rd / "figures" / "coldstart_curve.png", dpi=130)
    plt.close(fig)
    tab = pd.DataFrame({lab: {k: nu[m][k]["ndcg@10"] for k in KS} for m, lab in names.items()}).T
    ni = out["new_item"]
    md = f"""# Cold start

## New user (the web scenario)

Each simulated user reveals k random positives; the model never sees anything else about them. Metrics
are NDCG@10 against the user's held-out test positives, with only the k picks excluded from the list.

{tab.round(4).to_markdown()}

![cold-start curve](figures/coldstart_curve.png)

Blend weights (content, popularity), tuned at k=5 on separate users: {nu['blend_weights']}.

## New item

{ni['held_out_items']} items were held out, ALS was refit without them, and a ridge regression from content
vectors to ALS item factors produced their factors. Ranking the held-out items for users who liked them:

| method | AUC | recall@10 among held-out items |
|---|---|---|
| ridge-predicted factors | {ni['ridge_factors']['auc']:.3f} | {ni['ridge_factors']['recall@10']:.3f} |
| content profile | {ni['content_profile']['auc']:.3f} | {ni['content_profile']['recall@10']:.3f} |
| random | 0.500 | {ni['random_expected']['recall@10']:.3f} |
"""
    (rd / "coldstart.md").write_text(md)


if __name__ == "__main__":
    setup_logging()
    run(load_config())
