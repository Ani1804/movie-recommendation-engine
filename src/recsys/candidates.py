"""Phase 5: multi-source candidate generation (ALS + item-kNN + content + popular-in-genre)."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz, save_npz

from recsys.als import ALS
from recsys.config import Config, data_dir, load_config, report_dir
from recsys.content import ContentModel, genre_matrix, item_vectors
from recsys.io import read_json, setup_logging, write_json
from recsys.itemknn import ItemKNN
from recsys.matrix import Split, load_split, recent_history

log = logging.getLogger("candidates")
SRC = ["als", "knn", "content", "popgenre"]
SIZE_KEY = {"als": "als", "knn": "itemknn", "content": "content", "popgenre": "popular_genre"}
STAGES = {"valid": ("train", "valid"), "test": ("trainval", "test")}


@dataclass
class Models:
    als: ALS
    knn: ItemKNN
    content: ContentModel  # retrieval source: profile of the user's last 10 positives
    content_full: ContentModel  # full-history profile (baseline and ranker feature)
    recent: csr_matrix  # last 10 positives per user
    hist: csr_matrix
    pop: np.ndarray  # positive counts per item in `hist`
    G: np.ndarray  # item x genre multi-hot
    vecs: np.ndarray


def get_models(cfg: Config, split: Split, stage: str, vecs: np.ndarray | None = None) -> Models:
    """Fit (or load cached) retrieval models for a stage ('valid' -> train, 'test' -> trainval)."""
    art = data_dir(cfg, "artifacts")
    hist = split.train if stage == "valid" else split.trainval
    vecs = item_vectors(cfg, split) if vecs is None else vecs
    p = read_json(report_dir(cfg) / "metrics" / "baselines.json")["params"]["als"]
    als = ALS(iterations=cfg["als"]["iterations"], seed=cfg.seed, **p)
    f = art / f"als_{stage}.npz"
    if f.exists():
        z = np.load(f)
        als.U, als.V = z["U"], z["V"]
    else:
        als.fit(hist)
        np.savez(f, U=als.U, V=als.V)
    kp = cfg["itemknn"]
    knn = ItemKNN(kp["neighbors"], kp["shrinkage"])
    knn.hist = hist
    f = art / f"knn_{stage}.npz"
    if f.exists():
        knn.S = load_npz(f)
    else:
        knn.fit(hist)
        save_npz(f, knn.S)
    G, _ = genre_matrix(split)
    recent = recent_history(split, stage)
    return Models(als, knn, ContentModel(vecs).fit(recent), ContentModel(vecs).fit(hist), recent, hist,
                  np.asarray(hist.sum(0)).ravel().astype(np.float32), G, vecs)


def _ranks(S: np.ndarray) -> np.ndarray:
    order = np.argsort(-S, axis=1, kind="stable")
    r = np.empty(S.shape, np.int32)
    np.put_along_axis(r, order, np.broadcast_to(np.arange(S.shape[1], dtype=np.int32), S.shape), 1)
    return r


def batch_sources(m: Models, users: np.ndarray, sizes: dict) -> dict:
    """Dense scores, 0-based ranks and the union priority matrix for a batch of users."""
    seen = m.hist[users].tocoo()
    out: dict = {}
    scorers = {"als": m.als.score, "knn": lambda u: (m.recent[u] @ m.knn.S).toarray(),
               "content": m.content.score}
    for name, fn in scorers.items():
        S = np.array(fn(users), dtype=np.float32, copy=True)
        S[seen.row, seen.col] = -np.inf
        out[name] = (S, _ranks(S))
    share = np.asarray(m.hist[users] @ m.G)
    top3 = np.argsort(-share, axis=1)[:, :3]
    T = np.zeros_like(share, dtype=np.float32)
    np.put_along_axis(T, top3, 1, 1)
    in_genre = (T @ m.G.T) > 0
    P = np.where(in_genre, m.pop[None], -np.inf).astype(np.float32)
    P[seen.row, seen.col] = -np.inf
    r = _ranks(P)
    r[~np.isfinite(P)] = 10**9
    out["popgenre"] = (P, r)
    prio = np.full(P.shape, np.inf, np.float32)
    for name in SRC:
        prio = np.minimum(prio, out[name][1] / np.float32(sizes[SIZE_KEY[name]]))
    prio[seen.row, seen.col] = np.inf
    out["prio"] = prio
    out["knn_full"] = m.knn.score(users)
    out["content_full"] = m.content_full.score(users)
    return out


def generate(cfg: Config, m: Models, users: np.ndarray, batch: int = 500) -> pd.DataFrame:
    sizes = cfg["candidates"]
    cap = sizes["max_total"]
    frames = []
    for s in range(0, len(users), batch):
        u = users[s:s + batch]
        b = batch_sources(m, u, sizes)
        sel = np.argpartition(b["prio"], cap - 1, axis=1)[:, :cap]
        ok = np.take_along_axis(b["prio"], sel, 1) < 1.0
        rows = np.repeat(np.arange(len(u)), cap).reshape(len(u), cap)[ok]
        cols = sel[ok]
        d = {"u": u[rows].astype(np.int32), "i": cols.astype(np.int32)}
        for name in SRC:
            S, R = b[name]
            d[f"{name}_score"] = S[rows, cols] if name != "popgenre" else np.where(
                np.isfinite(S[rows, cols]), S[rows, cols], 0)
            d[f"{name}_rank"] = np.minimum(R[rows, cols], 10**6).astype(np.int32)
            d[f"src_{name}"] = (R[rows, cols] < sizes[SIZE_KEY[name]]).astype(np.int8)
        d["knn_full_score"] = b["knn_full"][rows, cols].astype(np.float32)
        d["content_full_score"] = b["content_full"][rows, cols].astype(np.float32)
        frames.append(pd.DataFrame(d))
    df = pd.concat(frames, ignore_index=True)
    df["n_sources"] = df[[f"src_{n}" for n in SRC]].sum(1).astype(np.int8)
    return df


def label(df: pd.DataFrame, truth: csr_matrix) -> np.ndarray:
    return np.asarray(truth[df["u"].to_numpy(), df["i"].to_numpy()]).ravel() > 0


def recall_curves(cfg: Config, m: Models, users: np.ndarray, truth: csr_matrix,
                  sizes_n: list[int], batch: int = 500) -> dict:
    """Recall of each source alone and of the union (by priority) at several set sizes."""
    ranks: dict[str, list] = {n: [] for n in SRC + ["union"]}
    for s in range(0, len(users), batch):
        u = users[s:s + batch]
        b = batch_sources(m, u, cfg["candidates"])
        t = truth[u].tocoo()
        b["union"] = (None, _ranks(-b["prio"]))  # ascending priority = best first
        for n in ranks:
            ranks[n].append(b[n][1][t.row, t.col])
    curves = {}
    for n, r in ranks.items():
        r = np.concatenate(r)
        curves[n] = {int(N): float((r < N).mean()) for N in sizes_n}
    return curves


def run(cfg: Config) -> None:
    split = load_split(cfg)
    vecs = item_vectors(cfg, split)
    sizes_n = [10, 25, 50, 100, 200, 300, 500, 1000]
    res: dict = {}
    art = data_dir(cfg, "artifacts")
    for stage, (_, truth_name) in STAGES.items():
        users = split.ranker_users if stage == "valid" else split.eval_users
        truth = getattr(split, truth_name)
        m = get_models(cfg, split, stage, vecs)
        df = generate(cfg, m, users)
        df["label"] = label(df, truth)
        df.to_parquet(art / f"cands_{stage}.parquet")
        n_pos = truth[users].sum()
        avg = int(round(len(df) / len(users)))
        res[stage] = {
            "avg_size": avg,
            "candidates_per_user": len(df) / len(users),
            "union_recall_at_cap": float(df["label"].sum() / n_pos),
            "source_recall_at_own_size": {
                n: float(df.loc[df[f"src_{n}"] == 1, "label"].sum() / n_pos) for n in SRC},
            "curves": recall_curves(cfg, m, users, truth, sorted({*sizes_n, avg})),
        }
        log.info("%s: %s", stage, {k: v for k, v in res[stage].items() if k != "curves"})
    write_json(report_dir(cfg) / "metrics" / "candidates.json", res)
    plot_report(cfg, res, sizes_n)


def plot_report(cfg: Config, res: dict, sizes_n: list[int]) -> None:
    t = res["test"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    names = {"als": "ALS", "knn": "Item-kNN (last 10)", "content": "Content", "popgenre": "Popular in genre",
             "union": "Union"}
    for n, lab in names.items():
        c = t["curves"][n]
        ax.plot(list(map(int, c)), list(c.values()), marker="o", lw=3 if n == "union" else 1.5,
                label=lab, color="#111" if n == "union" else None)
    ax.plot([t["avg_size"]], [t["union_recall_at_cap"]], "*", ms=14, color="#e3a73b", zorder=5,
            label="Union as shipped")
    ax.set(xscale="log", xlabel="Candidate set size per user (log scale)",
           ylabel="Recall of test positives",
           title="The union edges out ALS at its real operating point")
    ax.legend()
    fig.tight_layout()
    fig.savefig(report_dir(cfg) / "figures" / "candidate_recall.png", dpi=130)
    plt.close(fig)
    cap = cfg["candidates"]["max_total"]
    best = max(t["curves"][n][cap] for n in SRC)
    avg = t["avg_size"]
    same = t["curves"]["als"][avg]
    rows = "\n".join(f"| {n} | " + " | ".join(f"{t['curves'][n][N]:.3f}" for N in sizes_n) + " |"
                     for n in names)
    md = f"""# Candidate retrieval

Sources: ALS top {cfg['candidates']['als']}, item-kNN top {cfg['candidates']['itemknn']} (neighbours of each user's
last 10 positives), content top {cfg['candidates']['content']} (profile of the last 10 positives), popular-in-top-3-genres top {cfg['candidates']['popular_genre']}; union
capped at {cap} per user.

![candidate recall](figures/candidate_recall.png)

Test recall by candidate set size (the union is ordered by normalised source rank):

| source | {' | '.join(str(n) for n in sizes_n)} |
|---|{'---|' * len(sizes_n)}
{rows}

- Union recall at the {cap}-item cap: **{t['union_recall_at_cap']:.3f}** with
  {t['candidates_per_user']:.0f} candidates per user on average.
- Best single source at size {cap}: {best:.3f}.
- At the union's real operating point ({avg} candidates per user) ALS alone recovers {same:.3f} against
  **{t['union_recall_at_cap']:.3f}** for the union ({t['union_recall_at_cap'] - same:+.3f}). The gain is small
  because ALS is strong; the other sources matter mainly as ranker features.
- Validation (train-only models): union recall {res['valid']['union_recall_at_cap']:.3f}.
"""
    (report_dir(cfg) / "candidates.md").write_text(md)


if __name__ == "__main__":
    setup_logging()
    run(load_config())
