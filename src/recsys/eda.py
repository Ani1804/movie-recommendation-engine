"""Phase 2: exploratory analysis -> reports/figures/eda_*.png and reports/eda.md."""
from __future__ import annotations

import logging

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from recsys.config import Config, data_dir, dataset_name, load_config  # noqa: E402
from recsys.io import setup_logging  # noqa: E402

log = logging.getLogger("eda")
C = "#2b6f77"


def _save(fig, cfg: Config, name: str) -> None:
    d = cfg.path("reports") / "figures"
    d.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(d / f"eda_{name}.png", dpi=130)
    plt.close(fig)


def run(cfg: Config) -> None:
    out = data_dir(cfg, "interim")
    con = duckdb.connect()
    r = f"'{out}/ratings.parquet'"
    n_ratings, n_users, n_items = con.execute(
        f"SELECT count(*), count(DISTINCT userId), count(DISTINCT movieId) FROM {r}").fetchone()
    f: list[str] = []

    dist = con.execute(f"SELECT rating, count(*) n FROM {r} GROUP BY 1 ORDER BY 1").df()
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.bar(dist["rating"], dist["n"] / n_ratings, width=0.4, color=C)
    ax.set(title="Ratings skew positive: 4.0 is the most common score", xlabel="Rating",
           ylabel="Share of ratings")
    _save(fig, cfg, "rating_distribution")
    pos_share = dist.loc[dist["rating"] >= 4, "n"].sum() / n_ratings
    f.append(f"{pos_share:.1%} of ratings are 4.0 or higher, so the positive threshold of 4.0 "
             f"labels {pos_share:.1%} of interactions as positives.")

    per_user = con.execute(f"SELECT count(*) n FROM {r} GROUP BY userId").df()["n"].to_numpy()
    per_item = con.execute(f"SELECT count(*) n FROM {r} GROUP BY movieId").df()["n"].to_numpy()
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, v, lab in ((axs[0], per_user, "user"), (axs[1], per_item, "movie")):
        vals, cnt = np.unique(v, return_counts=True)
        ax.loglog(vals, cnt, ".", color=C, ms=4)
        ax.set(xlabel=f"Ratings per {lab}", ylabel=f"Number of {lab}s",
               title=f"Ratings per {lab} follow a long tail")
    _save(fig, cfg, "long_tail")
    f.append(f"Median user has {int(np.median(per_user))} ratings; the heaviest user has "
             f"{per_user.max():,}. Median movie has {int(np.median(per_item))} ratings; "
             f"{(per_item < 20).mean():.1%} of movies have fewer than 20.")

    density = n_ratings / (n_users * n_items)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.bar(["Observed", "Empty"], [density, 1 - density], color=[C, "#bbbbbb"])
    ax.set(title=f"The user-item matrix is {1 - density:.2%} empty", ylabel="Share of cells")
    _save(fig, cfg, "sparsity")
    f.append(f"Matrix density is {density:.3%} ({n_users:,} users x {n_items:,} movies), "
             "which is why a sparse CSR matrix is required.")

    yr = con.execute(f"""SELECT year(ts) y, count(*) n FROM {r} GROUP BY 1 ORDER BY 1""").df()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(yr["y"], yr["n"], color=C, lw=2)
    ax.set(title="Rating activity by calendar year", xlabel="Year", ylabel="Ratings")
    _save(fig, cfg, "ratings_over_time")
    peak = yr.loc[yr["n"].idxmax()]
    f.append(f"Rating volume peaks in {int(peak['y'])} with {int(peak['n']):,} ratings, so time-aware "
             "splitting matters: tastes and catalogue drift.")

    s = np.sort(per_item)[::-1]
    cs = np.cumsum(s) / s.sum()
    top1, top10 = cs[max(int(0.01 * len(s)) - 1, 0)], cs[max(int(0.10 * len(s)) - 1, 0)]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(np.arange(1, len(s) + 1) / len(s) * 100, cs * 100, color=C, lw=2)
    ax.set(title=f"The top 10% of movies receive {top10:.0%} of ratings",
           xlabel="Top x% of movies by popularity", ylabel="Cumulative share of ratings (%)")
    _save(fig, cfg, "popularity_concentration")
    f.append(f"Popularity is concentrated: the top 1% of movies take {top1:.1%} of ratings and the "
             f"top 10% take {top10:.1%}, so popularity is a strong baseline.")

    movies = pd.read_parquet(out / "movies.parquet")
    rm = con.execute(f"SELECT movieId, count(*) n, avg(rating) m FROM {r} GROUP BY 1").df()
    ex = movies[["movieId", "year", "genres_list"]].explode("genres_list").dropna(subset=["year"])
    ex["decade"] = (ex["year"] // 10 * 10).astype(int)
    ex = ex[ex["decade"] >= 1950]
    share = ex.groupby(["decade", "genres_list"]).size().unstack(fill_value=0)
    share = share.div(share.sum(axis=1), axis=0)
    top_g = share.mean().sort_values(ascending=False).head(8).index
    fig, ax = plt.subplots(figsize=(8, 4))
    for g in top_g:
        ax.plot(share.index, share[g], marker="o", label=g)
    ax.set(title="Genre mix of the catalogue shifts by decade", xlabel="Release decade",
           ylabel="Share of genre tags")
    ax.legend(ncol=2, fontsize=8)
    _save(fig, cfg, "genre_by_decade")
    lead = share.idxmax(axis=1)
    f.append(f"{lead.mode()[0]} is the largest genre in {int((lead == lead.mode()[0]).sum())} of "
             f"{len(lead)} decades since 1950; the leading genre by decade is "
             + ", ".join(f"{d}s {g}" for d, g in lead.items()) + ".")

    m = movies.merge(rm, on="movieId")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.hexbin(np.log10(m["n"]), m["m"], gridsize=40, cmap="viridis", mincnt=1, bins="log")
    ax.set(title="Mean rating rises with popularity", xlabel="log10(number of ratings)",
           ylabel="Mean rating")
    _save(fig, cfg, "popularity_vs_rating")
    corr = np.corrcoef(np.log10(m["n"]), m["m"])[0, 1]
    f.append(f"Correlation between log popularity and mean rating is {corr:.2f}: popular movies "
             "are rated higher, which a popularity model exploits.")

    fig, ax = plt.subplots(figsize=(6, 3.8))
    genre_n = m.explode("genres_list").groupby("genres_list")["n"].sum().sort_values()
    ax.barh(genre_n.index, genre_n.values / 1e6, color=C)
    ax.set(title="Ratings by genre (a movie counts once per genre)", xlabel="Ratings (millions)")
    _save(fig, cfg, "genre_popularity")

    _umap(cfg, out, movies, rm, f)
    body = "\n".join(f"{i}. {t}" for i, t in enumerate(f, 1))
    figs = sorted((cfg.path("reports") / "figures").glob("eda_*.png"))
    md = [f"# Exploratory analysis ({dataset_name(cfg)})", "", "## Findings", "", body, "", "## Figures", ""]
    md += [f"![{p.stem}](figures/{p.name})" for p in figs]
    (cfg.path("reports") / "eda.md").write_text("\n".join(md) + "\n")
    log.info("wrote %d figures", len(figs))


def _umap(cfg: Config, out, movies: pd.DataFrame, rm: pd.DataFrame, f: list[str]) -> None:
    import umap

    if (out / "genome.npy").exists():
        X = np.load(out / "genome.npy")
        ids = np.load(out / "genome_ids.npy")
        what = "genome-tag"
    else:  # dev dataset has no genome: embed genre multi-hot instead
        genres = sorted({g for gl in movies["genres_list"] for g in gl})
        ids = movies["movieId"].to_numpy()
        X = np.array([[g in gl for g in genres] for gl in movies["genres_list"]], dtype=np.float32)
        what = "genre (no genome in dev dataset)"
    mv = movies.set_index("movieId").loc[ids]
    emb = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=cfg.seed
                    ).fit_transform(X)
    main = mv["genres_list"].map(lambda g: g[0] if len(g) else "None")
    top = main.value_counts().head(8).index
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(emb[:, 0], emb[:, 1], s=2, c="#cccccc")
    for g, col in zip(top, plt.cm.tab10.colors, strict=False):
        k = (main == g).to_numpy()
        ax.scatter(emb[k, 0], emb[k, 1], s=3, color=col, label=g)
    ax.legend(markerscale=4, fontsize=8)
    ax.set(title=f"UMAP of {what} vectors: genres form clusters", xlabel="UMAP 1", ylabel="UMAP 2")
    _save(fig, cfg, "umap")
    f.append(f"A UMAP of {what} vectors shows movies cluster by genre, supporting content-based "
             "similarity for diversity and cold start.")


if __name__ == "__main__":
    setup_logging()
    run(load_config())
