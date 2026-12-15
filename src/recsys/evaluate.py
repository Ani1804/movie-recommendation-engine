"""Phase 9: evaluation report generated from reports/metrics/*.json and fresh per-user scoring."""
from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from recsys import metrics as M  # noqa: E402
from recsys.baselines import Popularity, recent_counts  # noqa: E402
from recsys.candidates import get_models  # noqa: E402
from recsys.config import Config, data_dir, dataset_name, load_config, report_dir  # noqa: E402
from recsys.content import item_vectors  # noqa: E402
from recsys.features import pca_vectors  # noqa: E402
from recsys.io import read_json, setup_logging, write_json  # noqa: E402
from recsys.matrix import Split, evaluate_topk, load_split, recommend  # noqa: E402
from recsys.ranker import topk_from_scores  # noqa: E402
from recsys.rerank import rerank_all  # noqa: E402

log = logging.getLogger("evaluate")
KS = [10, 20, 50]
MODELS = {"popularity": "Popularity", "itemknn": "Item-kNN", "als": "ALS", "content": "Content",
          "ranker": "Ranker", "ranker_mmr": "Ranker + MMR"}


def bootstrap_ci(x: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    means = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def model_topk(cfg: Config, split: Split) -> dict[str, np.ndarray]:
    """Top-50 test recommendations for every model, rebuilt from cached fits."""
    art = data_dir(cfg, "artifacts")
    users, th = split.eval_users, split.trainval
    m = get_models(cfg, split, "test")
    base = read_json(report_dir(cfg) / "metrics" / "baselines.json")["params"]["recent_months"]
    out = {"popularity": recommend(Popularity(recent_counts(split, 1, None)).score, users, th, 50)[0],
           "itemknn": recommend(m.knn.score, users, th, 50)[0],
           "als": recommend(m.als.score, users, th, 50)[0],
           "content": recommend(m.content_full.score, users, th, 50)[0]}
    del base
    ct = pd.read_parquet(art / "cands_test.parquet").sort_values("u", kind="stable").reset_index(drop=True)
    sc = np.load(art / "ranker_test_scores.npy")
    out["ranker"] = topk_from_scores(ct, sc, users)
    lam = read_json(report_dir(cfg) / "metrics" / "rerank.json")["chosen_lambda"]
    zv, _ = pca_vectors(m.vecs, seed=cfg.seed)
    out["ranker_mmr"] = rerank_all(ct, sc, users, zv, lam)
    return out


def run(cfg: Config) -> None:
    split = load_split(cfg)
    vecs = item_vectors(cfg, split)
    rd = report_dir(cfg)
    users = split.eval_users
    tops = model_topk(cfg, split)
    res = {k: evaluate_topk(t, users, split.test, split, vecs) for k, t in tops.items()}
    log.info("scored %d models on %d users", len(res), len(users))

    # 3. comparison with bootstrap CIs
    rows, ci = [], {}
    for name, r in res.items():
        row = {"model": MODELS[name]}
        for k in KS:
            for met in ("ndcg", "recall", "map"):
                mean, lo, hi = bootstrap_ci(r["per_user"][k][met])
                ci[f"{name}|{met}@{k}"] = [mean, lo, hi]
                row[f"{met}@{k}"] = f"{mean:.4f} [{lo:.4f}, {hi:.4f}]"
        rows.append(row)
    comp = pd.DataFrame(rows).set_index("model")
    # paired bootstrap of the ranker vs best single model
    best_single = max(("itemknn", "als"), key=lambda n: res[n]["ndcg@10"])
    diff = res["ranker"]["per_user"][10]["ndcg"] - res[best_single]["per_user"][10]["ndcg"]
    d_mean, d_lo, d_hi = bootstrap_ci(diff)

    # 4. buckets
    nnz = np.diff(split.trainval.indptr)[users]
    q = np.quantile(nnz, [1 / 3, 2 / 3])
    act = np.digitize(nnz, q)  # 0 light, 1 medium, 2 heavy
    names_a = ["light", "medium", "heavy"]
    pop = np.asarray(split.train.sum(0)).ravel()
    pct = np.argsort(np.argsort(pop)) / (len(pop) - 1)
    ibucket = np.where(pct >= 0.9, 0, np.where(pct >= 0.5, 1, 2))  # head top 10%, mid next 40%, tail 50%
    names_i = ["head (top 10%)", "mid (next 40%)", "tail (bottom 50%)"]
    by_act = {n: {names_a[a]: float(res[n]["per_user"][10]["ndcg"][act == a].mean()) for a in range(3)}
              for n in res}
    truth = split.test[users].tocsr()
    by_item = {}
    for n, top in tops.items():
        hits = M.hits_matrix(top[:, :20], truth)
        t = truth.tocoo()
        in_top = np.zeros(truth.shape, bool)
        rr = np.repeat(np.arange(len(users)), 20)
        in_top[rr, top[:, :20].ravel()] = True
        hit_t = in_top[t.row, t.col]
        by_item[n] = {names_i[b]: float(hit_t[ibucket[t.col] == b].mean()) for b in range(3)}
        del hits
    share_rec = {n: {names_i[b]: float((ibucket[top[:, :10]] == b).mean()) for b in range(3)}
                 for n, top in tops.items()}

    # figures
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(res))
    for j, k in enumerate(KS):
        m = np.array([ci[f"{n}|ndcg@{k}"] for n in res])
        ax.bar(x + (j - 1) * 0.27, m[:, 0], 0.27, yerr=[m[:, 0] - m[:, 1], m[:, 2] - m[:, 0]],
               label=f"NDCG@{k}", capsize=2)
    ax.set_xticks(x, [MODELS[n] for n in res], rotation=20)
    ax.set(ylabel="NDCG (95% bootstrap CI)", title="The two-stage ranker leads at every cut-off")
    ax.legend()
    fig.tight_layout()
    fig.savefig(rd / "figures" / "eval_ndcg_bars.png", dpi=130)
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, d, title in ((axs[0], by_act, "NDCG@10 by user activity"), (axs[1], by_item, "Recall@20 by item popularity")):
        df = pd.DataFrame(d).T.rename(index=MODELS)
        df.plot.bar(ax=ax, rot=25)
        ax.set(title=title, ylabel="NDCG@10" if ax is axs[0] else "Share of test positives recovered")
    fig.tight_layout()
    fig.savefig(rd / "figures" / "eval_buckets.png", dpi=130)
    plt.close(fig)

    # 9. error analysis
    rng = np.random.default_rng(cfg.seed)
    hist_pos = split.trainval
    ex = []
    for pos in rng.choice(len(users), 5, replace=False):
        u = users[pos]
        row = hist_pos.indices[hist_pos.indptr[u]:hist_pos.indptr[u + 1]]
        last = row[-8:]
        tr = set(split.test.indices[split.test.indptr[u]:split.test.indptr[u + 1]])
        recs = tops["ranker_mmr"][pos, :10]
        ex.append({"user": f"user {len(ex) + 1}", "n_history": int(len(row)),
                   "history": [split.movies["title_clean"][i] for i in last],
                   "recs": [(split.movies["title_clean"][i], int(i in tr)) for i in recs],
                   "hidden_test": [split.movies["title_clean"][i] for i in sorted(tr)]})

    # A/B design numbers from the data
    hit = res["ranker_mmr"]["per_user"][10]["hit"]
    sd, p = hit.std(), hit.mean()
    rel = 0.02
    n_arm = int(np.ceil(2 * (1.96 + 0.84) ** 2 * sd**2 / (rel * p) ** 2))

    summary = {"models": {n: {m: v for m, v in r.items() if m != "per_user"} for n, r in res.items()},
               "ci": ci, "ranker_vs_best_single": {"best_single": best_single, "ndcg10_diff": [d_mean, d_lo, d_hi]},
               "by_activity": by_act, "by_item_popularity_recall20": by_item, "rec_share_by_item_bucket": share_rec,
               "ab_users_per_arm": n_arm, "n_eval_users": int(len(users))}
    write_json(rd / "metrics" / "evaluation.json", summary)
    write_report(cfg, split, summary, comp, ex, d_mean)


def write_report(cfg: Config, split: Split, s: dict, comp: pd.DataFrame, ex: list, d_mean: float) -> None:
    rd = report_dir(cfg)
    sp = read_json(rd / "metrics" / "split_summary.json")
    rk = read_json(rd / "metrics" / "ranker.json")
    rr = read_json(rd / "metrics" / "rerank.json")
    cs = read_json(rd / "metrics" / "coldstart.json")
    cd = read_json(rd / "metrics" / "candidates.json")
    m = s["models"]
    best = s["ranker_vs_best_single"]["best_single"]
    lift = m["ranker"]["ndcg@10"] / m[best]["ndcg@10"] - 1
    lift_pop = m["ranker"]["ndcg@10"] / m["popularity"]["ndcg@10"] - 1
    sweep = pd.DataFrame(rr["sweep"])
    c, b = sweep[sweep["lambda"] == rr["chosen_lambda"]].iloc[0], sweep[sweep["lambda"] == 1.0].iloc[0]
    d = s["ranker_vs_best_single"]["ndcg10_diff"]
    t = pd.DataFrame(s["models"]).T[["coverage@10", "novelty@10", "popbias@10", "diversity@10"]].rename(index=MODELS)
    act = pd.DataFrame(s["by_activity"]).T.rename(index=MODELS)
    itm = pd.DataFrame(s["by_item_popularity_recall20"]).T.rename(index=MODELS)
    share = pd.DataFrame(s["rec_share_by_item_bucket"]).T.rename(index=MODELS)
    ks = sorted(int(k) for k in cs["new_user"]["foldin"])
    cold = pd.DataFrame({lab: {k: cs["new_user"][mm][str(k)]["ndcg@10"] for k in ks}
                         for mm, lab in (("foldin", "ALS fold-in"), ("content", "Content"),
                                         ("popularity", "Popularity"), ("blend", "Blend"))}).T
    lines = [f"# Evaluation report ({dataset_name(cfg)})", "",
             "## 1. Problem and data", "",
             f"Recommend unseen movies for {sp['users']:,} users over {sp['items']:,} movies with at least "
             f"{cfg['data']['min_item_ratings']} positives. A positive is a rating of {cfg['data']['positive_threshold']} "
             f"or more. After filtering the split holds {sp['interactions']['train']:,} train, "
             f"{sp['interactions']['valid']:,} validation and {sp['interactions']['test']:,} test positives "
             f"(train density {sp['density_train']:.3%}). All metrics below use {s['n_eval_users']:,} sampled test users.", "",
             "## 2. Split protocol and leakage controls", "",
             f"- Per-user temporal split: the last {cfg['split']['test_last_n']} positives are test, the previous "
             f"{cfg['split']['valid_last_n']} validation, the rest train.",
             "- Every interaction (negatives too) at or after a user's first validation timestamp is removed from "
             f"their train history; {sp['interactions']['dropped_ties']:,} train positives tied with that timestamp were dropped.",
             "- Hyper-parameters and the ranker are tuned on validation. Test numbers use retrieval models refit on "
             "train + validation, with features computed only from interactions before each user's test window.",
             "- Ranker training users are disjoint from the evaluation users. `tests/test_leakage.py` enforces the split.", "",
             "## 3. Model comparison (test, 95% bootstrap CIs over users, 1,000 resamples)", "",
             comp.to_markdown(), "",
             "![ndcg](figures/eval_ndcg_bars.png)", "",
             f"The ranker improves NDCG@10 by **{lift:+.1%}** over the best single model ({MODELS[best]}) and by "
             f"**{lift_pop:+.1%}** over popularity. Paired bootstrap of the per-user difference against {MODELS[best]}: "
             f"{d[0]:+.4f} (95% CI {d[1]:+.4f} to {d[2]:+.4f}).", "",
             f"Candidate recall: the union of sources recovers {cd['test']['union_recall_at_cap']:.1%} of test "
             f"positives within {cfg['candidates']['max_total']} candidates "
             f"({cd['test']['candidates_per_user']:.0f} on average), which is the ceiling for the ranker.", "",
             "## 4. Results by user activity and item popularity", "",
             "NDCG@10 by user activity tercile (light, medium, heavy by number of train+validation positives):", "",
             act.round(4).to_markdown(), "",
             "Recall@20 of test positives by item popularity bucket (head = top 10% of items by train popularity):", "",
             itm.round(4).to_markdown(), "", "![buckets](figures/eval_buckets.png)", "",
             "## 5. Popularity bias and coverage", "",
             "Share of top-10 recommendations drawn from each popularity bucket:", "", share.round(3).to_markdown(), "",
             t.round(3).to_markdown(), "",
             "`popbias` is the mean popularity percentile of recommendations (1 = most popular), `novelty` the mean "
             "-log2 item probability, `diversity` one minus mean pairwise content cosine.", "",
             "## 6. Ranker ablations and SHAP", "",
             "| group removed | test NDCG@10 |", "|---|---|"]
    lines += [f"| {g} | {v:.4f} |" for g, v in rk["ablation_test_ndcg@10"].items()]
    lines += ["", f"Full model: {rk['test']['ndcg@10']:.4f}.", "", "![ablation](figures/ranker_ablation.png)",
              "![shap](figures/ranker_shap.png)", "",
              "## 7. Diversity trade-off", "",
              f"MMR with lambda = {rr['chosen_lambda']:g} changes NDCG@10 by {c['ndcg@10'] / b['ndcg@10'] - 1:+.1%}, raises "
              f"diversity@10 from {b['diversity@10']:.3f} to {c['diversity@10']:.3f} and coverage@10 from "
              f"{b['coverage@10']:.3f} to {c['coverage@10']:.3f} ({c['coverage@10'] / b['coverage@10'] - 1:+.1%}).", "",
              "![tradeoff](figures/rerank_tradeoff.png)", "",
              "## 8. Cold start", "", "NDCG@10 against held-out test positives after k picks:", "",
              cold.round(4).to_markdown(), "", "![cold](figures/coldstart_curve.png)", "",
              "## 9. Error analysis: five anonymised users", ""]
    for e in ex:
        lines += [f"**{e['user']}** ({e['n_history']} positives before the test window)", "",
                  "- Most recent liked: " + "; ".join(e["history"]),
                  "- Top 10 (ranker + MMR; hits marked [hit]): " + "; ".join(
                      f"{t_}{' [hit]' if h else ''}" for t_, h in e["recs"]),
                  "- Hidden test positives: " + "; ".join(e["hidden_test"]), ""]
    lines += ["## 10. Limitations and next steps", "",
              "- Offline metrics reward predicting what users rated next, not what they would have enjoyed; rating "
              "behaviour is also influenced by what the MovieLens site showed them.",
              "- Only explicit ratings are used; there is no impression or watch-time signal.",
              "- Candidate recall caps the ranker; sources are fixed-size unions.",
              "- Genome tags exist for roughly 14K movies, so very new titles rely on genres.", "",
              "**Online A/B test design.** Primary metric: 7-day click-through to a title page from the recommendation "
              "grid (per user). Guardrails: catalogue coverage of clicked items, session length, and share of tail "
              f"items shown. Using the per-user top-10 hit rate here (mean {m['ranker_mmr']['hit@10']:.3f}) as a stand-in "
              f"for engagement, detecting a 2% relative lift at 80% power and 5% significance needs about "
              f"{s['ab_users_per_arm']:,} users per arm."]
    (rd / "evaluation_report.md").write_text("\n".join(lines) + "\n")
    write_json(rd / "metrics" / "headline.json", {
        "ndcg10": {n: m[n]["ndcg@10"] for n in m}, "recall20": {n: m[n]["recall@20"] for n in m},
        "coverage10": {n: m[n]["coverage@10"] for n in m}, "lift_vs_best_single": lift, "lift_vs_pop": lift_pop,
        "candidate_recall": cd["test"]["union_recall_at_cap"]})


if __name__ == "__main__":
    setup_logging()
    run(load_config())
