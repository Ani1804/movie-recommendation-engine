"use client";

import * as Tabs from "@radix-ui/react-tabs";
import { useEffect, useMemo, useState } from "react";
import { GroupedBars, HBars, Legend, MultiLine, ValueBars } from "@/components/charts";
import { MetricsSummary } from "@/lib/schemas";

const MODEL_NAMES: Record<string, string> = {
  popularity: "Popularity", itemknn: "Item-kNN", als: "ALS", content: "Content", ranker: "Ranker", ranker_mmr: "Ranker + MMR",
};
const S = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)", "var(--s5)", "var(--s6)"];
const pct = (x: number, d = 1) => `${x >= 0 ? "+" : ""}${(x * 100).toFixed(d)}%`;
const TABS = [["accuracy", "Accuracy"], ["candidates", "Candidates"], ["ranker", "Ranker"], ["diversity", "Diversity"], ["cold", "Cold start"], ["bias", "Fairness and bias"]] as const;

function Block({ title, children, note }: { title: string; children: React.ReactNode; note?: React.ReactNode }) {
  return (
    <section className="flex flex-col gap-4">
      <h2 className="display max-w-[40ch] text-[clamp(24px,3vw,34px)] font-semibold leading-[1.1]">{title}</h2>
      {children}
      {note && <p className="max-w-[70ch] text-[14px] text-muted">{note}</p>}
    </section>
  );
}

function Table({ head, rows }: { head: string[]; rows: (string | number)[][] }) {
  return (
    <div className="overflow-x-auto">
      <table className="num w-full min-w-[520px] border-collapse text-[14px]">
        <thead>
          <tr className="border-b text-left" style={{ borderColor: "var(--line-strong)" }}>
            {head.map((h, i) => <th key={h} scope="col" className={`label py-2 font-semibold ${i ? "text-right" : ""}`}>{h}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={String(r[0])} className="border-b" style={{ borderColor: "var(--line)" }}>
              {r.map((c, i) => <td key={i} className={`py-2 ${i ? "text-right" : "font-medium"}`}>{c}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function Results() {
  const [m, setM] = useState<MetricsSummary | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    fetch("/data/metrics_summary.json").then((r) => r.json()).then((j) => setM(MetricsSummary.parse(j))).catch((e) => setErr(String(e)));
  }, []);
  const v = useMemo(() => {
    if (!m) return null;
    const names = Object.keys(MODEL_NAMES).filter((k) => m.models[k]);
    const ci = (k: string, metric: string) => m.ci[`${k}|${metric}`] ?? [m.models[k][metric], m.models[k][metric], m.models[k][metric]];
    const best = (["itemknn", "als"] as const).reduce((a, b) => (m.models[a]["ndcg@10"] > m.models[b]["ndcg@10"] ? a : b));
    const cs = m.coldstart as Record<string, Record<string, Record<string, number>>>;
    const ks = Object.keys(cs.foldin ?? {}).map(Number).sort((a, b) => a - b);
    return { names, ci, best, cs, ks };
  }, [m]);
  if (err) return <p role="alert">Results could not be loaded: {err}</p>;
  if (!m || !v) return <p className="text-muted">Loading results…</p>;
  const { names, ci, best, cs, ks } = v;
  const lift = m.models.ranker["ndcg@10"] / m.models[best]["ndcg@10"] - 1;
  const liftPop = m.models.ranker["ndcg@10"] / m.models.popularity["ndcg@10"] - 1;
  const sizes = Object.keys(m.candidate_curves.als).map(Number).sort((a, b) => a - b);
  const candSeries = [["als", "ALS"], ["knn", "Item-kNN (last 10)"], ["content", "Content"], ["popgenre", "Popular in genre"], ["union", "Union"]] as const;
  const candData = sizes.map((n) => ({ n, ...Object.fromEntries(candSeries.map(([k]) => [k, m.candidate_curves[k][String(n)]])) })) as Record<string, number>[];
  const cap = 300;
  const bestAt = Math.max(...candSeries.slice(0, 4).map(([k]) => m.candidate_curves[k][String(cap)] ?? 0));
  const abl = Object.entries(m.ranker_ablation).map(([k, val]) => ({ name: `Without ${k.replace("_", "-")}`, value: (val / m.models.ranker["ndcg@10"] - 1) * 100 }));
  const shap = Object.entries(m.shap_top).slice(0, 15).map(([name, value]) => ({ name: name.replace(/_/g, " "), value }));
  const sweep = m.rerank.sweep;
  const base = sweep.find((r) => r.lambda === 1) ?? sweep[0];
  const chosen = sweep.find((r) => r.lambda === m.rerank.chosen_lambda) ?? base;
  const coldSeries = [["foldin", "ALS fold-in"], ["content", "Content only"], ["popularity", "Popularity"], ["blend", "Blend"]] as const;
  const coldData = ks.map((k) => ({ k, ...Object.fromEntries(coldSeries.map(([n]) => [n, cs[n][String(k)]["ndcg@10"]])) })) as Record<string, number>[];
  const act = Object.keys(m.by_activity.als ?? {});
  const buckets = Object.keys(m.by_item_popularity_recall20.als ?? {});
  const groupKeys = ["popularity", "als", "ranker", "ranker_mmr"].filter((k) => m.models[k]);
  return (
    <div className="flex flex-col gap-8">
      <header>
        <p className="label mb-3">Offline evaluation · {m.dataset}</p>
        <h1 className="display max-w-[22ch] text-[clamp(34px,5vw,60px)] font-semibold leading-[1]">
          The ranker beats the best single model by {pct(lift, 0)}.
        </h1>
        <p className="mt-3 max-w-[62ch] text-[16px] text-muted">
          Every number comes from a per-user temporal split: the model sees each user&apos;s history, and is scored on their next five liked movies.
        </p>
      </header>
      <Tabs.Root defaultValue="accuracy" className="flex flex-col gap-8">
        <Tabs.List aria-label="Result sections" className="flex flex-wrap gap-1 border-b border-line">
          {TABS.map(([k, label]) => (
            <Tabs.Trigger key={k} value={k} className="-mb-px border-b-2 border-transparent px-3 py-2.5 text-[14px] text-muted hover:text-fg data-[state=active]:border-[var(--accent)] data-[state=active]:text-fg">
              {label}
            </Tabs.Trigger>
          ))}
        </Tabs.List>

        <Tabs.Content value="accuracy" className="flex flex-col gap-10">
          <Block title={`Ranker + MMR reaches ${m.models.ranker_mmr["ndcg@10"].toFixed(3)} NDCG@10, ${pct(liftPop, 0)} over popularity`}
            note={`Whiskers are 95% bootstrap intervals over ${"users"}. The ranker's gain over ${MODEL_NAMES[best]} is ${pct(lift)} NDCG@10.`}>
            <ValueBars yLabel="NDCG@10" data={names.map((k) => ({ name: MODEL_NAMES[k], value: ci(k, "ndcg@10")[0], lo: ci(k, "ndcg@10")[1], hi: ci(k, "ndcg@10")[2], hero: k.startsWith("ranker") }))} />
          </Block>
          <Table head={["Model", "NDCG@10", "Recall@20", "MAP@10", "Coverage@10", "Diversity@10"]}
            rows={names.map((k) => [MODEL_NAMES[k], m.models[k]["ndcg@10"].toFixed(4), m.models[k]["recall@20"].toFixed(4), m.models[k]["map@10"].toFixed(4), `${(m.models[k]["coverage@10"] * 100).toFixed(1)}%`, m.models[k]["diversity@10"].toFixed(3)])} />
        </Tabs.Content>

        <Tabs.Content value="candidates" className="flex flex-col gap-5">
          <Block title={`Merging four sources finds ${(m.candidate_union_recall * 100).toFixed(0)}% of future likes in ${cap} candidates`}
            note={`At ${cap} candidates the best single source reaches ${(bestAt * 100).toFixed(0)}%. The union orders items by their best normalised rank across sources.`}>
            <Legend items={candSeries.map(([, l], i) => ({ label: l, color: i === 4 ? "var(--fg)" : S[i] }))} />
            <MultiLine data={candData} x="n" xScale="log" xTicks={sizes} xLabel="Candidates per user (log scale)" yLabel="Recall of test positives"
              series={candSeries.map(([k, label], i) => ({ key: k, label, color: i === 4 ? "var(--fg)" : S[i], dash: undefined }))} />
          </Block>
        </Tabs.Content>

        <Tabs.Content value="ranker" className="flex flex-col gap-12">
          <Block title="Dropping any feature group costs accuracy; retrieval scores matter most"
            note="Each bar retrains the tuned ranker without one group of features and shows the change in test NDCG@10.">
            <HBars data={abl} xLabel="Change in test NDCG@10 (%)" digits={1} signed h={220} />
          </Block>
          <Block title="Which features move the ranking" note="Mean absolute SHAP value over a sample of test candidates.">
            <HBars data={shap} xLabel="Mean |SHAP value|" digits={3} h={440} />
          </Block>
        </Tabs.Content>

        <Tabs.Content value="diversity" className="flex flex-col gap-5">
          <Block title={`MMR at λ = ${m.rerank.chosen_lambda} adds ${pct(chosen["diversity@10"] / base["diversity@10"] - 1, 0)} diversity for ${pct(chosen["ndcg@10"] / base["ndcg@10"] - 1)} NDCG`}
            note={`Coverage of the catalogue moves from ${(base["coverage@10"] * 100).toFixed(1)}% to ${(chosen["coverage@10"] * 100).toFixed(1)}%. The Diversity slider on the Recommend page moves λ along this curve.`}>
            <Table head={["λ", "NDCG@10", "Diversity@10", "Coverage@10"]} rows={sweep.map((r) => [r.lambda, r["ndcg@10"].toFixed(4), r["diversity@10"].toFixed(3), `${(r["coverage@10"] * 100).toFixed(1)}%`])} />
            <MultiLine data={sweep.map((r) => ({ d: r["diversity@10"], ndcg: r["ndcg@10"] })).sort((a, b) => a.d - b.d)} x="d" xLabel="Intra-list diversity@10" yLabel="NDCG@10"
              series={[{ key: "ndcg", label: "Ranker + MMR", color: "var(--accent)" }]} h={300} />
          </Block>
        </Tabs.Content>

        <Tabs.Content value="cold" className="flex flex-col gap-5">
          <Block title="After five picks, fold-in beats popularity"
            note="Each simulated new user reveals k random liked movies; scores are NDCG@10 on their held-out later likes. Fold-in is the same computation the Recommend page runs.">
            <Legend items={coldSeries.map(([, l], i) => ({ label: l, color: S[i] }))} />
            <MultiLine data={coldData} x="k" xTicks={ks} xLabel="Movies picked" yLabel="NDCG@10" series={coldSeries.map(([k, label], i) => ({ key: k, label, color: S[i] }))} />
          </Block>
        </Tabs.Content>

        <Tabs.Content value="bias" className="flex flex-col gap-12">
          <Block title="Heavy users are easier to serve than light ones" note="NDCG@10 by tercile of how many movies the user had liked before the test window.">
            <Legend items={groupKeys.map((k, i) => ({ label: MODEL_NAMES[k], color: S[i] }))} />
            <GroupedBars yLabel="NDCG@10" keys={groupKeys.map((k, i) => ({ key: k, label: MODEL_NAMES[k], color: S[i] }))}
              data={act.map((a) => ({ name: a, ...Object.fromEntries(groupKeys.map((k) => [k, m.by_activity[k][a]])) }))} />
          </Block>
          <Block title="Tail movies are recovered far less often than head movies" note="Share of each user's test positives found in the top 20, by item popularity bucket.">
            <GroupedBars yLabel="Recall@20" keys={groupKeys.map((k, i) => ({ key: k, label: MODEL_NAMES[k], color: S[i] }))}
              data={buckets.map((b) => ({ name: b, ...Object.fromEntries(groupKeys.map((k) => [k, m.by_item_popularity_recall20[k][b]])) }))} />
          </Block>
        </Tabs.Content>
      </Tabs.Root>
    </div>
  );
}
