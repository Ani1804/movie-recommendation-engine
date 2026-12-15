import { explain } from "./explain";
import { buildFeatures } from "./features";
import { mmr, rankPool } from "./rerank";
import { retrieve } from "./retrieve";
import { predict } from "./tree";
import type { Candidates, EngineData, Recommendation } from "./types";

export interface Scored {
  cands: Candidates;
  scores: Float64Array;
}

/** Retrieval + ranking. Slow part; cache the result and re-run `finish` when only lambda/filters change. */
export function score(data: EngineData, picks: number[]): Scored {
  const cands = retrieve(data, picks);
  const X = buildFeatures(data, picks, cands);
  return { cands, scores: predict(data.ranker, X, data.cfg.features.length) };
}

export function finish(
  data: EngineData,
  picks: number[],
  s: Scored,
  opts: { lambda: number; k?: number; genres?: string[] },
): Recommendation[] {
  const k = opts.k ?? 20;
  const g = data.genres.length;
  let cand = s.cands.cand;
  let sc = s.scores;
  if (opts.genres && opts.genres.length) {
    const want = opts.genres.map((x) => data.genres.indexOf(x)).filter((x) => x >= 0);
    const keep = Array.from(cand.keys()).filter((r) => want.some((w) => data.G[cand[r] * g + w] > 0));
    cand = Int32Array.from(keep.map((r) => cand[r]));
    sc = Float64Array.from(keep.map((r) => s.scores[r]));
  }
  const pool = rankPool(cand, sc, data.cfg.pool);
  const scoreOf = new Map(pool.items.map((it, j) => [it, pool.scores[j]]));
  const final = mmr(data, pool.items, pool.scores, opts.lambda, k);
  return final.map((item) => ({ item, score: scoreOf.get(item) ?? 0, ...explain(data, picks, item) }));
}

export function recommend(data: EngineData, picks: number[], opts: { lambda?: number; k?: number; genres?: string[] } = {}) {
  const s = score(data, picks);
  return { scored: s, recs: finish(data, picks, s, { ...opts, lambda: opts.lambda ?? data.lambda }) };
}
