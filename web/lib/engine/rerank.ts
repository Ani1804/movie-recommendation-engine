import type { EngineData } from "./types";

/** Greedy MMR over a pool (already ordered by ranker score). Returns catalogue indices. */
export function mmr(data: EngineData, pool: number[], scores: number[], lambda: number, k: number): number[] {
  const { z, d } = data;
  const n = pool.length;
  let lo = Infinity;
  let hi = -Infinity;
  for (const s of scores) {
    lo = Math.min(lo, s);
    hi = Math.max(hi, s);
  }
  const span = Math.max(hi - lo, 1e-9);
  const rel = scores.map((s) => (s - lo) / span);
  const maxsim = new Float64Array(n);
  const taken = new Uint8Array(n);
  const out: number[] = [];
  for (let t = 0; t < Math.min(k, n); t++) {
    let best = -1;
    let bestObj = -Infinity;
    for (let j = 0; j < n; j++) {
      if (taken[j]) continue;
      const obj = lambda * rel[j] - (1 - lambda) * maxsim[j];
      if (obj > bestObj) {
        bestObj = obj;
        best = j;
      }
    }
    if (best < 0) break;
    taken[best] = 1;
    out.push(pool[best]);
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let q = 0; q < d; q++) s += z[pool[j] * d + q] * z[pool[best] * d + q];
      if (s > maxsim[j]) maxsim[j] = s;
    }
  }
  return out;
}

/** Top `pool` candidates by score, ties to the lower catalogue index. */
export function rankPool(cand: Int32Array, scores: Float64Array, pool: number): { items: number[]; scores: number[] } {
  const order = Array.from(cand.keys()).sort((a, b) =>
    scores[a] === scores[b] ? cand[a] - cand[b] : scores[a] > scores[b] ? -1 : 1,
  );
  const top = order.slice(0, pool);
  return { items: top.map((i) => cand[i]), scores: top.map((i) => scores[i]) };
}
