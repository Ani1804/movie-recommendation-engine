import { foldIn } from "./foldin";
import { argsortDesc } from "./linalg";
import type { Candidates, EngineData } from "./types";

const SOURCES = ["als", "knn", "content", "popgenre"] as const;

function ranksOf(score: Float64Array): Float64Array {
  const order = argsortDesc(score);
  const r = new Float64Array(score.length);
  for (let pos = 0; pos < order.length; pos++) r[order[pos]] = pos;
  for (let i = 0; i < r.length; i++) if (!Number.isFinite(score[i])) r[i] = 1e9;
  return r;
}

export function retrieve(data: EngineData, picks: number[]): Candidates {
  const { n, f, d, V, z, G, lc, genres } = data;
  const g = genres.length;
  const seen = new Uint8Array(n);
  for (const p of picks) seen[p] = 1;
  const u = foldIn(data, picks);

  const als = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    const o = i * f;
    for (let k = 0; k < f; k++) s += V[o + k] * u[k];
    als[i] = s;
  }
  const knn = new Float64Array(n);
  for (const p of picks) {
    const ids = data.nbrIds[p];
    const sims = data.nbrSims[p];
    for (let t = 0; t < ids.length; t++) knn[ids[t]] += sims[t];
  }
  const prof = new Float64Array(d);
  for (const p of picks) for (let k = 0; k < d; k++) prof[k] += z[p * d + k];
  let norm = 0;
  for (let k = 0; k < d; k++) {
    prof[k] /= picks.length;
    norm += prof[k] * prof[k];
  }
  norm = Math.max(Math.sqrt(norm), 1e-9);
  for (let k = 0; k < d; k++) prof[k] /= norm;
  const content = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let k = 0; k < d; k++) s += z[i * d + k] * prof[k];
    content[i] = s;
  }
  const share = new Float64Array(g);
  let total = 0;
  for (const p of picks) {
    for (let k = 0; k < g; k++) {
      share[k] += G[p * g + k];
      total += G[p * g + k];
    }
  }
  total = Math.max(total, 1);
  for (let k = 0; k < g; k++) share[k] /= total;
  const top3 = argsortDesc(share).slice(0, 3);
  const popgenre = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let inGenre = false;
    for (const k of top3) if (G[i * g + k] > 0) inGenre = true;
    popgenre[i] = inGenre ? lc[i] : -Infinity;
  }

  const scores = { als, knn, content, popgenre };
  const ranks = {} as Candidates["ranks"];
  const prio = new Float64Array(n).fill(Infinity);
  for (const name of SOURCES) {
    const s = scores[name];
    for (let i = 0; i < n; i++) if (seen[i]) s[i] = -Infinity;
    const r = ranksOf(s);
    ranks[name] = r;
    const size = data.cfg.sizes[name];
    for (let i = 0; i < n; i++) prio[i] = Math.min(prio[i], r[i] / size);
  }
  for (let i = 0; i < n; i++) if (seen[i]) prio[i] = Infinity;
  const order = Array.from({ length: n }, (_, i) => i)
    .sort((a, b) => (prio[a] === prio[b] ? a - b : prio[a] < prio[b] ? -1 : 1))
    .slice(0, data.cfg.max_total);
  const cand = Int32Array.from(order.filter((i) => prio[i] < 1));
  return { u, seen, share, scores, ranks, cand };
}
