import { median } from "./linalg";
import type { Candidates, EngineData } from "./types";

/** Feature matrix (row-major, candidates x features) in the exact column order of ranker_features.json. */
export function buildFeatures(data: EngineData, picks: number[], c: Candidates): Float64Array {
  const { cfg, G, z, d, lc, mr, year, genres } = data;
  const g = genres.length;
  const nf = cfg.features.length;
  const m = c.cand.length;
  const X = new Float64Array(m * nf);
  let ent = 0;
  for (const s of c.share) if (s > 0) ent -= s * Math.log(s);
  const meanLc = picks.reduce((a, p) => a + lc[p], 0) / picks.length;
  const medYear = median(picks.map((p) => year[p]));
  for (let r = 0; r < m; r++) {
    const i = c.cand[r];
    const row: number[] = [];
    const flag = (name: "als" | "knn" | "content" | "popgenre") => (c.ranks[name][i] < cfg.sizes[name] ? 1 : 0);
    for (const name of ["als", "knn", "content"] as const) {
      row.push(c.scores[name][i], Math.log1p(Math.min(c.ranks[name][i], 1e6)));
    }
    const pg = c.scores.popgenre[i];
    row.push(Number.isFinite(pg) ? pg : 0, flag("popgenre"), flag("als"), flag("knn"), flag("content"));
    row.push(flag("als") + flag("knn") + flag("content") + flag("popgenre"));
    row.push(lc[i], mr[i], year[i]);
    for (let k = 0; k < g; k++) row.push(G[i * g + k]);
    row.push(picks.length, ent, meanLc, medYear);
    let aff = 0;
    let gc = 0;
    for (let k = 0; k < g; k++) {
      aff += G[i * g + k] * c.share[k];
      gc += G[i * g + k];
    }
    let mx = -Infinity;
    let sum = 0;
    for (const p of picks) {
      let s = 0;
      for (let k = 0; k < d; k++) s += z[i * d + k] * z[p * d + k];
      mx = Math.max(mx, s);
      sum += s;
    }
    row.push(aff / Math.max(gc, 1), Math.abs(year[i] - medYear), mx, sum / picks.length);
    X.set(row, r * nf);
  }
  return X;
}
