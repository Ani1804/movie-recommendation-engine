import type { EngineData } from "./types";

/** "Because you liked X" plus the strongest shared tags; mirrors recsys.webpipe.explain_one. */
export function explain(data: EngineData, picks: number[], item: number): { because: number; tags: string[] } {
  const { V, f } = data;
  const unit = (i: number): Float64Array => {
    const v = new Float64Array(f);
    let n = 0;
    for (let k = 0; k < f; k++) {
      v[k] = V[i * f + k];
      n += v[k] * v[k];
    }
    n = Math.max(Math.sqrt(n), 1e-9);
    for (let k = 0; k < f; k++) v[k] /= n;
    return v;
  };
  const target = unit(item);
  let best = picks[0];
  let bestSim = -Infinity;
  for (const p of picks) {
    const u = unit(p);
    let s = 0;
    for (let k = 0; k < f; k++) s += u[k] * target[k];
    if (s > bestSim) {
      bestSim = s;
      best = p;
    }
  }
  const shared: [number, number][] = [];
  const other = data.tagItems[item];
  for (const [tag, rel] of data.tagLists[best]) {
    const o = other.get(tag);
    if (o !== undefined && rel * o > 0) shared.push([tag, rel * o]);
  }
  shared.sort((a, b) => (a[1] === b[1] ? a[0] - b[0] : b[1] - a[1]));
  return { because: best, tags: shared.slice(0, data.cfg.n_tags).map(([t]) => data.tagNames[t]) };
}
