/// <reference lib="webworker" />
import { argsortDesc } from "./linalg";
import { loadEngineData } from "./load";
import { finish, score, type Scored } from "./pipeline";
import type { EngineData, Recommendation } from "./types";

export type WorkerIn =
  | { type: "init"; base: string }
  | { type: "score"; id: number; picks: number[]; lambda: number; genres: string[] }
  | { type: "refine"; id: number; picks: number[]; lambda: number; genres: string[] }
  | { type: "similar"; id: number; item: number };

export type WorkerOut =
  | { type: "ready" }
  | { type: "error"; message: string }
  | { type: "recs"; id: number; recs: Recommendation[]; ms: number }
  | { type: "similar"; id: number; knn: [number, number][]; content: [number, number][]; tags: [string, number][] };

let data: EngineData | null = null;
let cache: { key: string; scored: Scored } | null = null;
const ctx = self as unknown as DedicatedWorkerGlobalScope;
const post = (m: WorkerOut) => ctx.postMessage(m);

ctx.onmessage = async (e: MessageEvent<WorkerIn>) => {
  const m = e.data;
  try {
    if (m.type === "init") {
      data = await loadEngineData(m.base);
      post({ type: "ready" });
      return;
    }
    if (!data) throw new Error("engine not ready");
    if (m.type === "score" || m.type === "refine") {
      const t0 = performance.now();
      const key = m.picks.join(",");
      if (m.type === "score" || !cache || cache.key !== key) cache = { key, scored: score(data, m.picks) };
      const recs = finish(data, m.picks, cache.scored, { lambda: m.lambda, genres: m.genres });
      post({ type: "recs", id: m.id, recs, ms: performance.now() - t0 });
    } else if (m.type === "similar") {
      const { n, d, z, nbrIds, nbrSims, tagLists, tagNames } = data;
      const knn: [number, number][] = Array.from(nbrIds[m.item]).map((id, t) => [id, nbrSims[m.item][t]]);
      const sims = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let k = 0; k < d; k++) s += z[i * d + k] * z[m.item * d + k];
        sims[i] = i === m.item ? -Infinity : s;
      }
      const content = Array.from(argsortDesc(sims).slice(0, 12)).map((i) => [i, sims[i]] as [number, number]);
      const tags = tagLists[m.item].map(([t, v]) => [tagNames[t], v] as [string, number]);
      post({ type: "similar", id: m.id, knn: knn.slice(0, 12), content, tags });
    }
  } catch (err) {
    post({ type: "error", message: err instanceof Error ? err.message : String(err) });
  }
};
