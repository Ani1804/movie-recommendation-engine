import { describe, expect, it } from "vitest";
import { ParityCases, MetricsSummary } from "@/lib/schemas";
import { choleskySolve } from "./linalg";
import { mmr } from "./rerank";
import { loadEngineDataFromDisk, readJson } from "./node";
import { retrieve } from "./retrieve";
import { foldIn } from "./foldin";
import { score, finish } from "./pipeline";
import { predict } from "./tree";
import type { RankerDump } from "@/lib/schemas";

const data = loadEngineDataFromDisk();
const cases = ParityCases.parse(readJson("parity_cases.json"));

describe("data files", () => {
  it("validate against the zod schemas", () => {
    expect(data.n).toBeGreaterThan(100);
    MetricsSummary.parse(readJson("metrics_summary.json"));
  });
});

describe("linear algebra", () => {
  it("cholesky solves an SPD system", () => {
    const A = Float64Array.from([4, 1, 1, 3]);
    const x = choleskySolve(A, Float64Array.from([1, 2]), 2);
    expect(4 * x[0] + x[1]).toBeCloseTo(1, 12);
    expect(x[0] + 3 * x[1]).toBeCloseTo(2, 12);
  });
  it("rejects a matrix that is not positive definite", () => {
    expect(() => choleskySolve(Float64Array.from([1, 2, 2, 1]), Float64Array.from([1, 1]), 2)).toThrow();
  });
});

describe("tree evaluator", () => {
  const model = {
    feature_names: ["a", "b"],
    tree_info: [
      {
        tree_index: 0,
        tree_structure: {
          split_feature: 0,
          threshold: 0.5,
          decision_type: "<=",
          default_left: true,
          missing_type: "None",
          left_child: { leaf_index: 0, leaf_value: -1 },
          right_child: {
            split_feature: 1,
            threshold: 2,
            decision_type: "<=",
            default_left: false,
            missing_type: "NaN",
            left_child: { leaf_index: 1, leaf_value: 0.25 },
            right_child: { leaf_index: 2, leaf_value: 3 },
          },
        },
      },
    ],
  } as unknown as RankerDump;
  it("uses <= splits, default_left and NaN handling", () => {
    const X = [0.5, 9, 0.6, 2, 0.6, 2.5, 0.9, NaN];
    expect(Array.from(predict(model, X, 2))).toEqual([-1, 0.25, 3, 3]);
  });
});

describe("mmr", () => {
  it("lambda 1 keeps relevance order and lower lambda skips near-duplicates", () => {
    const mini = { z: Float32Array.from([1, 0, 1, 0, 0, 1]), d: 2 } as never;
    expect(mmr(mini, [0, 1, 2], [1, 0.9, 0.5], 1, 3)).toEqual([0, 1, 2]);
    expect(mmr(mini, [0, 1, 2], [1, 0.9, 0.5], 0.5, 2)).toEqual([0, 2]);
  });
});

describe("parity with the Python reference", () => {
  it("fold-in vector, candidates, scores and top 20", () => {
    let foldMax = 0;
    let candSame = 0;
    let scoreMax = 0;
    let top10Same = 0;
    for (const c of cases) {
      const u = foldIn(data, c.picks);
      for (let k = 0; k < u.length; k++) foldMax = Math.max(foldMax, Math.abs(u[k] - c.foldin[k]));
      const cand = Array.from(retrieve(data, c.picks).cand);
      if (cand.length === c.candidates.length && cand.every((v, i) => v === c.candidates[i])) candSame++;
      const s = score(data, c.picks);
      const byItem = new Map(Array.from(s.cands.cand).map((it, i) => [it, s.scores[i]]));
      for (let i = 0; i < c.candidates.length; i++) {
        const v = byItem.get(c.candidates[i]);
        scoreMax = Math.max(scoreMax, v === undefined ? Infinity : Math.abs(v - c.scores[i]));
      }
      const rec = finish(data, c.picks, s, { lambda: data.lambda, k: 20 }).map((r) => r.item);
      if (rec.slice(0, 10).every((v, i) => v === c.top20[i])) top10Same++;
    }
    const n = cases.length;
    expect(foldMax).toBeLessThan(1e-4);
    expect(candSame / n).toBeGreaterThanOrEqual(0.99);
    expect(scoreMax).toBeLessThan(1e-5);
    expect(top10Same / n).toBeGreaterThanOrEqual(0.98);
  });
  it("explanations match", () => {
    let same = 0;
    for (const c of cases.slice(0, 100)) {
      const s = score(data, c.picks);
      const rec = finish(data, c.picks, s, { lambda: data.lambda, k: 20 });
      if (rec.every((r, i) => r.item === c.top20[i] && r.because === c.explanations[i].because)) same++;
    }
    expect(same / 100).toBeGreaterThanOrEqual(0.95);
  });
  it("runs in well under 150 ms per update", () => {
    const picks = cases[0].picks;
    score(data, picks);
    const t0 = performance.now();
    const reps = 20;
    for (let i = 0; i < reps; i++) finish(data, picks, score(data, picks), { lambda: data.lambda });
    expect((performance.now() - t0) / reps).toBeLessThan(150);
  });
});
