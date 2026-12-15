import { choleskySolve } from "./linalg";
import type { EngineData } from "./types";

/** Implicit-ALS user update with fixed item factors: (YtY + (a-1) Y'Y + reg I) x = a * sum(y). */
export function foldIn(data: EngineData, picks: number[]): Float64Array {
  const { f, V, YtY, alpha, reg } = data;
  const A = new Float64Array(f * f);
  for (let i = 0; i < f * f; i++) A[i] = YtY[i];
  for (let i = 0; i < f; i++) A[i * f + i] += reg;
  const b = new Float64Array(f);
  for (const p of picks) {
    const o = p * f;
    for (let i = 0; i < f; i++) {
      b[i] += V[o + i];
      for (let j = 0; j < f; j++) A[i * f + j] += (alpha - 1) * V[o + i] * V[o + j];
    }
  }
  for (let i = 0; i < f; i++) b[i] *= alpha;
  return choleskySolve(A, b, f);
}
