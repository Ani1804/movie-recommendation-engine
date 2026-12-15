import type { RankerDump, TreeNodeT } from "@/lib/schemas";

const K_ZERO = 1e-35;

function walk(node: TreeNodeT, x: ArrayLike<number>, o: number): number {
  let cur = node;
  while (!("leaf_value" in cur)) {
    let v = x[o + cur.split_feature];
    let left: boolean;
    if (cur.decision_type === "==") {
      const cats = String(cur.threshold).split("||").map(Number);
      left = Number.isNaN(v) ? false : cats.includes(Math.trunc(v));
    } else {
      if (Number.isNaN(v) && cur.missing_type !== "NaN") v = 0;
      const missing =
        (cur.missing_type === "Zero" && Math.abs(v) <= K_ZERO) || (cur.missing_type === "NaN" && Number.isNaN(v));
      left = missing ? cur.default_left : v <= Number(cur.threshold);
    }
    cur = left ? cur.left_child : cur.right_child;
  }
  return cur.leaf_value;
}

/** Raw LightGBM score (sum of leaf values) for each row of X (row-major, `nf` columns). */
export function predict(model: RankerDump, X: ArrayLike<number>, nf: number): Float64Array {
  const rows = X.length / nf;
  const out = new Float64Array(rows);
  for (let r = 0; r < rows; r++) {
    let s = 0;
    for (const t of model.tree_info) s += walk(t.tree_structure as TreeNodeT, X, r * nf);
    out[r] = s;
  }
  return out;
}
