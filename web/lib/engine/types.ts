import type { CatalogueItem, RankerDump, RankerFeatures } from "@/lib/schemas";

export interface EngineData {
  n: number;
  f: number;
  catalogue: CatalogueItem[];
  V: Float32Array; // n x f item factors
  YtY: Float64Array; // f x f
  alpha: number;
  reg: number;
  nbrIds: Int32Array[]; // per item neighbour catalogue indices
  nbrSims: Float64Array[];
  z: Float32Array; // n x d unit content vectors
  d: number;
  G: Uint8Array; // n x g genre multi-hot
  genres: string[];
  year: Float64Array; // missing filled
  lc: Float64Array;
  mr: Float64Array;
  tagNames: string[];
  tagItems: Map<number, number>[]; // per item tag -> distinctiveness
  tagLists: [number, number][][];
  ranker: RankerDump;
  cfg: RankerFeatures;
  lambda: number;
}

export interface Candidates {
  u: Float64Array;
  seen: Uint8Array;
  share: Float64Array;
  scores: Record<"als" | "knn" | "content" | "popgenre", Float64Array>;
  ranks: Record<"als" | "knn" | "content" | "popgenre", Float64Array>;
  cand: Int32Array;
}

export interface Recommendation {
  item: number;
  score: number;
  because: number;
  tags: string[];
}
