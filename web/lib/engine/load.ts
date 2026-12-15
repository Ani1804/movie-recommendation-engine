import {
  Catalogue,
  FactorsMeta,
  GenomeTags,
  Mmr,
  Neighbors,
  RankerDump,
  RankerFeatures,
} from "@/lib/schemas";
import type { EngineData } from "./types";

export interface RawFiles {
  catalogue: unknown;
  factorsMeta: unknown;
  factors: ArrayBuffer;
  neighbors: unknown;
  pca: ArrayBuffer;
  tags: unknown;
  ranker: unknown;
  rankerFeatures: unknown;
  mmr: unknown;
}

/** Validate every data file with zod and assemble the typed arrays the engine works on. */
export function buildEngineData(raw: RawFiles): EngineData {
  const catalogue = Catalogue.parse(raw.catalogue);
  const meta = FactorsMeta.parse(raw.factorsMeta);
  const nb = Neighbors.parse(raw.neighbors);
  const tg = GenomeTags.parse(raw.tags);
  const cfg = RankerFeatures.parse(raw.rankerFeatures);
  const ranker = RankerDump.parse(raw.ranker);
  const mmr = Mmr.parse(raw.mmr);
  const n = catalogue.length;
  const f = meta.factors;
  const V = new Float32Array(raw.factors);
  const z = new Float32Array(raw.pca);
  if (meta.items !== n || V.length !== n * f) throw new Error("item factors do not match the catalogue");
  if (z.length !== n * tg.dims) throw new Error("content vectors do not match the catalogue");
  const g = cfg.genres.length;
  const G = new Uint8Array(n * g);
  const year = new Float64Array(n);
  catalogue.forEach((c, i) => {
    for (const name of c.genres) {
      const k = cfg.genres.indexOf(name);
      if (k >= 0) G[i * g + k] = 1;
    }
    year[i] = c.year ?? cfg.year_fill;
  });
  const YtY = new Float64Array(f * f);
  meta.YtY.forEach((row, i) => row.forEach((v, j) => (YtY[i * f + j] = v)));
  return {
    n,
    f,
    catalogue,
    V,
    YtY,
    alpha: meta.alpha,
    reg: meta.regularization,
    nbrIds: nb.ids.map((r) => Int32Array.from(r)),
    nbrSims: nb.sims.map((r) => Float64Array.from(r)),
    z,
    d: tg.dims,
    G,
    genres: cfg.genres,
    year,
    lc: Float64Array.from(catalogue.map((c) => c.lc)),
    mr: Float64Array.from(catalogue.map((c) => c.mr)),
    tagNames: tg.names,
    tagLists: tg.items,
    tagItems: tg.items.map((l) => new Map(l)),
    ranker,
    cfg,
    lambda: mmr.lambda,
  };
}

const FILES = {
  catalogue: "catalogue.json",
  factorsMeta: "item_factors.meta.json",
  neighbors: "neighbors.json",
  tags: "genome_tags.json",
  ranker: "ranker.json",
  rankerFeatures: "ranker_features.json",
  mmr: "mmr.json",
} as const;

/** Browser loader: fetch the static files from `base` (default /data). */
export async function loadEngineData(base = "/data"): Promise<EngineData> {
  const get = async (name: string) => {
    const r = await fetch(`${base}/${name}`);
    if (!r.ok) throw new Error(`failed to load ${name}`);
    return r;
  };
  const entries = await Promise.all(
    Object.entries(FILES).map(async ([k, name]) => [k, await (await get(name)).json()] as const),
  );
  const [factors, pca] = await Promise.all([
    get("item_factors.bin").then((r) => r.arrayBuffer()),
    get("genome_pca.bin").then((r) => r.arrayBuffer()),
  ]);
  return buildEngineData({ ...(Object.fromEntries(entries) as Omit<RawFiles, "factors" | "pca">), factors, pca });
}
