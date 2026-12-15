import { readFileSync } from "node:fs";
import path from "node:path";
import { buildEngineData } from "./load";
import type { EngineData } from "./types";

const DIR = path.join(process.cwd(), "public", "data");

export const readJson = (name: string): unknown => JSON.parse(readFileSync(path.join(DIR, name), "utf8"));
const readBin = (name: string): ArrayBuffer => {
  const b = readFileSync(path.join(DIR, name));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
};

/** Test/build-time loader reading public/data from disk. */
export function loadEngineDataFromDisk(): EngineData {
  return buildEngineData({
    catalogue: readJson("catalogue.json"),
    factorsMeta: readJson("item_factors.meta.json"),
    factors: readBin("item_factors.bin"),
    neighbors: readJson("neighbors.json"),
    pca: readBin("genome_pca.bin"),
    tags: readJson("genome_tags.json"),
    ranker: readJson("ranker.json"),
    rankerFeatures: readJson("ranker_features.json"),
    mmr: readJson("mmr.json"),
  });
}
