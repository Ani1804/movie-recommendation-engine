"use client";

import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Catalogue, type CatalogueItem } from "@/lib/schemas";
import type { Recommendation } from "@/lib/engine/types";
import type { WorkerIn, WorkerOut } from "@/lib/engine/worker";

type Status = "loading" | "ready" | "error";
type Req = WorkerIn extends infer T ? (T extends { id: number } ? Omit<T, "id"> : never) : never;
type SimilarOut = Extract<WorkerOut, { type: "similar" }>;

interface Ctx {
  status: Status;
  error: string | null;
  catalogue: CatalogueItem[];
  genres: string[];
  recommend: (picks: number[], lambda: number, genres: string[], refine: boolean) => Promise<{ recs: Recommendation[]; ms: number }>;
  similar: (item: number) => Promise<SimilarOut>;
}

const EngineCtx = createContext<Ctx | null>(null);
export const useEngine = (): Ctx => {
  const c = useContext(EngineCtx);
  if (!c) throw new Error("EngineProvider missing");
  return c;
};

const BASE = "/data";

export function EngineProvider({ children }: { children: ReactNode }) {
  const [catalogue, setCatalogue] = useState<CatalogueItem[]>([]);
  const [status, setStatus] = useState<Status>("loading");
  const [error, setError] = useState<string | null>(null);
  const worker = useRef<Worker | null>(null);
  const pending = useRef(new Map<number, (m: WorkerOut) => void>());
  const seq = useRef(0);

  useEffect(() => {
    let dead = false;
    fetch(`${BASE}/catalogue.json`)
      .then((r) => r.json())
      .then((j) => !dead && setCatalogue(Catalogue.parse(j)))
      .catch((e) => !dead && (setStatus("error"), setError(String(e))));
    const w = new Worker(new URL("./engine/worker.ts", import.meta.url));
    worker.current = w;
    w.onmessage = (e: MessageEvent<WorkerOut>) => {
      const m = e.data;
      if (m.type === "ready") setStatus("ready");
      else if (m.type === "error") {
        setStatus("error");
        setError(m.message);
      } else pending.current.get(m.id)?.(m);
    };
    w.postMessage({ type: "init", base: BASE } satisfies WorkerIn);
    return () => {
      dead = true;
      w.terminate();
    };
  }, []);

  const call = useCallback(<T extends WorkerOut>(msg: Req): Promise<T> => {
    const id = ++seq.current;
    return new Promise((resolve) => {
      pending.current.set(id, (m) => {
        pending.current.delete(id);
        resolve(m as T);
      });
      worker.current?.postMessage({ ...msg, id } as WorkerIn);
    });
  }, []);

  const value = useMemo<Ctx>(
    () => ({
      status,
      error,
      catalogue,
      genres: Array.from(new Set(catalogue.flatMap((c) => c.genres))).sort(),
      recommend: async (picks, lambda, genres, refine) => {
        const m = await call<Extract<WorkerOut, { type: "recs" }>>({ type: refine ? "refine" : "score", picks, lambda, genres });
        return { recs: m.recs, ms: m.ms };
      },
      similar: (item) => call<SimilarOut>({ type: "similar", item }),
    }),
    [status, error, catalogue, call],
  );
  return <EngineCtx.Provider value={value}>{children}</EngineCtx.Provider>;
}
