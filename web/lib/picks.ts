"use client";

import { useCallback, useEffect, useState } from "react";

const KEY = "recs.picks.v1";

function read(): number[] {
  try {
    const raw = window.localStorage.getItem(KEY);
    const v = raw ? JSON.parse(raw) : [];
    return Array.isArray(v) ? v.filter((x) => Number.isInteger(x)) : [];
  } catch {
    return [];
  }
}

/** Picked catalogue indices, persisted in localStorage (every access guarded). */
export function usePicks(max: number, catalogueSize: number) {
  const [picks, setPicks] = useState<number[]>([]);
  const [hydrated, setHydrated] = useState(false);
  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- hydrate from localStorage after mount (SSR-safe)
    setPicks(read());
    setHydrated(true);
  }, []);
  useEffect(() => {
    if (!hydrated) return;
    try {
      window.localStorage.setItem(KEY, JSON.stringify(picks));
    } catch {
      /* storage unavailable: picks stay in memory */
    }
  }, [picks, hydrated]);
  const valid = picks.filter((p) => p < catalogueSize || catalogueSize === 0);
  const toggle = useCallback(
    (i: number) => setPicks((p) => (p.includes(i) ? p.filter((x) => x !== i) : p.length >= max ? p : [...p, i])),
    [max],
  );
  return { picks: valid, toggle, clear: () => setPicks([]), hydrated, set: setPicks };
}
