"use client";

import * as Slider from "@radix-ui/react-slider";
import { useEffect, useMemo, useRef, useState } from "react";
import { MovieCard } from "@/components/MovieCard";
import { SearchPalette } from "@/components/SearchPalette";
import { usePicks } from "@/lib/picks";
import { resolvePresets } from "@/lib/presets";
import { useEngine } from "@/lib/useEngine";
import type { Recommendation } from "@/lib/engine/types";

const MAX = 10;
const TARGET = 5;

export default function Home() {
  const { catalogue, status, error, recommend, genres } = useEngine();
  const { picks, toggle, clear, hydrated } = usePicks(MAX, catalogue.length);
  const [diversity, setDiversity] = useState<number | null>(null);
  const [genreFilter, setGenreFilter] = useState<string[]>([]);
  const [recs, setRecs] = useState<Recommendation[]>([]);
  const [ms, setMs] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const lastKey = useRef("");
  const req = useRef(0);
  const presets = useMemo(() => resolvePresets(catalogue), [catalogue]);
  const topGenres = useMemo(() => {
    const c = new Map<string, number>();
    catalogue.forEach((m) => m.genres.forEach((g) => c.set(g, (c.get(g) ?? 0) + 1)));
    return genres.sort((a, b) => (c.get(b) ?? 0) - (c.get(a) ?? 0)).slice(0, 12);
  }, [catalogue, genres]);
  const defaultLambda = 0.8;
  const lambda = diversity === null ? defaultLambda : 1 - diversity;

  useEffect(() => {
    if (status !== "ready" || !hydrated || picks.length === 0) return;
    const key = picks.join(",");
    const refine = key === lastKey.current;
    lastKey.current = key;
    const id = ++req.current;
    const t = setTimeout(() => {
      setBusy(true);
      recommend(picks, lambda, genreFilter, refine).then((r) => {
        if (id !== req.current) return;
        setRecs(r.recs);
        setMs(r.ms);
        setBusy(false);
      });
    }, refine ? 40 : 0);
    return () => clearTimeout(t);
  }, [picks, lambda, genreFilter, status, hydrated, recommend]);

  const shown = picks.length ? recs : [];
  const remaining = Math.max(TARGET - picks.length, 0);
  return (
    <div className="flex flex-col gap-10">
      <section className="flex flex-col gap-5">
        <div>
          <p className="label mb-3">Recommendations that never leave your device</p>
          <h1 className="display max-w-[16ch] text-[clamp(40px,7vw,84px)] font-semibold leading-[0.95]">
            Pick {TARGET === 5 ? "five" : TARGET} movies you love.
          </h1>
          <p className="mt-4 max-w-[58ch] text-[17px] text-muted">
            A ranking model trained on 25 million MovieLens ratings runs in your browser and updates after every pick.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <SearchPalette catalogue={catalogue} picks={picks} onPick={toggle} disabled={picks.length >= MAX} />
          {picks.length > 0 && (
            <button type="button" onClick={clear} className="rounded-sm px-3 py-3 text-[14px] text-muted underline underline-offset-4 hover:text-fg">
              Start over
            </button>
          )}
        </div>
        <div role="group" aria-label="Your picks" aria-live="polite" className="flex min-h-[40px] flex-wrap items-center gap-2">
          {picks.map((i) => (
            <button
              key={i}
              type="button"
              onClick={() => toggle(i)}
              aria-label={`Remove ${catalogue[i]?.title}`}
              className="group flex items-center gap-2 rounded-full border px-3 py-1.5 text-[14px] hover:border-[var(--accent)]"
              style={{ borderColor: "var(--line-strong)", background: "var(--bg-raised)" }}
            >
              {catalogue[i]?.title}
              <span aria-hidden className="text-faint group-hover:text-accent">×</span>
            </button>
          ))}
          <span className="num text-[13px] text-faint">
            {picks.length === 0 ? "No picks yet" : remaining > 0 ? `${remaining} more for sharper results` : `${picks.length} of up to ${MAX} picked`}
          </span>
        </div>
        {status === "error" && (
          <p role="alert" className="rounded-sm border border-line p-3 text-[14px]">
            The recommendation engine could not load: {error}. Reload the page to try again.
          </p>
        )}
      </section>

      {picks.length > 0 && (
        <section aria-label="Your recommendations" className="flex flex-col gap-5">
          <div className="flex flex-wrap items-end justify-between gap-x-8 gap-y-4 border-b border-line pb-4">
            <div className="flex flex-col gap-2">
              <label htmlFor="diversity" className="label">Diversity</label>
              <div className="flex items-center gap-3">
                <span className="text-[12px] text-faint">Similar</span>
                <Slider.Root
                  id="diversity"
                  className="relative flex h-5 w-[220px] touch-none select-none items-center"
                  min={0} max={1} step={0.05}
                  value={[diversity ?? 1 - defaultLambda]}
                  onValueChange={([v]) => setDiversity(v)}
                  aria-label="Diversity"
                >
                  <Slider.Track className="relative h-[3px] grow rounded-full bg-[var(--line-strong)]">
                    <Slider.Range className="absolute h-full rounded-full bg-accent" />
                  </Slider.Track>
                  <Slider.Thumb className="block h-4 w-4 rounded-full bg-accent shadow" aria-label="Diversity" />
                </Slider.Root>
                <span className="text-[12px] text-faint">Varied</span>
              </div>
            </div>
            <div className="flex min-w-0 flex-1 flex-wrap items-center gap-1.5" role="group" aria-label="Genre filters">
              {topGenres.map((g) => {
                const on = genreFilter.includes(g);
                return (
                  <button
                    key={g}
                    type="button"
                    aria-pressed={on}
                    onClick={() => setGenreFilter((f) => (on ? f.filter((x) => x !== g) : [...f, g]))}
                    className={`rounded-full border px-3 py-1 text-[13px] ${on ? "border-transparent bg-accent text-[var(--accent-ink)]" : "text-muted hover:text-fg"}`}
                    style={on ? undefined : { borderColor: "var(--line)" }}
                  >
                    {g}
                  </button>
                );
              })}
            </div>
            <p className="num text-[12px] text-faint">{busy ? "Updating" : ms !== null ? `${shown.length} results in ${Math.round(ms)} ms` : ""}</p>
          </div>
          {shown.length === 0 && !busy ? (
            <p className="py-10 text-muted">No candidates match those genres. Remove a filter to see more.</p>
          ) : (
            <ol className="grid grid-cols-2 gap-x-4 gap-y-7 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5">
              {shown.map((r, k) => (
                <li key={r.item} className={busy ? "opacity-70 transition-opacity" : ""}>
                  <MovieCard
                    index={r.item}
                    item={catalogue[r.item]}
                    rank={k + 1}
                    onPick={toggle}
                    picked={picks.includes(r.item)}
                    note={`Because you liked ${catalogue[r.because]?.title}${r.tags.length ? ` · ${r.tags.join(", ")}` : ""}`}
                  />
                </li>
              ))}
            </ol>
          )}
        </section>
      )}

      <section aria-label="Start from a popular movie" className="flex flex-col gap-4">
        <div className="flex items-baseline justify-between">
          <h2 className="display text-[26px] font-semibold">{picks.length === 0 ? "Or start from a familiar one" : "Add more movies"}</h2>
          <span className="text-[13px] text-faint">Tap a card to pick</span>
        </div>
        <ul className="grid grid-cols-3 gap-x-3 gap-y-5 sm:grid-cols-4 md:grid-cols-5 lg:grid-cols-6 xl:grid-cols-8">
          {status === "loading" && catalogue.length === 0
            ? Array.from({ length: 16 }, (_, k) => <li key={k} className="aspect-[2/3] animate-pulse rounded-[3px] bg-raised" />)
            : presets.map((i) => (
                <li key={i}>
                  <MovieCard index={i} item={catalogue[i]} compact onPick={toggle} picked={picks.includes(i)} />
                </li>
              ))}
        </ul>
      </section>
    </div>
  );
}
