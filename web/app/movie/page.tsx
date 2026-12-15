"use client";

import * as Tabs from "@radix-ui/react-tabs";
import { Suspense, useEffect, useState } from "react";
import { useSearchParams } from "next/navigation";
import Link from "next/link";
import { MovieCard } from "@/components/MovieCard";
import { useEngine } from "@/lib/useEngine";

interface Similar { knn: [number, number][]; content: [number, number][]; tags: [string, number][] }

function MovieInner() {
  const id = Number(useSearchParams().get("id"));
  const { catalogue, status, similar } = useEngine();
  const index = catalogue.findIndex((c) => c.id === id);
  const [sim, setSim] = useState<Similar | null>(null);
  useEffect(() => {
    if (status !== "ready" || index < 0) return;
    let live = true;
    similar(index).then((s) => live && setSim(s));
    return () => { live = false; };
  }, [status, index, similar]);

  if (catalogue.length === 0) return <p className="text-muted">Loading…</p>;
  if (index < 0) return (
    <p className="text-muted">That movie is not in the catalogue of the {catalogue.length.toLocaleString()} most-rated titles. <Link className="underline" href="/">Back to recommendations</Link></p>
  );
  const m = catalogue[index];
  const maxTag = sim ? Math.max(...sim.tags.map((t) => t[1]), 0.01) : 1;
  return (
    <div className="flex flex-col gap-12">
      <div className="grid gap-8 md:grid-cols-[260px_1fr]">
        <div className="max-w-[260px]"><MovieCard index={index} item={m} /></div>
        <div className="flex flex-col gap-5">
          <div>
            <p className="label mb-2">{m.genres.join(" · ")}</p>
            <h1 className="display text-[clamp(36px,6vw,72px)] font-semibold leading-[0.98]">{m.title}</h1>
            <p className="num mt-2 text-[16px] text-muted">{m.year ?? "Year unknown"}</p>
          </div>
          <dl className="grid max-w-[460px] grid-cols-3 gap-4 border-y border-line py-4 text-[14px]">
            <div><dt className="label">Mean rating</dt><dd className="num mt-1 text-[22px] display font-semibold">{m.mr.toFixed(1)}</dd></div>
            <div><dt className="label">Ratings</dt><dd className="num mt-1 text-[22px] display font-semibold">{m.count}</dd></div>
            <div><dt className="label">Tags</dt><dd className="mt-1 text-muted">{m.tags.slice(0, 3).join(", ") || "none"}</dd></div>
          </dl>
          <div>
            <h2 className="label mb-3">Tag profile</h2>
            {!sim ? <p className="text-muted">Loading profile…</p> : sim.tags.length === 0 ? <p className="text-muted">No tag data for this movie.</p> : (
              <ul className="flex max-w-[460px] flex-col gap-1.5">
                {sim.tags.slice(0, 8).map(([t, v]) => (
                  <li key={t} className="grid grid-cols-[130px_1fr] items-center gap-3 text-[13px]">
                    <span className="truncate text-muted">{t}</span>
                    <span className="h-[6px] rounded-full bg-[var(--line)]"><span className="block h-full rounded-full bg-accent" style={{ width: `${(v / maxTag) * 100}%` }} /></span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </div>
      <section>
        <Tabs.Root defaultValue="knn" className="flex flex-col gap-6">
          <div className="flex flex-wrap items-end justify-between gap-3 border-b border-line">
            <h2 className="display pb-2 text-[26px] font-semibold">Similar movies</h2>
            <Tabs.List aria-label="Similarity source" className="flex gap-1">
              {([["knn", "Watched together"], ["content", "Similar content"]] as const).map(([k, l]) => (
                <Tabs.Trigger key={k} value={k} className="-mb-px border-b-2 border-transparent px-3 py-2 text-[14px] text-muted data-[state=active]:border-[var(--accent)] data-[state=active]:text-fg">{l}</Tabs.Trigger>
              ))}
            </Tabs.List>
          </div>
          {(["knn", "content"] as const).map((k) => (
            <Tabs.Content key={k} value={k}>
              <ul className="grid grid-cols-3 gap-x-3 gap-y-5 sm:grid-cols-4 md:grid-cols-6">
                {(sim?.[k] ?? []).map(([i, s]) => (
                  <li key={i}><MovieCard index={i} item={catalogue[i]} compact note={`${(s * 100).toFixed(0)}% ${k === "knn" ? "co-liked" : "content match"}`} /></li>
                ))}
              </ul>
            </Tabs.Content>
          ))}
        </Tabs.Root>
      </section>
    </div>
  );
}

export default function MoviePage() {
  return <Suspense fallback={<p className="text-muted">Loading…</p>}><MovieInner /></Suspense>;
}
