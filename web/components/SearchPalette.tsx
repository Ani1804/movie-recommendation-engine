"use client";

import * as Dialog from "@radix-ui/react-dialog";
import { Command } from "cmdk";
import { useEffect, useMemo, useState } from "react";
import type { CatalogueItem } from "@/lib/schemas";

interface Props {
  catalogue: CatalogueItem[];
  picks: number[];
  onPick: (i: number) => void;
  disabled: boolean;
}

export function SearchPalette({ catalogue, picks, onPick, disabled }: Props) {
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");
  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setOpen((o) => !o);
      }
    };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, []);
  const results = useMemo(() => {
    const s = q.trim().toLowerCase();
    if (!s) return catalogue.slice(0, 8).map((c, i) => [c, i] as const);
    const out: (readonly [CatalogueItem, number])[] = [];
    for (let i = 0; i < catalogue.length && out.length < 12; i++) if (catalogue[i].title.toLowerCase().includes(s)) out.push([catalogue[i], i]);
    return out;
  }, [q, catalogue]);
  return (
    <Dialog.Root open={open} onOpenChange={setOpen}>
      <Dialog.Trigger asChild>
        <button
          type="button"
          className="flex w-full max-w-[520px] items-center justify-between gap-3 rounded-sm border border-line-strong bg-raised px-4 py-3 text-left text-[15px] text-muted hover:text-fg"
          style={{ borderColor: "var(--line-strong)" }}
        >
          <span>Search {catalogue.length ? catalogue.length.toLocaleString() : ""} movies</span>
          <kbd className="rounded-sm border border-line px-1.5 py-0.5 text-[11px] text-faint">⌘K</kbd>
        </button>
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-black/60" />
        <Dialog.Content
          aria-describedby={undefined}
          className="fixed left-1/2 top-[12vh] z-50 w-[min(560px,calc(100vw-32px))] -translate-x-1/2 overflow-hidden rounded-sm border bg-raised shadow-2xl"
          style={{ borderColor: "var(--line-strong)" }}
        >
          <Dialog.Title className="sr-only">Search movies</Dialog.Title>
          <Command shouldFilter={false} label="Search movies">
            <Command.Input
              value={q}
              onValueChange={setQ}
              placeholder="Type a title"
              className="w-full border-b border-line bg-transparent px-4 py-3.5 text-[16px] outline-none placeholder:text-faint"
            />
            <Command.List className="max-h-[50vh] overflow-y-auto p-1.5">
              <Command.Empty className="px-3 py-6 text-center text-muted">No movie with that title in the catalogue.</Command.Empty>
              {results.map(([c, i]) => (
                <Command.Item
                  key={c.id}
                  value={String(c.id)}
                  disabled={disabled && !picks.includes(i)}
                  onSelect={() => onPick(i)}
                  className="flex cursor-pointer items-center justify-between gap-3 rounded-sm px-3 py-2.5 data-[selected=true]:bg-[var(--accent-soft)] data-[disabled=true]:opacity-40"
                >
                  <span className="min-w-0 truncate">
                    {c.title} <span className="num text-faint">{c.year ?? ""}</span>
                  </span>
                  <span className="shrink-0 text-[12px] text-faint">{picks.includes(i) ? "Picked" : c.genres.slice(0, 2).join(", ")}</span>
                </Command.Item>
              ))}
            </Command.List>
          </Command>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
