"use client";

import Link from "next/link";
import type { CatalogueItem } from "@/lib/schemas";
import { cardPalette } from "@/lib/cardColor";

interface Props {
  index: number;
  item: CatalogueItem;
  picked?: boolean;
  onPick?: (i: number) => void;
  note?: string;
  rank?: number;
  compact?: boolean;
}

/** Typographic poster: a deterministic colour field from the genres, title set large. */
export function MovieCard({ index, item, picked, onPick, note, rank, compact }: Props) {
  const p = cardPalette(item.genres, item.id);
  const shape =
    p.angle === 0 ? { top: 0, left: 0, width: "100%", height: `${p.split}%` }
    : p.angle === 90 ? { top: 0, right: 0, width: `${p.split}%`, height: "100%" }
    : p.angle === 180 ? { bottom: 0, left: 0, width: "100%", height: `${p.split}%` }
    : { top: 0, left: 0, width: `${p.split}%`, height: "100%" };
  return (
    <article className="rise group flex min-w-0 flex-col gap-2">
      <div
        className="relative aspect-[2/3] overflow-hidden rounded-[3px]"
        style={{ background: p.base, color: p.ink }}
      >
        <div aria-hidden className="absolute" style={{ ...shape, background: p.block, opacity: 0.55 }} />
        <div className="relative flex h-full flex-col justify-between p-3">
          <div className="flex items-start justify-between gap-2 text-[11px] font-medium uppercase tracking-[0.08em] opacity-80">
            <span className="num">{item.year ?? ""}</span>
            {rank !== undefined && <span className="num rounded-sm bg-black/30 px-1.5 py-0.5">{rank}</span>}
          </div>
          <div>
            <h3
              className="display font-semibold leading-[1.02]"
              style={{ fontSize: compact ? "clamp(15px,1.5vw,19px)" : "clamp(18px,2vw,26px)", overflowWrap: "anywhere" }}
            >
              <Link href={`/movie/?id=${item.id}`} className="after:absolute after:inset-0 hover:underline decoration-1 underline-offset-4">
                {item.title}
              </Link>
            </h3>
            <p className="mt-1.5 line-clamp-1 text-[11px] opacity-75">{item.genres.slice(0, 3).join(" · ")}</p>
            {!compact && item.tags.length > 0 && (
              <p className="mt-1 line-clamp-1 text-[10.5px] italic opacity-60">{item.tags.slice(0, 2).join(", ")}</p>
            )}
          </div>
        </div>
        {onPick && (
          <button
            type="button"
            onClick={() => onPick(index)}
            aria-pressed={picked}
            aria-label={picked ? `Remove ${item.title} from your picks` : `Pick ${item.title}`}
            className={`absolute bottom-2 right-2 z-10 rounded-sm px-2 py-1 text-[11px] font-semibold ${
              picked ? "bg-accent text-[var(--accent-ink)]" : "bg-black/45 text-white opacity-0 focus-visible:opacity-100 group-hover:opacity-100 max-sm:opacity-100"
            }`}
          >
            {picked ? "Picked" : "Pick"}
          </button>
        )}
      </div>
      {note && <p className="line-clamp-2 min-h-[2.6em] text-[12.5px] leading-snug text-muted">{note}</p>}
    </article>
  );
}
