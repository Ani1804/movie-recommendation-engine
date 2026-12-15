/** Deterministic, muted colour field per movie: hue from the lead genre, accent block from the second. */
const HUES: Record<string, number> = {
  Action: 18, Adventure: 36, Animation: 150, Children: 165, Comedy: 48, Crime: 5, Documentary: 100,
  Drama: 28, Fantasy: 330, "Film-Noir": 220, Horror: 355, IMAX: 200, Musical: 300, Mystery: 250,
  Romance: 345, "Sci-Fi": 185, Thriller: 12, War: 75, Western: 40,
};

function hash(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return (h >>> 0) / 4294967295;
}

export function cardPalette(genres: string[], id: number) {
  const lead = HUES[genres[0]] ?? hash(String(id)) * 360;
  const second = genres[1] ? (HUES[genres[1]] ?? lead + 40) : lead + 24;
  const jitter = (hash(`j${id}`) - 0.5) * 14;
  return {
    base: `oklch(0.34 0.055 ${lead + jitter})`,
    block: `oklch(0.46 0.085 ${second})`,
    ink: "oklch(0.95 0.015 85)",
    angle: Math.round(hash(`a${id}`) * 3) * 90,
    split: 38 + Math.round(hash(`s${id}`) * 26),
  };
}
