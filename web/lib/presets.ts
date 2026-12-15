/** Well-known, genre-diverse titles offered on the start screen (resolved against the catalogue at runtime). */
export const PRESETS: [string, number][] = [
  ["The Godfather", 1972], ["Pulp Fiction", 1994], ["The Shawshank Redemption", 1994], ["Blade Runner", 1982],
  ["Alien", 1979], ["The Matrix", 1999], ["Toy Story", 1995], ["Spirited Away", 2001], ["Amélie", 2001],
  ["Casablanca", 1942], ["Psycho", 1960], ["The Shining", 1980], ["Fargo", 1996], ["Heat", 1995],
  ["Seven Samurai", 1954], ["Monty Python and the Holy Grail", 1975], ["Groundhog Day", 1993],
  ["Princess Bride, The", 1987], ["Back to the Future", 1985], ["Jurassic Park", 1993], ["Inception", 2010],
  ["The Dark Knight", 2008], ["Forrest Gump", 1994], ["Goodfellas", 1990], ["Schindler's List", 1993],
  ["Eternal Sunshine of the Spotless Mind", 2004], ["Lord of the Rings: The Fellowship of the Ring, The", 2001],
  ["Star Wars: Episode IV - A New Hope", 1977], ["Titanic", 1997], ["WALL·E", 2008], ["Gladiator", 2000],
  ["Fight Club", 1999], ["Silence of the Lambs, The", 1991], ["Apocalypse Now", 1979], ["Raiders of the Lost Ark", 1981],
];

const norm = (s: string) =>
  s.toLowerCase().replace(/^(the|a|an) /, "").replace(/, (the|a|an)$/, "").replace(/[^a-z0-9]/g, "");

export function resolvePresets(catalogue: { title: string; year: number | null; lc: number; genres: string[] }[], n = 30): number[] {
  const byKey = new Map<string, number>();
  catalogue.forEach((c, i) => byKey.set(`${norm(c.title)}|${c.year}`, i));
  const out: number[] = [];
  for (const [t, y] of PRESETS) {
    const i = byKey.get(`${norm(t)}|${y}`);
    if (i !== undefined && !out.includes(i)) out.push(i);
  }
  // top up with the most-rated movies of genres not yet represented, so the grid stays diverse
  const seen = new Set(out.flatMap((i) => catalogue[i].genres));
  for (let i = 0; i < catalogue.length && out.length < n; i++) {
    if (out.includes(i)) continue;
    if (catalogue[i].genres.some((g) => !seen.has(g)) || out.length < Math.min(n, 12)) {
      out.push(i);
      catalogue[i].genres.forEach((g) => seen.add(g));
    }
  }
  for (let i = 0; out.length < n && i < catalogue.length; i++) if (!out.includes(i)) out.push(i);
  return out.slice(0, n);
}
