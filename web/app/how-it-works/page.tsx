import type { Metadata } from "next";

export const metadata: Metadata = { title: "How it works" };

const SRC = [
  ["ALS dot products", "top 200"],
  ["Item-kNN neighbours", "top 100"],
  ["Content similarity", "top 50"],
  ["Popular in your genres", "top 30"],
];

function Diagram() {
  return (
    <figure className="flex flex-col gap-3">
      <div className="overflow-x-auto rounded-sm border border-line p-4" style={{ background: "var(--bg-raised)" }}>
        <svg
          viewBox="0 0 1000 400"
          role="img"
          aria-label="Your picks become a taste vector by fold-in, four retrieval sources merge into at most 300 candidates, LambdaRank scores them, MMR diversifies, and the top 20 ship with explanations."
          className="mx-auto h-auto w-full min-w-[820px] max-w-[1000px] text-[var(--fg)]"
          fontFamily="var(--font-ui), system-ui, sans-serif"
          fontSize="13"
        >
          <defs>
            <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M0 0 L10 5 L0 10 z" fill="currentColor" />
            </marker>
          </defs>
          <g fill="none" stroke="currentColor" strokeWidth="1.4">
            {/* picks */}
            <rect x="8" y="170" width="110" height="60" rx="3" />
            <text x="63" y="196" textAnchor="middle" fill="currentColor" stroke="none" fontWeight="600">Your picks</text>
            <text x="63" y="214" textAnchor="middle" fill="currentColor" stroke="none" opacity="0.65" fontSize="12">1 to 10 movies</text>
            {/* fold-in */}
            <path d="M118 200 H160" markerEnd="url(#arr)" />
            <rect x="160" y="170" width="110" height="60" rx="3" />
            <text x="215" y="196" textAnchor="middle" fill="currentColor" stroke="none" fontWeight="600">Fold-in</text>
            <text x="215" y="214" textAnchor="middle" fill="currentColor" stroke="none" opacity="0.65" fontSize="12">64-d taste vector</text>
            {/* sources */}
            {SRC.map(([name, size], i) => {
              const y = 40 + i * 80;
              return (
                <g key={name}>
                  <path d={`M270 200 C 300 200, 300 ${y + 25}, 322 ${y + 25}`} markerEnd="url(#arr)" />
                  <rect x="324" y={y} width="190" height="50" rx="3" />
                  <text x="419" y={y + 22} textAnchor="middle" fill="currentColor" stroke="none" fontWeight="600">{name}</text>
                  <text x="419" y={y + 39} textAnchor="middle" fill="currentColor" stroke="none" opacity="0.65" fontSize="12">{size}</text>
                  <path d={`M514 ${y + 25} C 540 ${y + 25}, 540 200, 566 200`} markerEnd="url(#arr)" />
                </g>
              );
            })}
            {/* union */}
            <rect x="568" y="170" width="100" height="60" rx="3" />
            <text x="618" y="196" textAnchor="middle" fill="currentColor" stroke="none" fontWeight="600">Union</text>
            <text x="618" y="214" textAnchor="middle" fill="currentColor" stroke="none" opacity="0.65" fontSize="12">up to 300</text>
            {/* ranker (the learned stage) */}
            <path d="M668 200 H700" markerEnd="url(#arr)" />
            <rect x="702" y="164" width="116" height="72" rx="3" stroke="var(--accent)" strokeWidth="2.2" />
            <text x="760" y="194" textAnchor="middle" fill="currentColor" stroke="none" fontWeight="600">LambdaRank</text>
            <text x="760" y="212" textAnchor="middle" fill="currentColor" stroke="none" opacity="0.65" fontSize="12">LightGBM trees</text>
            {/* mmr */}
            <path d="M818 200 H842" markerEnd="url(#arr)" />
            <rect x="844" y="170" width="76" height="60" rx="3" />
            <text x="882" y="196" textAnchor="middle" fill="currentColor" stroke="none" fontWeight="600">MMR</text>
            <text x="882" y="214" textAnchor="middle" fill="currentColor" stroke="none" opacity="0.65" fontSize="12">λ slider</text>
            {/* output */}
            <path d="M920 200 H936" />
            <rect x="936" y="150" width="58" height="100" rx="3" />
            <text x="965" y="196" textAnchor="middle" fill="currentColor" stroke="none" fontWeight="600">Top</text>
            <text x="965" y="214" textAnchor="middle" fill="currentColor" stroke="none" fontWeight="600">20</text>
          </g>
          <g fill="currentColor" opacity="0.65" fontSize="11.5">
            <text x="270" y="388" textAnchor="start">picks → ALS user update, Cholesky solve</text>
            <text x="560" y="388" textAnchor="start">scores 300 rows × 46 features</text>
          </g>
        </svg>
      </div>
      <figcaption className="max-w-[72ch] text-[13.5px] text-muted">
        The whole path runs in a Web Worker in your browser, normally in well under 100 ms. Only the ranker (accent outline) was trained to order items; the other stages are fixed maths.
      </figcaption>
    </figure>
  );
}

const STAGES = [
  ["Fold-in", "Your picks are treated as a brand-new user in the trained ALS model. Holding every movie's learned factors fixed, one small least-squares solve turns your picks into a taste vector. No account, no history."],
  ["Retrieval", "Four cheap scorers each nominate movies: dot products against your taste vector, movies often liked alongside your picks, movies whose genome-tag profile matches them, and the most-rated movies in your top genres. Together they form a pool of at most 300."],
  ["LambdaRank", "A gradient-boosted tree model scores each candidate from signals such as the source scores and ranks, how popular and well rated the movie is, and how closely its genres, year and content match your picks. It was trained to put movies people went on to like at the top."],
  ["Diversity re-ranking", "Maximal marginal relevance picks the list one movie at a time, trading each movie's score against its similarity to movies already chosen. The Diversity slider is that trade-off."],
  ["Explanations", "For each recommendation, the closest of your picks in taste space is named, along with the most distinctive tags the two movies share."],
];

export default function HowItWorks() {
  return (
    <div className="flex flex-col gap-10">
      <header>
        <p className="label mb-3">System</p>
        <h1 className="display max-w-[20ch] text-[clamp(34px,5vw,60px)] font-semibold leading-[1]">From five picks to twenty recommendations.</h1>
      </header>
      <Diagram />
      <ol className="grid max-w-[900px] gap-8">
        {STAGES.map(([t, d]) => (
          <li key={t} className="grid gap-2 border-t border-line pt-4 md:grid-cols-[220px_1fr] md:gap-8">
            <h2 className="display text-[22px] font-semibold">{t}</h2>
            <p className="max-w-[62ch] text-muted">{d}</p>
          </li>
        ))}
      </ol>
    </div>
  );
}
