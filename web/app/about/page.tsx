import type { Metadata } from "next";

export const metadata: Metadata = { title: "About" };

export default function About() {
  return (
    <article className="flex max-w-[68ch] flex-col gap-6 text-[16px] leading-[1.7]">
      <header>
        <p className="label mb-3">About</p>
        <h1 className="display text-[clamp(34px,5vw,60px)] font-semibold leading-[1]">A recommender you can inspect.</h1>
      </header>
      <p>Reel Match is a two-stage movie recommender. Candidate retrieval (implicit ALS, item-kNN on recent likes, genome-tag content similarity, popularity within your genres) feeds a LightGBM LambdaRank model, followed by diversity re-ranking and short explanations. All of it, including the ranking model, runs in your browser from a few static files.</p>
      <h2 className="display text-[26px] font-semibold">Data</h2>
      <p>The model was trained on MovieLens 25M: 25 million ratings from 162,541 users on 62,423 movies, released by GroupLens at the University of Minnesota for research use. The site ships movie facts (title, year, genres, tags), rounded count and rating buckets, and learned parameters. It never contains anyone&apos;s individual ratings.</p>
      <p className="border-l-2 pl-4 text-muted" style={{ borderColor: "var(--line-strong)" }}>
        F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. <em>ACM Transactions on Interactive Intelligent Systems</em> 5, 4, Article 19.
      </p>
      <h2 className="display text-[26px] font-semibold">Limits</h2>
      <ul className="list-disc pl-5 text-muted">
        <li>The catalogue holds the most-rated titles only, so obscure films cannot be recommended.</li>
        <li>Offline metrics predict what MovieLens users rated next, which is shaped by what the MovieLens site showed them.</li>
        <li>The in-browser ranker sees your picks, not a rating history, so it uses fewer features than the offline ranker.</li>
        <li>Posters are replaced by typographic cards. No images are fetched.</li>
      </ul>
      <p>Code, evaluation report and reproduction steps are in the <a className="underline underline-offset-4" href="https://github.com/Ani1804/movie-recommendation-engine">GitHub repository</a>.</p>
    </article>
  );
}
