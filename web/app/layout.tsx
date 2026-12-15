import type { Metadata } from "next";
import { Bricolage_Grotesque, Instrument_Sans } from "next/font/google";
import Link from "next/link";
import { EngineProvider } from "@/lib/useEngine";
import { ThemeToggle } from "@/components/ThemeToggle";
import "./globals.css";

const display = Bricolage_Grotesque({ variable: "--font-display", subsets: ["latin"], axes: ["opsz", "wdth"] });
const ui = Instrument_Sans({ variable: "--font-ui", subsets: ["latin"] });

export const metadata: Metadata = {
  title: { default: "Reel Match: movie recommendations in your browser", template: "%s · Reel Match" },
  description:
    "Pick a few movies you love and a two-stage recommender (ALS and item-kNN retrieval, LambdaRank, diversity re-ranking) trained on MovieLens 25M answers instantly, entirely in your browser.",
  metadataBase: new URL("https://reel-match.vercel.app"),
  openGraph: { images: ["/og.png"], title: "Reel Match", description: "Movie recommendations computed in your browser." },
  icons: { icon: "/favicon.svg" },
};

const NAV = [
  ["/", "Recommend"],
  ["/how-it-works/", "How it works"],
  ["/results/", "Results"],
  ["/about/", "About"],
] as const;

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${display.variable} ${ui.variable}`} suppressHydrationWarning>
      <head>
        <script
          dangerouslySetInnerHTML={{
            __html: `try{var t=localStorage.getItem("theme");if(t==="light"||t==="dark")document.documentElement.dataset.theme=t}catch(e){}`,
          }}
        />
      </head>
      <body className="min-h-screen">
        <EngineProvider>
          <header className="sticky top-0 z-30 border-b border-line bg-bg/90 backdrop-blur-sm">
            <div className="mx-auto flex max-w-[1240px] items-center justify-between gap-4 px-5 py-3">
              <Link href="/" className="display text-[22px] font-semibold leading-none">
                Reel<span className="text-accent">.</span>Match
              </Link>
              <nav aria-label="Primary" className="flex items-center gap-1 text-[14px]">
                {NAV.map(([href, label]) => (
                  <Link key={href} href={href} className="rounded-sm px-2.5 py-1.5 text-muted hover:text-fg">
                    {label}
                  </Link>
                ))}
                <ThemeToggle />
              </nav>
            </div>
          </header>
          <main className="mx-auto max-w-[1240px] px-5 pb-24 pt-8">{children}</main>
          <footer className="border-t border-line">
            <div className="mx-auto flex max-w-[1240px] flex-wrap justify-between gap-3 px-5 py-6 text-[13px] text-faint">
              <p>Trained on the MovieLens 25M dataset (GroupLens, University of Minnesota). Ratings are not redistributed.</p>
              <a href="https://github.com/Ani1804/movie-recommendation-engine" className="hover:text-fg">
                Source on GitHub
              </a>
            </div>
          </footer>
        </EngineProvider>
      </body>
    </html>
  );
}
