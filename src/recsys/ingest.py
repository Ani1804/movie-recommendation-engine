"""Phase 1: CSV -> Parquet with DuckDB, movie cleaning, genome matrix."""
from __future__ import annotations

import logging
import re
import zipfile

import duckdb
import numpy as np
import pandas as pd

from recsys.config import Config, data_dir, dataset_name, load_config, report_dir
from recsys.io import setup_logging

log = logging.getLogger("ingest")


def clean_title(raw: str) -> tuple[str, float]:
    """'Matrix, The (1999)' -> ('The Matrix', 1999). Year is NaN when absent."""
    title, year = raw.strip(), np.nan
    m = re.search(r"\((\d{4})\)\s*$", title)
    if m:
        year, title = float(m.group(1)), title[: m.start()].strip()
    # also handle alternate titles: "City of Lost Children, The (Cité des enfants perdus, La)"
    m = re.match(r"^(.*?), (The|A|An|Les|La|Le|Il|El|Das|Der|Die|L')( \(.*\))?$", title)
    if m:
        title = f"{m.group(2)} {m.group(1)}{m.group(3) or ''}".replace("L' ", "L'")
    return title, year


def find_raw(cfg: Config):
    """Return the folder with the CSVs, extracting the zip if needed."""
    raw = cfg.path("raw")
    name = dataset_name(cfg)
    folder = raw / name
    if (folder / "ratings.csv").exists():
        return folder
    z = raw / f"{name}.zip"
    if not z.exists():
        raise FileNotFoundError(f"{z} missing; see CLAUDE.md rule 10")
    log.info("extracting %s", z)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(raw)
    return folder


def run(cfg: Config) -> None:
    src, out = find_raw(cfg), data_dir(cfg, "interim")
    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='4GB'")
    con.execute(f"""COPY (SELECT CAST(userId AS INTEGER) userId, CAST(movieId AS INTEGER) movieId,
        CAST(rating AS FLOAT) rating, to_timestamp(timestamp) AS ts
        FROM read_csv_auto('{src}/ratings.csv')) TO '{out}/ratings.parquet' (FORMAT parquet)""")
    con.execute(f"""COPY (SELECT CAST(userId AS INTEGER) userId, CAST(movieId AS INTEGER) movieId,
        tag, to_timestamp(timestamp) AS ts FROM read_csv_auto('{src}/tags.csv'))
        TO '{out}/tags.parquet' (FORMAT parquet)""")
    links = pd.read_csv(src / "links.csv", dtype={"imdbId": "string"})
    links.to_parquet(out / "links.parquet")

    movies = pd.read_csv(src / "movies.csv")
    parsed = movies["title"].map(clean_title)
    movies["title_clean"] = [p[0] for p in parsed]
    movies["year"] = [p[1] for p in parsed]
    movies["genres_list"] = movies["genres"].map(
        lambda g: [] if g == "(no genres listed)" else g.split("|"))
    movies.to_parquet(out / "movies.parquet")

    genome = src / "genome-scores.csv"
    if genome.exists():
        gs = con.execute(f"SELECT movieId, tagId, relevance FROM read_csv_auto('{genome}')").df()
        gt = pd.read_csv(src / "genome-tags.csv").sort_values("tagId")
        ids = np.sort(gs["movieId"].unique())
        tag_idx = {t: i for i, t in enumerate(gt["tagId"])}
        mat = np.zeros((len(ids), len(gt)), dtype=np.float32)
        r = np.searchsorted(ids, gs["movieId"].to_numpy())
        c = gs["tagId"].map(tag_idx).to_numpy()
        mat[r, c] = gs["relevance"].to_numpy(dtype=np.float32)
        np.save(out / "genome.npy", mat)
        np.save(out / "genome_ids.npy", ids.astype(np.int32))
        gt.to_parquet(out / "genome_tags.parquet")
        del gs
    else:
        log.warning("no genome files in %s (dev dataset); content features will use fallbacks", src)
    write_dictionary(cfg, out)


def write_dictionary(cfg: Config, out) -> None:
    lines = [f"# Data dictionary ({dataset_name(cfg)})", ""]
    for p in sorted(out.glob("*.parquet")):
        df = pd.read_parquet(p)
        lines += [f"## {p.stem}", f"- rows: {len(df):,}", "", "| column | dtype | missing |", "|---|---|---|"]
        lines += [f"| {c} | {df[c].dtype} | {df[c].isna().mean():.2%} |" for c in df.columns]
        lines.append("")
    g = out / "genome.npy"
    if g.exists():
        lines += ["## genome", f"- matrix shape: {np.load(g, mmap_mode='r').shape} (float32)", ""]
    (report_dir(cfg) / "data_dictionary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    setup_logging()
    run(load_config())
