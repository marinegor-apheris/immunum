"""Pull OTS (Observed TCR Space, OPIG) paired TCRs (alpha/beta, plus a few gamma/delta units), all studies and species.

Usage: python scripts/fetch_ots.py [--out data/sources/ots] [--cap 1000000] [--workers 6]

Lists every data unit through the OTS search form (no filters = the whole database), downloads each
`<study>/csv_paired/<run>_1_Paired_All.csv.gz` from ots-ngsdb (kept in --out/raw), and writes
`<out>/../ots_sample.parquet` with sequence (IMGT-gap-stripped, uppercased amino-acid V region), chain
(tca / tcb, and tcg / tcd for the few gamma-delta units), species (from each unit's metadata line) and source (the study). Sequences are de-duplicated
per (chain, species) and down-sampled to --cap with a fixed hash order. Each file starts with a JSON
metadata line, then the CSV.
"""

import argparse
import concurrent.futures as cf
import gzip
import io
import json
import re
import time
import urllib.request
from pathlib import Path

import polars as pl

BASE = "https://opig.stats.ox.ac.uk/webapps/ots/ots_paired/"
FIELDS = "Age CancerType Disease Longitudinal Source Species Strain Subject Treatment TSource TSubtype TType".split()


def post_all() -> str:
    """POST the search form with every field at '*' (multipart, as the form sends it)."""
    boundary = "----otsboundary"
    body = "".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{f}"\r\n\r\n*\r\n' for f in FIELDS)
    body += f"--{boundary}--\r\n"
    req = urllib.request.Request(BASE, body.encode(), {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    return urllib.request.urlopen(req, timeout=300).read().decode()


def download(url: str, dest: Path) -> None:
    if dest.exists():
        return
    for attempt in range(6):
        try:
            data = urllib.request.urlopen(url, timeout=120).read()
            gzip.decompress(data)  # check it is a real gzip, not an HTML error page
            dest.with_suffix(".tmp").write_bytes(data)
            dest.with_suffix(".tmp").rename(dest)
            return
        except Exception:
            time.sleep(2**attempt)
    raise RuntimeError(f"could not download {url}")


def read_unit(path: Path) -> pl.DataFrame:
    raw = gzip.decompress(path.read_bytes())
    meta_line, _, rest = raw.partition(b"\n")
    meta = json.loads(meta_line.decode().strip().strip('"').replace('""', '"')) if meta_line.startswith(b'"') else {}
    if not rest.strip():
        return pl.DataFrame()
    header = rest.split(b"\n", 1)[0].decode().split(",")
    pairs = [(c, chain) for c, chain in (("alpha", "tca"), ("beta", "tcb"), ("gamma", "tcg"), ("delta", "tcd"))
             if f"sequence_alignment_aa_{c}" in header]
    if not pairs:
        return pl.DataFrame()
    df = pl.read_csv(io.BytesIO(rest), columns=[f"sequence_alignment_aa_{c}" for c, _ in pairs], infer_schema=False)
    species = meta.get("Species", "unknown")
    return pl.concat([
        df.select(pl.col(f"sequence_alignment_aa_{c}").alias("sequence")).with_columns(
            pl.lit(chain).alias("chain"), pl.lit(species).alias("species"), pl.lit(path.parent.name).alias("source"))
        for c, chain in pairs
    ]).filter(pl.col("sequence").is_not_null())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/sources/ots"))
    ap.add_argument("--cap", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    urls = sorted(set(re.findall(r'wget (https://[^"]+\.csv\.gz)"', post_all())))
    print(len(urls), "data units", flush=True)
    jobs = []
    for u in urls:
        study = u.split("/")[-3]
        d = args.out / "raw" / study
        d.mkdir(parents=True, exist_ok=True)
        jobs.append((u, d / u.split("/")[-1]))
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for n, _ in enumerate(ex.map(lambda j: download(*j), jobs), 1):
            if n % 100 == 0:
                print(f"{n}/{len(jobs)} files", flush=True)

    frames = [read_unit(p) for _, p in jobs]
    df = (pl.concat([f for f in frames if f.height])
          .with_columns(pl.col("sequence").str.replace_all(r"[-.]", "").str.to_uppercase())
          .filter(pl.col("sequence").str.len_chars() > 0)
          .unique(subset=["chain", "species", "sequence"], keep="first", maintain_order=True)
          .with_columns(pl.col("sequence").hash(seed=0).alias("_h"))
          .sort("_h").with_columns(pl.int_range(pl.len()).over("chain", "species").alias("_rn"))
          .filter(pl.col("_rn") < args.cap).drop("_h", "_rn"))
    dest = args.out.parent.parent / "ots_sample.parquet"
    df.write_parquet(dest, compression="zstd")
    print(df.group_by("chain", "species").agg(n=pl.len(), studies=pl.col("source").n_unique()).sort("chain", "species"))


if __name__ == "__main__":
    main()
