"""Fetch shark VNAR (IgNAR variable domain) sequences: NCBI protein plus PLAbDab-nano.

Usage: python scripts/fetch_vnar.py [--out data/vnar_sample.parquet] [--plabdab data/sources/plabdab-nano_all_sequences.csv.gz]

NCBI: esearch "IgNAR OR VNAR" on the protein database, efetch FASTA in batches (raw kept next to --out in
sources/ncbi_ignar_vnar_proteins_refetch.fasta; the original download is left alone), keep length >= 60. PLAbDab-nano: the rows of the downloaded
all_sequences.csv.gz whose `type` is VNAR. Output columns: sequence, chain (vnar), species (shark), source,
de-duplicated on sequence.
"""

import argparse
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import polars as pl

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
MIN_LEN = 60


def eutils(path: str, **params) -> str:
    url = EUTILS + path + "?" + urllib.parse.urlencode(params)
    for attempt in range(5):
        try:
            return urllib.request.urlopen(url, timeout=120).read().decode()
        except Exception:
            time.sleep(2**attempt)
    raise RuntimeError(url)


def ncbi() -> tuple[str, list[str]]:
    found = eutils("esearch.fcgi", db="protein", term="IgNAR OR VNAR", usehistory="y", retmax=0)
    count = int(re.search(r"<Count>(\d+)</Count>", found).group(1))
    key, env = (re.search(f"<{t}>([^<]+)</{t}>", found).group(1) for t in ("QueryKey", "WebEnv"))
    fasta = ""
    for start in range(0, count, 200):
        fasta += eutils("efetch.fcgi", db="protein", rettype="fasta", retmode="text", query_key=key, WebEnv=env,
                        retstart=start, retmax=200)
        time.sleep(0.4)
    seqs = ["".join(rec.split("\n")[1:]) for rec in fasta.split(">")[1:]]
    return fasta, seqs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/vnar_sample.parquet"))
    ap.add_argument("--plabdab", type=Path, default=Path("data/sources/plabdab-nano_all_sequences.csv.gz"))
    args = ap.parse_args()

    fasta, seqs = ncbi()
    (args.out.parent / "sources").mkdir(parents=True, exist_ok=True)
    (args.out.parent / "sources" / "ncbi_ignar_vnar_proteins_refetch.fasta").write_text(fasta)
    n_ncbi = pl.DataFrame({"sequence": seqs}).filter(pl.col("sequence").str.len_chars() >= MIN_LEN)
    pl_ = pl.read_csv(args.plabdab, infer_schema=False).filter(pl.col("type") == "VNAR").select("sequence")
    df = pl.concat([n_ncbi.with_columns(pl.lit("ncbi").alias("source")),
                    pl_.with_columns(pl.lit("plabdab").alias("source"))])
    df = (df.with_columns(pl.col("sequence").str.to_uppercase(), pl.lit("vnar").alias("chain"),
                          pl.lit("shark").alias("species"))
          .unique(subset=["sequence"], keep="first", maintain_order=True))
    df.write_parquet(args.out, compression="zstd")
    print(f"NCBI fetched {len(seqs)}, kept {n_ncbi.height} (>= {MIN_LEN} aa); PLAbDab-nano VNAR {pl_.height}")
    print(df.group_by("source").len())


if __name__ == "__main__":
    main()
