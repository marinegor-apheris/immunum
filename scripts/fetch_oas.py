"""Pull OAS unpaired sequences (ConvergeBio/oas-unpaired on HuggingFace) per species x chain.

Usage: python scripts/fetch_oas.py [--out data/sources/oas] [--cap 1000000] [--workers 8]

Per (species, chain) pair, every study that has it gets an equal share of 2 x cap rows (spread evenly
over up to 16 evenly spaced parquet shards of the study, so a sample is not just the first subjects). The shares are then
de-duplicated per (chain, sequence) and down-sampled to --cap with a fixed seed. Needs the `duckdb` CLI.
"""

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import subprocess
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

REPO = "ConvergeBio/oas-unpaired"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main/data/"
SPECIES = {  # normalized species -> SQL condition on meta_Species
    "human": "meta_Species = 'human'",
    "mouse": "meta_Species like 'mouse%'",
    "rabbit": "meta_Species = 'rabbit'",
    "rat": "meta_Species = 'rat'",
    "rhesus": "meta_Species = 'rhesus'",
    "camel": "meta_Species = 'bactrian_camel'",
}
MAX_SHARDS = 16  # shards read per study
CHAINS = {"unpaired_heavy": {"H": "igh"}, "unpaired_light": {"K": "igk", "L": "igl"}}


def get(url: str):
    return json.load(urllib.request.urlopen(url, timeout=60))


def duck(sql: str, tries: int = 8) -> str:
    """Run a duckdb query, retrying with backoff (HuggingFace answers 429 under load)."""
    for attempt in range(tries):
        r = subprocess.run(["duckdb", "-noheader", "-csv", "-c", "install httpfs; load httpfs; " + sql],
                           capture_output=True, text=True)
        if not r.returncode:
            return r.stdout
        time.sleep(min(2**attempt * 5, 300))
    raise RuntimeError(r.stderr[:500])


def shards(kind: str, study: str) -> list[str]:
    url = API + urllib.parse.quote(f"{kind}/{study}") + "?recursive=true"
    paths = sorted(x["path"] for x in get(url) if x["path"].endswith(".parquet"))
    if len(paths) > MAX_SHARDS:  # evenly spaced, a study can have 800+ shards
        paths = [paths[round(i * (len(paths) - 1) / (MAX_SHARDS - 1))] for i in range(MAX_SHARDS)]
    return paths


def present(kind: str, study: str, first_shard: str) -> list[tuple[str, str]]:
    """(species, locus) pairs in the head of a study (the species is constant within a study)."""
    case = " ".join(f"when {cond} then '{name}'" for name, cond in SPECIES.items())
    out = duck(f"select distinct case {case} end, locus from (select meta_Species, locus from "
               f"read_parquet('hf://datasets/{REPO}/{first_shard}') limit 50000)")
    return [tuple(line.split(",")) for line in out.splitlines() if not line.startswith(",")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/sources/oas"))
    ap.add_argument("--cap", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    parts = args.out / "parts"
    parts.mkdir(parents=True, exist_ok=True)

    # 1. which study has which species x chain, and its shards
    plan: dict[tuple[str, str], list[tuple[str, str, list[str]]]] = defaultdict(list)
    studies = [(k, x["path"].split("/")[-1]) for k in CHAINS for x in get(API + k)]

    def inspect(a):
        k, s = a
        sh = shards(k, s)
        return k, s, sh, present(k, s, sh[0])

    with cf.ThreadPoolExecutor(args.workers) as ex:
        for k, s, sh, pairs in ex.map(inspect, studies):
            for sp, locus in pairs:
                if locus in CHAINS[k] and sp != "NULL":  # NULL: species outside SPECIES (e.g. Kymouse)
                    plan[(sp, CHAINS[k][locus])].append((k, s, sh, locus))
    for pair, st in sorted(plan.items()):
        print(pair, len(st), "studies", flush=True)

    # 2. equal share per study, spread over its shards
    jobs = []
    for (sp, chain), st in plan.items():
        share = math.ceil(2 * args.cap / len(st))
        for k, s, sh, locus in st:
            per = math.ceil(share / len(sh))
            for i, path in enumerate(sh):
                jobs.append((sp, chain, s, locus, path, per, parts / f"{chain}__{sp}__{hashlib.md5(path.encode()).hexdigest()[:12]}.parquet"))

    def run(j):
        sp, chain, study, locus, path, per, dest = j
        if dest.exists():
            return 0
        sql = (f"copy (select replace(replace(upper(sequence_alignment_aa),'-',''),'.','') as sequence, "
               f"'{chain}' as chain, '{sp}' as species, '{study}' as source "
               f"from read_parquet('hf://datasets/{REPO}/{path}') "
               f"where {SPECIES[sp]} and locus = '{locus}' and sequence_alignment_aa is not null limit {per}) "
               f"to '{dest}.tmp' (format parquet, compression zstd); ")
        duck(sql)
        Path(f"{dest}.tmp").rename(dest)
        return 1

    with cf.ThreadPoolExecutor(args.workers) as ex:
        for n, _ in enumerate(ex.map(run, jobs), 1):
            if n % 25 == 0:
                print(f"{n}/{len(jobs)} shards", flush=True)

    # 3. de-duplicate per (chain, sequence), sample up to --cap per species x chain (fixed hash order).
    # One query per pair: a window-function rank with n >= 1,000,000 trips a DuckDB arg_min limit.
    merged = args.out.parent.parent / "oas_sample.parquet"
    pair_files = []
    for chain, sp in sorted({(c, s) for (s, c) in plan}):
        dest = args.out / f"merged_{chain}__{sp}.parquet"
        duck(f"copy (select sequence, chain, species, any_value(source) as source from "
             f"read_parquet('{parts}/{chain}__{sp}__*.parquet') where length(sequence) > 0 "
             f"group by chain, species, sequence order by hash(sequence) limit {args.cap}) "
             f"to '{dest}' (format parquet, compression zstd)")
        pair_files.append(dest)
    duck(f"copy (select * from read_parquet({[str(f) for f in pair_files]})) to '{merged}' "
         f"(format parquet, compression zstd)")
    print(duck(f"select chain, species, count(*) n, count(distinct source) studies from read_parquet('{merged}') "
               f"group by all order by 1,2"))


if __name__ == "__main__":
    main()
