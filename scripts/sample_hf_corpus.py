# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "polars>=1.30",
#   "duckdb>=1.1",
#   "pyarrow>=18",
#   "huggingface_hub>=0.30",
#   "numpy>=1.26",
# ]
# ///
"""Sample the NAT corpus cells from HuggingFace and cache them on a volume.

The NAT corpus lives in one scheme that differs only by chain and species: one
parquet per (chain, species) cell with the columns sequence, chain, species —
the same three columns data/antigen_receptors_sample.parquet carries. The first
run ever samples each cell from HuggingFace (ConvergeBio/oas-unpaired, read
remotely shard by shard, revision pinned in the manifest) and writes the cache;
every later run just samples a subset of the cache (train_nat.py --data <cache>),
with no HuggingFace access at all.

Cache layout under --out (default <repo>/data/cache, on Modal /vol/data/cache):

    manifest.json          written LAST: its presence commits the whole cache
    <chain>/<species>.parquet   one file per cell, columns sequence, chain, species
    .lock                  O_EXCL lock so two first runs cannot interleave

Cells without a HuggingFace source (tca/tcb/tcg/tcd/vnar) and cells whose HF
sample came up short are topped up from the seed corpus parquet
(--seed-corpus, on Modal /vol/data/antigen_receptors_sample.parquet).

Usage:

    uv run --no-project scripts/sample_hf_corpus.py                      # fill ./data/cache
    uv run --no-project scripts/sample_hf_corpus.py --per-cell 50000 --force

On Modal the wrapper scripts/train_nat_modal.py runs this before training, so a
plain `uvx modal run scripts/train_nat_modal.py --epochs 1 ...` is also the
first caching run.
"""

import argparse
import json
import os
import random
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parent.parent

HF_DATASET = "ConvergeBio/oas-unpaired"
# The converted-parquet branch is read shard by shard over the CDN (resolve/),
# which is not rate limited like the /api/ endpoints; its sha is pinned in the manifest.
PARQUET_REVISION = "refs/convert/parquet"

# The cells and their HuggingFace source. "heavy"/"light" are the oas-unpaired
# parquet configs; light chains split by v_call prefix.
HF_CELLS = {
    ("igh", species): "heavy"
    for species in ("human", "mouse", "rabbit", "rat", "rhesus", "camel")
} | {
    (chain, species): "light"
    for chain in ("igk", "igl")
    for species in ("human", "mouse", "rhesus")
}
# Cells with no adequate HuggingFace source: taken from the seed corpus only.
SEED_CELLS = [
    ("tca", "human"),
    ("tcb", "human"),
    ("tcg", "human"),
    ("tcd", "human"),
    ("vnar", "shark"),
]

# meta_Species values (lower cased) mapped onto the corpus species. Unmapped
# species are skipped; the NAT species slots cover exactly the right-hand side.
SPECIES_MAP = {
    "human": "human",
    "mouse": "mouse",
    "mouse_c57bl/6": "mouse",
    "mouse_balb/c": "mouse",
    "rabbit": "rabbit",
    "rat": "rat",
    "rhesus": "rhesus",
    "rhesus macaque": "rhesus",
    "camel": "camel",
    "bactrian camel": "camel",
    "bactrian_camel": "camel",
}

MAX_RESIDUES = 200  # the model's context cap, and the corpus's length filter
OVERSAMPLE = 4  # candidates collected per cell before the final seeded draw
LOCK_STALE_SECONDS = 6 * 60 * 60
RETRY_ATTEMPTS = 8
RETRY_BASE_SECONDS = 10


def fail(message: str) -> None:
    sys.exit(f"error: {message}")


def is_retryable(error: Exception) -> bool:
    text = str(error)
    return "429" in text or "Too Many Requests" in text or "Rate limit" in text or " 5" in text[:200]


def retry(call, what: str):
    """Run `call`, retrying rate limits and server errors with backoff."""
    for attempt in range(RETRY_ATTEMPTS):
        try:
            return call()
        except Exception as error:  # noqa: BLE001 - any transport error is retried
            if not is_retryable(error) or attempt == RETRY_ATTEMPTS - 1:
                raise
            wait = RETRY_BASE_SECONDS * 2**attempt + random.uniform(0, 5)
            print(f"  {what}: {error.__class__.__name__}, retrying in {wait:.0f}s "
                  f"({attempt + 1}/{RETRY_ATTEMPTS})", flush=True)
            time.sleep(wait)


def parquet_sha(api: HfApi, dataset: str) -> str:
    info = retry(lambda: api.dataset_info(dataset, revision=PARQUET_REVISION), "dataset_info")
    return info.sha


def study_shards(dataset: str, sha: str, config: str) -> dict[str, list[str]]:
    """The config's shards grouped by their study directory. The converted branch
    keeps every study under "<Study>/<config>/NNNN.parquet" (the top-level config
    dirs duplicate them), and one study is one species — so one footer read per
    study tells us which shards to download, instead of one per shard."""
    from urllib.parse import quote

    api = HfApi()
    names = retry(lambda: api.list_repo_files(dataset, repo_type="dataset", revision=sha), "list_repo_files")
    groups: dict[str, list[tuple[str, str]]] = {}  # study -> [(repo-relative name, resolve URL)]
    for name in names:
        parts = name.split("/")
        if len(parts) == 3 and parts[1] == config and parts[2].endswith(".parquet") and parts[0] not in ("default", "heavy", "light"):
            groups.setdefault(parts[0], []).append(name)
    for study in groups:
        groups[study].sort(key=lambda name: int(name.rsplit("/", 1)[1].removesuffix(".parquet")))
    if not groups:
        fail(f"no per-study {config} shards in {dataset}@{sha}")
    base = f"https://huggingface.co/datasets/{dataset}/resolve/{sha}/"
    return {study: [(name, base + quote(name)) for name in names] for study, names in groups.items()}


def connect() -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect()
    try:
        connection.execute("INSTALL httpfs")
    except Exception:  # noqa: BLE001 - the wheel ships httpfs; INSTALL is just belt and braces
        pass
    connection.execute("LOAD httpfs")
    # Few parallel file reads: HuggingFace rate-limits anonymous IPs, and a batch
    # query fails whole when any of its shard GETs gets a 429.
    connection.execute("SET threads=2")
    return connection


def query(connection: duckdb.DuckDBPyConnection, sql: str, what: str) -> pl.DataFrame:
    table = retry(lambda: connection.sql(sql).to_arrow_table(), what)
    return pl.from_arrow(table)


def clean(frame: pl.DataFrame) -> pl.DataFrame:
    """The exact cleaning of train_nat.load_corpus: upper case, non-standard
    residues as X, length 1..200, dedup per (chain, sequence)."""
    return (
        frame.select("sequence", "chain", "species")
        .drop_nulls()
        .with_columns(
            pl.col("sequence").str.to_uppercase().str.replace_all("[^ACDEFGHIKLMNPQRSTVWXY]", "X")
        )
        .filter(pl.col("sequence").str.len_bytes().is_between(1, MAX_RESIDUES, closed="both"))
        .unique(subset=["chain", "sequence"], keep="first", maintain_order=True)
    )


def study_species(
    connection: duckdb.DuckDBPyConnection,
    groups: dict[str, list[tuple[str, str]]],
) -> dict[str, set[str]]:
    """Each study's meta_Species, read from one shard footer per study via
    parquet_metadata (row-group min/max stats — a study is one species)."""
    found: dict[str, set[str]] = {}
    connection.execute("SET threads=8")  # footer reads are tiny; throttle only the full reads
    studies = list(groups)
    probes = [groups[study][0][1] for study in studies]
    batch = 25
    for start in range(0, len(probes), batch):
        listing = ", ".join(f"'{url}'" for url in probes[start : start + batch])
        frame = query(
            connection,
            f"SELECT DISTINCT file_name, lower(stats_min_value) AS lo, lower(stats_max_value) AS hi "
            f"FROM parquet_metadata([{listing}]) WHERE path_in_schema = 'meta_Species'",
            f"species scan {start}-{start + batch}",
        )
        from urllib.parse import unquote

        for shard, lo, hi in frame.iter_rows():
            # file_name is the resolve URL: .../resolve/<sha>/<quoted Study>/<config>/NNNN.parquet
            study = unquote(shard.split("/resolve/")[1].split("/")[1])
            found.setdefault(study, set()).update({lo, hi})
        print(f"  species scan: {min(start + batch, len(probes))}/{len(probes)} studies", flush=True)
    connection.execute("SET threads=2")
    return found


def sample_config(
    connection: duckdb.DuckDBPyConnection,
    dataset: str,
    sha: str,
    config: str,
    cells: list[tuple[str, str]],
    per_cell: int,
    rng: np.random.Generator,
) -> dict[tuple[str, str], pl.DataFrame]:
    """One footer read per study tells which studies hold a wanted species; then
    full-read only those studies' shards, in seeded random order and batches of
    whole shards, collecting up to per_cell * OVERSAMPLE raw candidates per cell."""
    groups = study_shards(dataset, sha, config)
    total = sum(len(shards) for shards in groups.values())
    species_keys = {key for key in SPECIES_MAP if SPECIES_MAP[key] in {s for _, s in cells}}
    print(f"  {config}: {total} shards in {len(groups)} studies, cells {[f'{c}/{s}' for c, s in cells]}", flush=True)
    by_species = study_species(connection, groups)
    wanted_studies = [study for study, species in by_species.items() if species & set(species_keys)]
    # Scarce species live in few shards: read their studies first so every cell's
    # cap can fill and the scan early-stops before the huge human/mouse studies.
    wanted_studies.sort(key=lambda study: len(groups[study]))
    wanted: list[tuple[str, str]] = []
    for study in wanted_studies:
        shards = list(groups[study])
        rng.shuffle(shards)
        wanted.extend(shards)
    print(f"  {config}: {len(wanted)}/{total} shards hold a wanted species, "
          f"scarce studies first", flush=True)
    buffers: dict[tuple[str, str], list[pl.DataFrame]] = {cell: [] for cell in cells}
    counts = {cell: 0 for cell in cells}
    caps = {cell: per_cell * OVERSAMPLE for cell in cells}
    # Download whole shards (fast CDN/xet) and read them locally; remote duckdb
    # reads of many shards are latency- and throttle-bound.
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import hf_hub_download

    # A fixed dir (not mkdtemp): hf_hub_download skips files already present, so a
    # restarted run resumes instead of re-downloading.
    download_dir = Path(tempfile.gettempdir()) / f"hf-shards-{dataset.split('/')[-1]}-{sha[:12]}-{config}"

    def fetch(name: str) -> str:
        return retry(
            lambda: hf_hub_download(dataset, name, repo_type="dataset", revision=sha, local_dir=download_dir),
            f"download {name}",
        )

    batch = 25
    for start in range(0, len(wanted), batch):
        if all(counts[cell] >= caps[cell] for cell in cells):
            break
        time.sleep(1)  # stay under HuggingFace's anonymous rate limit between batches
        names = [name for name, _ in wanted[start : start + batch]]
        paths = list(ThreadPoolExecutor(8).map(fetch, names))
        # Read shard by shard: some shards store meta_Species as Categorical, and a
        # multi-file read fails on the schema mismatch, so cast per file.
        frames = [
            pl.read_parquet(path, columns=["sequence_alignment_aa", "v_call", "meta_Species"]).with_columns(
                pl.col("sequence_alignment_aa").cast(pl.String),
                pl.col("v_call").cast(pl.String),
                pl.col("meta_Species").cast(pl.String),
            )
            for path in paths
        ]
        frame = pl.concat(frames)
        frame = frame.with_columns(
            pl.col("sequence_alignment_aa").str.replace_all(".", "", literal=True).alias("sequence"),
            pl.col("meta_Species").str.to_lowercase().replace(SPECIES_MAP).alias("species"),
            pl.when(pl.col("v_call").str.starts_with("IGK"))
            .then(pl.lit("igk"))
            .when(pl.col("v_call").str.starts_with("IGL"))
            .then(pl.lit("igl"))
            .otherwise(pl.lit("igh"))
            .alias("chain"),
        ).filter(
            pl.col("species").is_in(list(set(SPECIES_MAP.values()) & {s for _, s in cells}))
            & pl.col("sequence").str.len_bytes().is_between(1, MAX_RESIDUES + 20)
            & ((pl.col("chain") == "igh") if config == "heavy" else (pl.col("chain").is_in(["igk", "igl"])))
        )
        if not frame.is_empty():
            for cell in cells:
                chain, species = cell
                part = frame.filter((pl.col("chain") == chain) & (pl.col("species") == species))
                if part.is_empty() or counts[cell] >= caps[cell]:
                    continue
                take = min(caps[cell] - counts[cell], part.height)
                buffers[cell].append(part.head(take))
                counts[cell] += take
        print(f"  {config}: shards {min(start + batch, len(wanted))}/{len(wanted)}, "
              + ", ".join(f"{c}/{s}={counts[(c, s)]}" for c, s in cells), flush=True)
    return {
        cell: pl.concat(parts) if parts else pl.DataFrame(schema={"sequence": pl.String, "chain": pl.String, "species": pl.String})
        for cell, parts in buffers.items()
    }


def draw(candidates: pl.DataFrame, cell: tuple[str, str], target: int, rng: np.random.Generator) -> pl.DataFrame:
    cleaned = clean(candidates)
    if cleaned.height > target:
        picked = rng.choice(cleaned.height, size=target, replace=False)
        cleaned = cleaned.gather(sorted(int(i) for i in picked))
    chain, species = cell
    return cleaned.with_columns(pl.lit(chain).alias("chain"), pl.lit(species).alias("species"))


def seed_rows(seed_corpus: Path, cells: list[tuple[str, str]]) -> dict[tuple[str, str], pl.DataFrame]:
    frame = pl.read_parquet(seed_corpus)
    missing = {"sequence", "chain", "species"} - set(frame.columns)
    if missing:
        fail(f"{seed_corpus} lacks the columns {sorted(missing)}")
    out: dict[tuple[str, str], pl.DataFrame] = {}
    for cell in cells:
        chain, species = cell
        part = frame.filter((pl.col("chain") == chain) & (pl.col("species") == species))
        out[cell] = clean(part)
    return out


def write_cell(out_dir: Path, cell: tuple[str, str], frame: pl.DataFrame) -> int:
    chain, species = cell
    cell_dir = out_dir / chain
    cell_dir.mkdir(parents=True, exist_ok=True)
    path = cell_dir / f"{species}.parquet"
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    frame.select("sequence", "chain", "species").write_parquet(temporary)
    os.replace(temporary, path)
    return frame.height


def acquire_lock(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = out_dir / ".lock"
    for _ in range(2):
        try:
            handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(handle, f"{os.getpid()} {datetime.now(timezone.utc).isoformat()}\n".encode())
            os.close(handle)
            return
        except FileExistsError:
            age = time.time() - lock.stat().st_mtime
            if age > LOCK_STALE_SECONDS:
                print(f"cache: stealing stale lock (age {age:.0f}s)", flush=True)
                lock.unlink()
                continue
            fail(f"another run holds the cache lock at {lock} (age {age:.0f}s); "
                 "wait for it or pass --force after it has died")
    fail(f"could not acquire the cache lock at {lock}")


def ensure_corpus_cache(
    out_dir: Path,
    per_cell: int = 50000,
    seed: int = 0,
    seed_corpus: Path | None = None,
    hf_dataset: str = HF_DATASET,
    force: bool = False,
) -> dict:
    """The corpus cache: present and complete, or sampled from HuggingFace now."""
    manifest_path = out_dir / "manifest.json"
    if manifest_path.is_file() and not force:
        manifest = json.loads(manifest_path.read_text())
        print(f"cache present at {out_dir}: {manifest.get('total_rows')} rows in "
              f"{len(manifest.get('cells', {}))} cells, skipping HuggingFace", flush=True)
        return manifest
    if seed_corpus is None:
        seed_corpus = REPO_ROOT / "data" / "antigen_receptors_sample.parquet"
    if not seed_corpus.is_file():
        fail(f"no seed corpus at {seed_corpus}")
    acquire_lock(out_dir)
    try:
        # A previous crashed run may have left temp files; the manifest is absent, so redo.
        for stray in out_dir.glob("*/*.tmp-*"):
            stray.unlink()
        rng = np.random.default_rng(seed)
        api = HfApi()
        sha = parquet_sha(api, hf_dataset)
        print(f"sampling from HuggingFace {hf_dataset} @ {PARQUET_REVISION} {sha[:12]}, "
              f"per-cell target {per_cell}, seed {seed}", flush=True)
        connection = connect()

        hf_cells = list(HF_CELLS)
        by_config: dict[str, list[tuple[str, str]]] = {}
        for cell, config in HF_CELLS.items():
            by_config.setdefault(config, []).append(cell)
        sampled = {}
        for config, cells in sorted(by_config.items()):
            sampled.update(sample_config(connection, hf_dataset, sha, config, cells, per_cell, rng))

        seeds = seed_rows(seed_corpus, hf_cells + SEED_CELLS)
        manifest_cells = {}
        total = 0
        for cell in hf_cells + SEED_CELLS:
            chain, species = cell
            target = per_cell
            frame = draw(sampled.get(cell, pl.DataFrame()), cell, target, rng) if cell in hf_cells else pl.DataFrame()
            source = "hf"
            if cell in hf_cells and frame.height < target:
                supplement = seeds[cell].join(frame.select("sequence"), on="sequence", how="anti")
                need = target - frame.height
                if supplement.height > need:
                    picked = rng.choice(supplement.height, size=need, replace=False)
                    supplement = supplement.gather(sorted(int(i) for i in picked))
                frame = pl.concat([frame, supplement]) if frame.height else supplement
                source = "hf+seed" if supplement.height else "seed"
            if cell not in hf_cells:
                frame = seeds[cell]
                source = "seed"
            rows = write_cell(out_dir, cell, frame)
            total += rows
            manifest_cells[f"{chain}/{species}"] = {
                "rows": rows,
                "source": source,
                "hf_config": HF_CELLS.get(cell),
            }
            print(f"cache: {chain}/{species}: {rows} rows ({source})", flush=True)

        manifest = {
            "version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "per_cell": per_cell,
            "hf_dataset": hf_dataset,
            "hf_parquet_revision": sha,
            "cells": manifest_cells,
            "total_rows": total,
        }
        temporary = manifest_path.with_name(manifest_path.name + f".tmp-{os.getpid()}")
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(temporary, manifest_path)  # the commit point: manifest last
    finally:
        (out_dir / ".lock").unlink(missing_ok=True)
    print(f"cache complete at {out_dir}: {total} rows in {len(manifest_cells)} cells", flush=True)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n\n")[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "cache", help="cache directory")
    parser.add_argument("--per-cell", type=int, default=50000, help="target rows per (chain, species) cell")
    parser.add_argument("--seed", type=int, default=0, help="the sampling seed: shard order and final draws")
    parser.add_argument("--seed-corpus", type=Path, default=REPO_ROOT / "data" / "antigen_receptors_sample.parquet",
                        help="static parquet the non-HF cells (and short HF cells) come from")
    parser.add_argument("--hf-dataset", default=HF_DATASET)
    parser.add_argument("--force", action="store_true", help="re-sample even when a complete cache is present")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_corpus_cache(
        args.out, per_cell=args.per_cell, seed=args.seed,
        seed_corpus=args.seed_corpus, hf_dataset=args.hf_dataset, force=args.force,
    )


if __name__ == "__main__":
    main()
