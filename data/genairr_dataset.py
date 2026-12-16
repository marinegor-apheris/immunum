# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "genairr==2.4.0",
#     "polars>=1.0",
#     "typer>=0.12",
#     "loguru>=0.7",
#     "tqdm>=4.66",
# ]
# ///
"""
Generate synthetic antibody / TCR variable-domain sequences with GenAIRR, for every
species x chain pair asked for, and write them to one Parquet file with FR/CDR regions.

Example:
    uv run genairr_dataset.py --workers 16      # defaults: all species, all chains, 1M each, output.parquet
    uv run genairr_dataset.py -s human -s mouse_c57bl6j --chains IGH,IGK,TRB -n 1000 -o out.parquet

What it does, per species x chain pair:
  1. Loads GenAIRR's bundled config `<SPECIES>_<CHAIN>_<REFERENCE>` (e.g. HUMAN_TCRB_IMGT).
  2. Repairs V anchors (on by default, --no-fix to turn off). In GenAIRR 2.4.0, 37 bundled configs
     have IMGT-gapped V germlines with extra gap columns, so the conserved Cys104 is not at gapped
     nt 310-312. GenAIRR then leaves the V anchor at 0, and the simulated junction starts at the first
     codon. The repair keeps GenAIRR's anchor where it is a Cys codon, otherwise realigns the gapped
     germline to the IMGT frame on Cys23 / Trp41 / Cys104 and sets the anchor and FWR1-FWR3 from
     that. Alleles that cannot be realigned are dropped. For realigned alleles (v_realigned = true)
     the junction, CDR3 and FWR4 are exact; the CDR1/CDR2 boundaries are a best guess.
     --only-standard-frame drops realigned alleles too, for exact seven-region ground truth.
  3. Removes pseudogene/ORF alleles (curate_refdata("functional_anchors_only")).
  4. Simulates V(D)J recombination and somatic hypermutation (antibody chains only; GenAIRR refuses
     SHM on TCR loci), and keeps the first n records that GenAIRR marks productive (--productive-mode).
  5. Adds the seven IMGT regions per sequence (AIRR-style columns, see below).

Pairs with no bundled config, or whose config cannot be simulated, are skipped with a warning
(an error with --strict).

Output columns: `species`, `chain`, `config`, `v_realigned`, every field of GenAIRR's AIRR record
(sequence, sequence_aa, v_call, d_call, j_call, junction, junction_aa, mutation counts, ...), and for
each region R in fwr1, cdr1, fwr2, cdr2, fwr3, cdr3, fwr4:
    R          nucleotide sequence of the region
    R_aa       amino-acid sequence of the region (whole codons in the coding frame)
    R_start    1-based start in `sequence` (nt, inclusive)   -- AIRR convention
    R_end      1-based end in `sequence` (nt, inclusive)
FWR1-FWR3 come from the V allele's IMGT region coordinates, CDR3 is the junction without its first
and last codon (IMGT 105-117), FWR4 runs from the J Trp/Phe 118 to the end of the J segment.
"""
from __future__ import annotations

import itertools
import multiprocessing as mp
import queue
import shutil
import sys
import threading
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Iterable, Optional

import polars as pl
import typer
from loguru import logger
from tqdm import tqdm


# --------------------------------------------------------------------------------------------
# CLI vocabulary
# --------------------------------------------------------------------------------------------
class Species(str, Enum):
    all = "all"
    alpaca = "alpaca"
    cat = "cat"
    chicken = "chicken"
    cow = "cow"
    cynomolgus = "cynomolgus"
    dog = "dog"
    dromedary = "dromedary"
    ferret = "ferret"
    goat = "goat"
    gorilla = "gorilla"
    horse = "horse"
    human = "human"
    mouse = "mouse"
    mouse_c57bl6j = "mouse_c57bl6j"
    pig = "pig"
    platypus = "platypus"
    rabbit = "rabbit"
    rat = "rat"
    rhesus = "rhesus"
    salmon = "salmon"
    sheep = "sheep"
    trout = "trout"
    zebrafish = "zebrafish"


class ProductiveMode(str, Enum):
    filter = "filter"        # simulate freely, keep records GenAIRR marks productive (exact conditioning, faster)
    constrain = "constrain"  # GenAIRR's productive_only(): every sampling step avoids non-productive outcomes
    none = "none"            # keep everything, productive or not


class Profile(str, Enum):
    none = "none"                        # every bundled allele
    cow_ultralong = "cow_ultralong"      # bovine ultralong-CDR3 heavy chains: V IGHV1-7 with D IGHD8-2 (148 nt)
    vhh = "vhh"                          # alpaca VHH: the VHH-type V alleles (IGHV3-3, IGHV3S53: "WFRQAPGKEREF"-like FR2)


# profile -> (species, chain, V alleles kept, D alleles kept (None = all))
PROFILES: dict[str, tuple[str, str, set[str], Optional[set[str]]]] = {
    "cow_ultralong": ("cow", "IGH", {"IGHV1-7"}, {"IGHD8-2"}),
    "vhh": ("alpaca", "IGH", {"IGHV3-3", "IGHV3S53"}, None),
}


class Reference(str, Enum):
    imgt = "imgt"
    ogrdb = "ogrdb"        # human IGH/IGK/IGL only
    extended = "extended"  # human IGH only


# chain name used on the command line -> chain token in GenAIRR config names
CHAINS: dict[str, str] = {
    "IGH": "IGH", "IGK": "IGK", "IGL": "IGL",
    "TRA": "TCRA", "TRB": "TCRB", "TRG": "TCRG", "TRD": "TCRD",
}
CHAIN_ALIASES: dict[str, str] = {
    **{k: k for k in CHAINS}, "TCRA": "TRA", "TCRB": "TRB", "TCRG": "TRG", "TCRD": "TRD",
    "H": "IGH", "K": "IGK", "L": "IGL", "A": "TRA", "B": "TRB", "G": "TRG", "D": "TRD",
}
REGIONS = ["fwr1", "cdr1", "fwr2", "cdr2", "fwr3", "cdr3", "fwr4"]
V_REGIONS = {"fwr1": "FWR1", "cdr1": "CDR1", "fwr2": "FWR2", "cdr2": "CDR2", "fwr3": "FWR3"}


def parse_chains(value: str) -> list[str]:
    tokens = [t.strip().upper() for t in value.split(",") if t.strip()]
    if not tokens:
        raise typer.BadParameter("give at least one chain")
    if tokens == ["ALL"]:
        return list(CHAINS)
    bad = [t for t in tokens if t not in CHAIN_ALIASES]
    if bad:
        raise typer.BadParameter(f"unknown chain(s) {bad}; choose from {', '.join(CHAINS)} or 'all'")
    return list(dict.fromkeys(CHAIN_ALIASES[t] for t in tokens))


# --------------------------------------------------------------------------------------------
# V-anchor repair (see module docstring)
# --------------------------------------------------------------------------------------------
_B = "TCAG"
_CODON = {a + b + c: aa for (a, b, c), aa in zip(
    [(x, y, z) for x in _B for y in _B for z in _B],
    "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}


def _tr(codon: str) -> str:
    return _CODON.get(codon.upper(), "X")


def _landmarks(gapped: str) -> tuple[Optional[int], Optional[int], Optional[int]]:
    """1-based gapped codon positions of Cys23, Trp41 and Cys104 (nearest match to the IMGT slot)."""
    g = gapped.lower()
    aa = ["." if "." in c else (_tr(c) if len(c) == 3 else "-") for c in (g[i:i + 3] for i in range(0, len(g), 3))]

    def near(target: int, letter: str, win: int) -> Optional[int]:
        hits = [i + 1 for i, x in enumerate(aa) if x == letter and abs(i + 1 - target) <= win]
        return min(hits, key=lambda i: (abs(i - target), -i)) if hits else None

    return near(23, "C", 4), near(41, "W", 8), near(104, "C", 12)


def _realigned_regions(gapped: str) -> tuple[Optional[int], Optional[list[tuple[str, int, int]]]]:
    c1, w, c2 = _landmarks(gapped)
    if None in (c1, w, c2):
        return None, None
    d1, d2, d3 = c1 - 23, w - 41, c2 - 104
    ends = {"FWR1": 26 + d1, "CDR1": 38 + d2, "FWR2": 55 + d2, "CDR2": 65 + d3, "FWR3": 104 + d3}
    g = gapped.lower()

    def ung(codon_end: int) -> int:
        return sum(1 for ch in g[:3 * codon_end] if ch != ".")

    sub, prev = [], 0
    for name in ["FWR1", "CDR1", "FWR2", "CDR2", "FWR3"]:
        e = ung(ends[name])
        sub.append((name, prev, e))
        prev = e
    return ung(c2 - 1), sub


def repaired_config(config: str, only_standard_frame: bool) -> tuple[Any, set[str], Counter]:
    """Copy of a bundled DataConfig with V anchors repaired. Returns (config, realigned allele names, counts)."""
    import GenAIRR as ga
    import GenAIRR.data as gd

    dc = getattr(gd, config).copy()
    rd0 = ga.Experiment.on(config).refdata
    engine_anchor = {rd0.v_allele(i).name: rd0.v_allele(i).anchor for i in range(rd0.v_pool_size())}
    realigned, stats = set(), Counter()
    for alist in dc.v_alleles.values():
        for a in (alist if isinstance(alist, list) else [alist]):
            seq = a.ungapped_seq.lower()
            ea = engine_anchor.get(a.name)
            if ea is not None and ea >= 150 and _tr(seq[ea:ea + 3]) == "C":
                stats["kept"] += 1
                continue
            anc, sub = (None, None) if only_standard_frame else _realigned_regions(a.gapped_seq)
            if (anc is not None and _tr(seq[anc:anc + 3]) == "C"
                    and all(s < e for _, s, e in sub) and sub[-1][2] == anc + 3):
                a.anchor = anc
                a.subregions = {n: (s, e) for n, s, e in sub}
                realigned.add(a.name)
                stats["realigned"] += 1
            else:
                a.anchor = None          # curation removes alleles without an anchor
                a.subregions = None
                stats["dropped"] += 1
    return dc, realigned, stats


# --------------------------------------------------------------------------------------------
# Simulation of one species x chain pair
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Job:
    species: str
    chain: str
    config: str
    n: int          # sequences in this shard
    seed: int
    shard: int
    shm_rate: float
    fix: bool
    only_standard_frame: bool
    productive_mode: str
    batch_size: int
    parts_dir: str
    profile: str = "none"
    tail_rate: float = 0.0


def config_name(species: str, chain: str, reference: Reference) -> str:
    return f"{species.upper()}_{CHAINS[chain]}_{reference.value.upper()}"


def build_experiment(job: Job):
    """Compiled-ready GenAIRR experiment, the allele -> V region map, and realigned allele names."""
    import GenAIRR as ga

    realigned: set[str] = set()
    source: Any = job.config
    if job.fix:
        source, realigned, stats = repaired_config(job.config, job.only_standard_frame)
        if stats["realigned"] or stats["dropped"]:
            logger.debug(f"{job.config}: V alleles kept {stats['kept']}, realigned {stats['realigned']}, "
                         f"dropped {stats['dropped']}")
    if job.profile != "none":
        # Keep only the profile's alleles of the (repaired) config; allele names are the keys, without "*01"
        _, _, v_keep, d_keep = PROFILES[job.profile]
        source.v_alleles = {k: v for k, v in source.v_alleles.items() if k in v_keep}
        if d_keep is not None:
            source.d_alleles = {k: v for k, v in source.d_alleles.items() if k in d_keep}
        if not source.v_alleles:
            raise ValueError(f"profile {job.profile}: none of {sorted(v_keep)} is in {job.config}")
    exp = ga.Experiment.on(source).curate_refdata("functional_anchors_only")
    rd = exp.refdata
    if rd.v_pool_size() == 0:
        raise ValueError("no V alleles left after curation")
    v_regions = {rd.v_allele(i).name: dict((n, (s, e)) for n, s, e in (rd.v_allele(i).subregions or []))
                 for i in range(rd.v_pool_size())}
    pipe = exp.recombine()
    if job.shm_rate > 0 and not CHAINS[job.chain].startswith("TCR"):
        pipe = pipe.mutate(rate=job.shm_rate)
    if job.productive_mode == ProductiveMode.constrain.value:
        pipe = pipe.productive_only()
    return pipe, v_regions, realigned


MAX_DRAWS_WITHOUT_HIT = 200_000


def productive_stream(pipe, job: Job) -> Iterable[dict[str, Any]]:
    """Records for one pair: n productive ones (filter mode) or the first n (other modes)."""
    prefix = f"{job.species}_{job.chain}_{job.shard}_"
    if job.productive_mode != ProductiveMode.filter.value:
        yield from pipe.stream_records(n=job.n, seed=job.seed, id_prefix=prefix)
        return
    kept, since_hit = 0, 0
    for rec in pipe.stream_records(n=None, seed=job.seed, id_prefix=prefix):
        if rec.get("productive"):
            kept += 1
            since_hit = 0
            yield rec
            if kept >= job.n:
                return
        else:
            since_hit += 1
            if since_hit >= MAX_DRAWS_WITHOUT_HIT:
                raise RuntimeError(f"{job.config}: no productive record in {MAX_DRAWS_WITHOUT_HIT:,} draws")


# The start of the constant region that follows a variable domain in a full chain: its first residue
# is IMGT 128 for heavy, TRA and TRG (the numbering teacher labels it so) and unnumbered for the others.
# Without these tails every synthetic row ends at the J segment, and a model trained on them learns
# that nothing follows position 127.
CONSTANT_STARTS: dict[str, list[str]] = {
    "IGH": ["ASTKGPSVFPLAPSSKSTSGGTAALGCLVK", "ASTKGPSVFPLAPCSRSTSESTAALGCLVK", "GSASAPTLFPLVSCENSPSDTSSVAVGCLA",
            "ASPTSPKVFPLSLCSTQPDGNVVIACLVQG", "AKTTPPSVYPLAPGSAAQTNSMVTLGCLVK"],
    "IGK": ["RTVAAPSVFIFPPSDEQLKSGTASVVCLLN", "RADAAPTVSIFPPSSEQLTSGGASVVCFLN"],
    "IGL": ["GQPKAAPSVTLFPPSSEELQANKATLVCLI", "GQPKSSPSVTLFPPSSEELETNKATLVCTI"],
    "TRA": ["NIQNPDPAVYQLRDSKSSDKSVCLFTDFDS", "IQNPEPAVYQLKDPRSQDSTLCLFTDFDSQ"],
    "TRB": ["EDLNKVFPPEVAVFEPSEAEISHTQKATLV", "EDLRNVTPPKVSLFEPSKAEIANKQKATLV"],
    "TRG": ["DKQLDADVSPKPTIFLPSIAETKLQKAGTY"],
    "TRD": ["SQPHTKPSVFVMKNGTNVACLVKEFYPKDI"],
}
MAX_TAIL = 30


def add_domain(rec: dict[str, Any], chain: str, tail_rate: float, profile: str) -> dict[str, Any]:
    """The variable domain's residues (FWR1..FWR4 joined) and, with chance `tail_rate`, the first
    1..MAX_TAIL residues of a constant region after it; `full_aa` is both, the sequence to number."""
    parts = [rec.get(f"{r}_aa") for r in REGIONS]
    domain = "".join(parts) if all(parts) else None
    key = zlib.crc32(str(rec.get("sequence_id", "")).encode())
    tail = ""
    if domain and tail_rate > 0 and (key % 1000) / 1000 < tail_rate and chain in CONSTANT_STARTS:
        starts = CONSTANT_STARTS[chain]
        start = starts[(key // 1000) % len(starts)]
        tail = start[: 1 + (key // 7919) % MAX_TAIL]
    rec["domain_aa"], rec["tail_aa"], rec["profile"] = domain, tail, profile
    rec["full_aa"] = domain + tail if domain else None
    return rec


def add_regions(rec: dict[str, Any], v_regions: dict[str, dict[str, tuple[int, int]]], realigned: set[str]) -> dict[str, Any]:
    """Add AIRR-style fwr1..fwr4 / cdr1..cdr3 columns to one GenAIRR record (0-based half-open internally)."""
    seq, aa, cfs = rec["sequence"], rec["sequence_aa"], rec["coding_frame_start"]
    v_allele = (rec.get("v_call") or "").split(",")[0]
    rec["v_realigned"] = v_allele in realigned
    nt: dict[str, Optional[tuple[int, int]]] = {r: None for r in REGIONS}

    sub = v_regions.get(v_allele, {})
    v_ok = bool(rec.get("v_cigar")) and rec["v_cigar"].endswith("M") and rec["v_cigar"][:-1].isdigit()
    if v_ok and sub:
        off = rec["v_sequence_start"] - rec["v_germline_start"]
        for r, key in V_REGIONS.items():
            if key in sub:
                s = max(sub[key][0] + off, rec["v_sequence_start"])
                e = min(sub[key][1] + off, rec["v_sequence_end"])
                nt[r] = (s, e) if s < e else None
    js, je = rec.get("junction_start"), rec.get("junction_end")
    if js is not None and je is not None and je - js >= 6:
        nt["cdr3"] = (js + 3, je - 3)
        if rec.get("j_sequence_end") is not None and rec["j_sequence_end"] > je - 3:
            nt["fwr4"] = (je - 3, rec["j_sequence_end"])

    for r, iv in nt.items():
        if iv is None:
            rec[r] = rec[f"{r}_aa"] = rec[f"{r}_start"] = rec[f"{r}_end"] = None
            continue
        s, e = iv
        a, b = -(-(s - cfs) // 3), (e - cfs) // 3
        rec[r] = seq[s:e]
        rec[f"{r}_aa"] = aa[a:b] if b >= a else None
        rec[f"{r}_start"], rec[f"{r}_end"] = s + 1, e
    return rec


PROGRESS_EVERY = 500  # sequences between progress messages from a worker


def _counted(stream: Iterable[dict[str, Any]], progress: Optional[Any]) -> Iterable[dict[str, Any]]:
    """Pass records through, putting the number of records yielded on `progress` (a queue) every so often."""
    pending = 0
    for rec in stream:
        yield rec
        pending += 1
        if progress is not None and pending >= PROGRESS_EVERY:
            progress.put(pending)
            pending = 0
    if progress is not None and pending:
        progress.put(pending)


def run_job(job: Job, progress: Optional[Any] = None) -> tuple[str, str, int, float, list[str]]:
    """Simulate one shard of a pair in batches; each batch becomes one Parquet part.
    `progress` is an optional queue that receives counts of sequences generated.
    Returns (species, chain, n, seconds, parts)."""
    t0 = time.perf_counter()
    pipe, v_regions, realigned = build_experiment(job)
    stream = _counted(productive_stream(pipe, job), progress)
    parts, done = [], 0
    for k in itertools.count():
        batch = list(itertools.islice(stream, job.batch_size))
        if not batch:
            break
        rows = [add_domain(add_regions(dict(r), v_regions, realigned), job.chain, job.tail_rate, job.profile)
                for r in batch]
        df = pl.DataFrame(rows, infer_schema_length=None).with_columns(
            pl.lit(job.species).alias("species"), pl.lit(job.chain).alias("chain"), pl.lit(job.config).alias("config"))
        part = Path(job.parts_dir) / f"{job.config}_{job.shard:04d}_{k:05d}.parquet"
        df.write_parquet(part)
        parts.append(str(part))
        done += len(batch)
        logger.debug(f"{job.species}/{job.chain} shard {job.shard}: {done:,}/{job.n:,}")
    return job.species, job.chain, done, time.perf_counter() - t0, parts


def check_pair(species: str, chain: str, reference: Reference, fix: bool, only_standard_frame: bool) -> Optional[str]:
    """None if the pair can be simulated, else the reason it cannot."""
    import GenAIRR as ga

    cfg = config_name(species, chain, reference)
    if cfg not in set(ga.list_configs()):
        return f"GenAIRR 2.4.0 has no {cfg} config"
    job = Job(species, chain, cfg, 1, 0, 0, 0.0, fix, only_standard_frame, ProductiveMode.constrain.value, 1, "")
    try:
        pipe, _, _ = build_experiment(job)
        pipe.compile()
    except Exception as err:  # GenAIRR raises ValueError for data problems in the bundled reference
        return f"{cfg} cannot be simulated: {str(err).splitlines()[0][:200]}"
    return None


# --------------------------------------------------------------------------------------------
# Merging parts into one file with one schema
# --------------------------------------------------------------------------------------------
def merge_parts(parts: list[str], output: Path) -> None:
    schemas = [pl.read_parquet_schema(p) for p in parts]
    unified: dict[str, pl.DataType] = {}
    for sch in schemas:
        for name, dtype in sch.items():
            have = unified.get(name)
            if have is None or have == pl.Null:
                unified[name] = dtype
            elif dtype != pl.Null and dtype != have:
                unified[name] = pl.String  # disagreeing types across pairs: keep as text
    lead = ["species", "chain", "config", "sequence_id", "v_realigned"]
    order = lead + [c for c in unified if c not in lead]
    frames = []
    for p, sch in zip(parts, schemas):
        cols = [(pl.col(c).cast(unified[c]) if c in sch else pl.lit(None, dtype=unified[c])).alias(c) for c in order]
        frames.append(pl.scan_parquet(p).select(cols))
    pl.concat(frames, how="vertical").sink_parquet(output)


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------
def _configure_logging(level: str, through_tqdm: bool = False) -> None:
    """Also run in each worker process, which does not inherit the parent's loguru setup.
    In the main process, log lines go through tqdm.write so they print above the progress bar."""
    logger.remove()
    if through_tqdm:
        logger.add(lambda msg: tqdm.write(msg, end="", file=sys.stderr), level=level.upper(), colorize=sys.stderr.isatty())
    else:
        logger.add(sys.stderr, level=level.upper())


def _drain(progress: Any, bar: tqdm) -> None:
    """Move counts from the progress queue onto the bar until a None arrives."""
    while (k := progress.get()) is not None:
        bar.update(k)


app = typer.Typer(add_completion=False, help=__doc__.split("\n\n")[0] if __doc__ else None)


@app.command()
def main(
    species: Annotated[list[Species], typer.Option("--species", "-s", case_sensitive=False,
                       help="Species; repeat the option for several, or 'all'.")] = [Species.all],
    chains: Annotated[str, typer.Option("--chains", "-c",
                      help="Comma-separated chains: IGH,IGK,IGL,TRA,TRB,TRG,TRD, or 'all'.")] = "all",
    n: Annotated[int, typer.Option("--n", "-n", min=1, help="Sequences per species x chain pair.")] = 1_000_000,
    output: Annotated[Path, typer.Option("--output", "-o", help="Output .parquet file.")] = Path("output.parquet"),
    strict: Annotated[bool, typer.Option("--strict", help="Fail if any requested pair is unavailable.")] = False,
    reference: Annotated[Reference, typer.Option(case_sensitive=False,
                         help="Germline set; ogrdb/extended exist for human antibody chains only.")] = Reference.imgt,
    shm_rate: Annotated[float, typer.Option(min=0.0, max=0.5,
                        help="Somatic hypermutation rate for antibody chains (0 = naive). TCRs are never mutated.")] = 0.05,
    seed: Annotated[int, typer.Option(help="Base seed; each pair gets its own seed derived from it.")] = 2026,
    fix: Annotated[bool, typer.Option("--fix/--no-fix", help="Repair missing V anchors (recommended).")] = True,
    only_standard_frame: Annotated[bool, typer.Option(
        help="Use only V alleles whose germline is already in the standard IMGT frame "
             "(exact FR/CDR boundaries, fewer alleles and pairs).")] = False,
    productive_mode: Annotated[ProductiveMode, typer.Option(case_sensitive=False,
        help="filter: simulate freely and keep productive records (exact, 1.2-3.6x faster); "
             "constrain: GenAIRR's productive_only(); none: keep all records.")] = ProductiveMode.filter,
    batch_size: Annotated[int, typer.Option(min=1, help="Sequences held in memory per worker at once.")] = 100_000,
    shard_size: Annotated[int, typer.Option(min=1,
        help="Each pair is split into shards of this many sequences (own seed each), so slow pairs "
             "spread over workers. The output depends on it: keep it fixed to reproduce a file.")] = 250_000,
    workers: Annotated[int, typer.Option(min=1, help="Shards simulated in parallel (processes).")] = 1,
    profile: Annotated[Profile, typer.Option(case_sensitive=False,
        help="cow_ultralong / vhh: simulate that special heavy-chain population only (sets species and chain; "
             "needs --fix). Output carries `profile`.")] = Profile.none,
    tail_rate: Annotated[float, typer.Option(min=0.0, max=1.0,
        help="Share of the sequences that get the first 1-30 residues of a constant region after the "
             "variable domain (columns `tail_aa`, `full_aa`); 0 = none.")] = 0.0,
    log_level: Annotated[str, typer.Option(help="loguru level: DEBUG, INFO, WARNING, ...")] = "INFO",
    progress_bar: Annotated[bool, typer.Option("--progress/--no-progress",
        help="tqdm bar of sequences generated (hidden automatically when stderr is not a terminal).")] = True,
) -> None:
    _configure_logging(log_level, through_tqdm=True)

    if output.suffix != ".parquet":
        raise typer.BadParameter("must end in .parquet", param_hint="--output")
    if profile is not Profile.none:
        if not fix:
            raise typer.BadParameter("a profile restricts the repaired config", param_hint="--profile")
        profile_species, profile_chain, _, _ = PROFILES[profile.value]
        species, chains = [Species(profile_species)], profile_chain
    chain_list = parse_chains(chains)
    species_list = [s.value for s in Species if s is not Species.all] if Species.all in species \
        else list(dict.fromkeys(s.value for s in species))

    pairs = list(itertools.product(species_list, chain_list))
    logger.info(f"{len(pairs)} species x chain pairs requested ({len(species_list)} species x {len(chain_list)} chains)")
    available, problems = [], []
    for sp, ch in pairs:
        reason = check_pair(sp, ch, reference, fix, only_standard_frame)
        (problems.append((sp, ch, reason)) if reason else available.append((sp, ch)))
    for sp, ch, reason in problems:
        (logger.error if strict else logger.warning)(f"unavailable {sp}/{ch}: {reason}")
    if problems and strict:
        logger.error(f"--strict: {len(problems)} of {len(pairs)} pairs unavailable, nothing written")
        raise typer.Exit(code=1)
    if not available:
        logger.error("no requested pair can be simulated, nothing written")
        raise typer.Exit(code=1)

    output.parent.mkdir(parents=True, exist_ok=True)
    parts_dir = output.parent / f".{output.stem}_parts"
    shutil.rmtree(parts_dir, ignore_errors=True)
    parts_dir.mkdir()
    jobs = []
    for sp, ch in available:
        for shard, start in enumerate(range(0, n, shard_size)):
            jobs.append(Job(sp, ch, config_name(sp, ch, reference), min(shard_size, n - start),
                            (seed * 1_000_003 + zlib.crc32(f"{sp}/{ch}/{shard}".encode())) % 2**31, shard,
                            shm_rate, fix, only_standard_frame, productive_mode.value, batch_size, str(parts_dir),
                            profile.value, tail_rate))
    # longest first: antibody heavy chains are the slowest, start them early
    jobs.sort(key=lambda j: (j.chain != "IGH", not j.chain.startswith("IG"), -j.n))
    logger.info(f"simulating {len(available)} pairs x {n:,} sequences ({len(jobs)} shards) with {workers} worker(s)")

    t0, parts = time.perf_counter(), []
    bar = tqdm(total=sum(j.n for j in jobs), unit="seq", unit_scale=True, desc="sequences", smoothing=0.05,
               dynamic_ncols=True, disable=None if progress_bar else True)
    manager = mp.get_context("spawn").Manager() if workers > 1 else None
    progress = manager.Queue() if manager else queue.Queue()
    drainer = threading.Thread(target=_drain, args=(progress, bar), daemon=True)
    drainer.start()
    pool = None
    try:
        if workers == 1:
            results = (run_job(j, progress) for j in jobs)
        else:
            pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                       initializer=_configure_logging, initargs=(log_level,))
            results = (f.result() for f in as_completed([pool.submit(run_job, j, progress) for j in jobs]))
        shards_done = 0
        for sp, ch, done, secs, p in results:
            parts += p
            shards_done += 1
            bar.set_postfix_str(f"shards {shards_done}/{len(jobs)}")
            logger.debug(f"{sp}/{ch} shard: {done:,} sequences in {secs:.1f} s ({done / max(secs, 1e-9):,.0f}/s)")
        progress.put(None)
        drainer.join()
        bar.close()
        logger.info(f"merging {len(parts)} parts into {output}")
        merge_parts(sorted(parts), output)
    finally:
        if drainer.is_alive():
            progress.put(None)
            drainer.join(timeout=5)
        bar.close()
        if pool is not None:
            pool.shutdown(cancel_futures=True)
        if manager is not None:
            manager.shutdown()
        shutil.rmtree(parts_dir, ignore_errors=True)
    total = pl.scan_parquet(output).select(pl.len()).collect().item()
    logger.success(f"wrote {total:,} sequences from {len(available)} pairs to {output} in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    app()
