"""Cache IMGT teacher numbering for the antigen-receptor corpus.

Usage:  python scripts/teacher_numbering.py corpus.parquet [more.parquet ...] --out teacher_numbering.parquet

Input columns: sequence, chain (igh igk igl tca tcb tcg tcd vnar), species, source. One row per sequence.
Output, one row per input row (`positions` is aligned to `sequence`):

    positions    space-separated IMGT position per residue ("1 2 3 ... 111A 111 ..."), "." = not numbered
    teacher      none (too-short) | immunum | anarcii-antibody | anarcii-tcr | anarcii-shark
    reason       why this teacher: default | route (camelid IGH, TRA, VNAR) | too-short (CDR3-only, no numbering) | fallback-error | fallback-low-confidence
    teacher_chain / score / query_start / query_end   the teacher's own chain call, score and numbered span
    label_chain_match   the teacher's chain call agrees with the corpus label
    ok           numbering found and every numbered residue checked against the sequence

Routing (see README of the corpus): naive immunum (its Polars plugin, auto-detects all chains, no hint from the
label) for
everything except
  * camelid and bovine IGH (camel, alpaca, cow; immunum stops at IMGT 105 on bovine ultralong CDR3s): immunum was validated on human and mouse only and its nanobody segments
    differ most from ANARCI's -> ANARCII "antibody" model. NOT the "vhh" seq_type: ANARCII aliases that to
    its shark model.
  * TRG: immunum stops at IMGT 127 on TRG with a constant region after it (92k of 95k GenAIRR rows), where ANARCII numbers the
    first constant-region residue 128 -> ANARCII "tcr" model.
  * TRA: immunum's weakest benchmark row (88% of sequences exactly right) and it calls 53% of 300 OTS human
    TRA sequences TRD where ANARCII's TCR model calls all of them TRA -> ANARCII "tcr" model.
  * VNAR: immunum has no VNAR consensus -> ANARCII "shark" model.
  * anything immunum fails on or numbers below FALLBACK_CONFIDENCE -> ANARCII, model by chain family.
ANARCII has no species argument; it is run in accuracy mode with the model of the chain family: antibody (IG),
tcr (TR) or shark (VNAR). Sequences under MIN_DOMAIN residues are not numbered by either tool.
"""

import argparse
import hashlib
from pathlib import Path

import polars as pl

FALLBACK_CONFIDENCE = 0.5
ANARCII_ROUTE = {("igh", "camel"), ("igh", "alpaca"), ("igh", "cow")}  # (chain, species); chains in ANARCII_CHAINS: any species
ANARCII_CHAINS = {"vnar", "tca", "tcg"}
MIN_DOMAIN = 50  # both tools refuse shorter input (CDR3-only rows)
CHUNK = 100_000


def positions_from(seq: str, items: list[tuple[str, str]], start: int) -> str | None:
    """Per-residue positions from (position, residue) pairs, or None if a residue doesn't match `seq`."""
    out = ["."] * len(seq)
    i = start
    for pos, aa in items:
        if i >= len(seq) or (seq[i] != aa and aa != "X"):  # ANARCII writes B, Z, J, ... as X
            return None
        out[i] = pos
        i += 1
    return " ".join(out)


def immunum_exprs(annotator) -> tuple[pl.Expr, list[pl.Expr]]:
    """(numbering struct expr `n`, output exprs) for immunum's Polars plugin: multithreaded Rust, no per-sequence Python.

    Output: `positions` (one token per residue, "." where unnumbered), `ok` (no error and the numbered residues are
    exactly the sequence's slice query_start..query_end, which is inclusive), chain, score, span and error.
    Limit the threads with POLARS_MAX_THREADS when sharing the machine.
    """
    import immunum.polars as imp

    num = imp.number("sequence", annotator=annotator).alias("n")
    n = pl.col("n")
    qs, qe = n.struct.field("query_start"), n.struct.field("query_end")
    length = pl.col("sequence").str.len_chars()
    mid = n.struct.field("numbering").list.eval(pl.element().struct.field("position"))
    residues = n.struct.field("numbering").list.eval(pl.element().struct.field("residue")).list.join("")
    positions = pl.concat_list(
        pl.lit(".").repeat_by(qs), mid, pl.lit(".").repeat_by(length.cast(pl.Int64) - qe.cast(pl.Int64) - 1)
    ).list.join(" ")
    matches = residues == pl.col("sequence").str.slice(qs, qe - qs + 1)
    return num, [
        positions.alias("positions"),
        (n.struct.field("error").is_null() & matches.fill_null(False)).alias("ok"),
        n.struct.field("chain").alias("teacher_chain"),
        n.struct.field("confidence").cast(pl.Float64).alias("score"),
        qs.alias("query_start"),
        qe.alias("query_end"),
        pl.coalesce(n.struct.field("error"), pl.when(~matches.fill_null(False)).then(pl.lit("residue mismatch"))).alias("error"),
    ]


def immunum_numbering(sequences: pl.Series, annotator) -> pl.DataFrame:
    num, outs = immunum_exprs(annotator)
    return pl.DataFrame({"sequence": sequences}).select("sequence", num).select(outs)


def run_anarcii(model, seqs: list[str]) -> list[dict]:
    res = model.number({str(i): s for i, s in enumerate(seqs)})
    out = []
    for i, s in enumerate(seqs):
        r = res.get(str(i)) or {}
        items = [(f"{p[0]}{p[1].strip()}", aa) for p, aa in (r.get("numbering") or []) if aa != "-"]
        if not items or r.get("error"):
            out.append({"ok": False, "error": r.get("error") or "no numbering"})
            continue
        pos = positions_from(s, items, r["query_start"])
        out.append({"ok": pos is not None, "positions": pos, "teacher_chain": r["chain_type"], "score": r["score"],
                    "query_start": r["query_start"], "query_end": r["query_end"],
                    "error": None if pos else "residue mismatch"})
    return out


FAMILY = {"igh": "antibody", "igk": "antibody", "igl": "antibody", "tca": "tcr", "tcb": "tcr", "tcg": "tcr",
          "tcd": "tcr", "vnar": "shark"}
LABEL_TO_CHAIN = {"igh": "H", "igk": "K", "igl": "L", "tca": "A", "tcb": "B", "tcg": "G", "tcd": "D", "vnar": "H"}


SCHEMA = {  # pinned so every part has the same dtypes, also when a column is empty in a chunk
    "sequence": pl.String, "chain": pl.String, "species": pl.String, "source": pl.String, "seq_id": pl.String,
    "teacher": pl.String, "reason": pl.String, "ok": pl.Boolean, "error": pl.String, "positions": pl.String,
    "teacher_chain": pl.String, "score": pl.Float64, "query_start": pl.Int64, "query_end": pl.Int64,
    "label_chain_match": pl.Boolean,
}


def part_ok(path: Path) -> bool:
    """A finished part: readable and not empty (a crash mid-write must not count as done)."""
    try:
        return pl.scan_parquet(path).select(pl.len()).collect().item() > 0
    except Exception:
        return False


def number_chunk(rows: list[dict], annotator, model) -> list[dict]:
    """Teacher numbering for one chunk of rows (dicts with sequence, chain, species, source, seq_id)."""
    res: list[dict | None] = [None] * len(rows)
    how = ["default"] * len(rows)
    teacher = ["immunum"] * len(rows)
    # 1. too short for either tool, or routed straight to ANARCII
    for i, r in enumerate(rows):
        if len(r["sequence"]) < MIN_DOMAIN:
            how[i], teacher[i] = "too-short", "none"
            res[i] = {"ok": False, "error": f"shorter than {MIN_DOMAIN} residues"}
        elif r["chain"] in ANARCII_CHAINS or (r["chain"], r["species"]) in ANARCII_ROUTE:
            how[i] = "route"
    # 2. immunum on the rest
    rest = [i for i in range(len(rows)) if how[i] == "default"]
    if rest:
        numbered = immunum_numbering(pl.Series([rows[i]["sequence"] for i in rest], dtype=pl.String), annotator)
        for i, r in zip(rest, numbered.to_dicts()):
            res[i] = r
            if not r["ok"]:
                how[i] = "fallback-error"
            elif (r["score"] or 0) < FALLBACK_CONFIDENCE:
                how[i] = "fallback-low-confidence"
    # 3. ANARCII for routed rows and fallbacks, one model per chain family
    todo: dict[str, list[int]] = {}
    for i, h in enumerate(how):
        if h not in ("default", "too-short"):
            todo.setdefault(FAMILY[rows[i]["chain"]], []).append(i)
    for kind, idx in todo.items():
        for i, r in zip(idx, run_anarcii(model(kind), [rows[i]["sequence"] for i in idx])):
            if how[i].startswith("fallback") and not r["ok"] and res[i] and res[i]["ok"]:
                continue  # ANARCII no better; keep immunum's low-confidence numbering
            res[i] = r
            teacher[i] = f"anarcii-{kind}"
    out = []
    for r, row, t, h in zip(res, rows, teacher, how):
        r = r or {"ok": False, "error": "not run"}
        out.append({**row, "teacher": t, "reason": h, "ok": r["ok"], "error": r.get("error"),
                    "positions": r.get("positions"), "teacher_chain": r.get("teacher_chain"),
                    "score": r.get("score"), "query_start": r.get("query_start"), "query_end": r.get("query_end"),
                    "label_chain_match": r.get("teacher_chain") == LABEL_TO_CHAIN[row["chain"]]})
    return out


def _seq_id(batch: pl.Series) -> pl.Series:
    return pl.Series([hashlib.md5(x.encode()).hexdigest()[:16] for x in batch], dtype=pl.String)


def run_lazy(source: pl.LazyFrame, out: Path, annotator, model) -> None:
    """Whole-table lazy pipeline: immunum is one streaming query, only the (small) ANARCII share runs in Python.

    1. lazy: scan -> immunum number -> sink_parquet (streaming, never materialised; out.stage1.parquet)
    2. rows under MIN_DOMAIN / routed to ANARCII (collected, expected small) and immunum fallbacks -> ANARCII
    3. lazy: stage-1 rows that stayed with immunum + the ANARCII rows -> sink_parquet(out). Row order is not kept.
    """
    default = (pl.col("sequence").str.len_chars() >= MIN_DOMAIN) & ~pl.col("chain").is_in(list(ANARCII_CHAINS)) & ~(
        (pl.col("chain") == "igh") & pl.col("species").is_in([sp for _, sp in ANARCII_ROUTE]))
    stage1 = out.with_suffix(".stage1.parquet")
    if not stage1.exists():
        num, outs = immunum_exprs(annotator)
        tmp = stage1.with_suffix(".tmp")
        (source.filter(default)
         .with_columns(num)
         .select(
             "sequence", "chain", "species", "source",
             pl.col("sequence").map_batches(_seq_id, return_dtype=pl.String, is_elementwise=True).alias("seq_id"),
             pl.lit("immunum").alias("teacher"),
             *outs)
         .with_columns(
             pl.when(~pl.col("ok")).then(pl.lit("fallback-error"))
             .when(pl.col("score").fill_null(0) < FALLBACK_CONFIDENCE).then(pl.lit("fallback-low-confidence"))
             .otherwise(pl.lit("default")).alias("reason"),
             (pl.col("teacher_chain") == pl.col("chain").replace_strict(LABEL_TO_CHAIN)).alias("label_chain_match"))
         .select(list(SCHEMA))
         .sink_parquet(tmp, compression="zstd"))
        tmp.rename(stage1)
        print("stage 1 done", flush=True)
    s1 = pl.scan_parquet(stage1).cast(SCHEMA)
    is_fb = pl.col("reason").str.starts_with("fallback")
    # ANARCII share: fallbacks (keep immunum's numbering if ANARCII is no better) + too-short/routed rows
    fb = s1.filter(is_fb).collect()
    other = source.filter(~default).collect()
    print(f"fallbacks {len(fb)}, other {len(other)}", flush=True)
    parts = []
    if len(other):
        rows = other.with_columns(pl.col("sequence").map_batches(_seq_id, return_dtype=pl.String).alias("seq_id")).to_dicts()
        parts.append(pl.DataFrame(number_chunk(rows, annotator, model), schema=SCHEMA))
    if len(fb):
        rows = fb.to_dicts()
        done: list[dict] = []
        todo: dict[str, list[int]] = {}
        for i, r in enumerate(rows):
            todo.setdefault(FAMILY[r["chain"]], []).append(i)
        for kind, idx in todo.items():
            for i, a in zip(idx, run_anarcii(model(kind), [rows[i]["sequence"] for i in idx])):
                if not a["ok"] and rows[i]["ok"]:
                    continue  # ANARCII no better; keep immunum's low-confidence numbering
                rows[i] = {**rows[i], **{k: a.get(k) for k in ("ok", "error", "positions", "teacher_chain", "score", "query_start", "query_end")},
                           "teacher": f"anarcii-{kind}"}
                rows[i]["label_chain_match"] = a.get("teacher_chain") == LABEL_TO_CHAIN[rows[i]["chain"]]
        parts.append(pl.DataFrame(rows, schema=SCHEMA))
    extra = out.with_suffix(".anarcii.parquet")
    pl.concat(parts).write_parquet(extra, compression="zstd") if parts else None
    lazies = [s1.filter(~is_fb)] + ([pl.scan_parquet(extra).cast(SCHEMA)] if parts else [])
    pl.concat(lazies).sink_parquet(out, compression="zstd")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("teacher_numbering.parquet"))
    ap.add_argument("--batch-size", type=int, default=512, help="ANARCII batch; 512 and 1024 are equally fast on an A10G and give the same numbering as 32")
    ap.add_argument("--ncpu", type=int, default=1, help="torch threads per ANARCII process (use 1 when running several)")
    ap.add_argument("--lazy", action="store_true", help="single lazy streaming query for immunum (no chunk/part files)")
    args = ap.parse_args()

    import immunum
    from anarcii import Anarcii

    models: dict[str, Anarcii] = {}

    def model(kind: str):
        if kind not in models:
            models[kind] = Anarcii(seq_type=kind, mode="accuracy", batch_size=args.batch_size, ncpu=args.ncpu, verbose=False)
        return models[kind]

    annotator = immunum.Annotator(chains=["H", "K", "L", "A", "B", "G", "D"], scheme="imgt")
    # stream the input chunk by chunk: the whole table (9.7M rows for the immunum job) is never held in memory
    source = pl.scan_parquet(args.inputs).select("sequence", "chain", "species", "source")
    if args.lazy:
        run_lazy(source, args.out, annotator, model)
        return
    total = source.select(pl.len()).collect().item()
    parts = args.out.with_suffix(".parts")
    parts.mkdir(exist_ok=True)
    for c, lo in enumerate(range(0, total, CHUNK)):
        dest = parts / f"{c:05d}.parquet"
        if dest.exists() and part_ok(dest):
            continue
        rows = source.slice(lo, CHUNK).collect().with_columns(
            pl.col("sequence").map_elements(lambda s: hashlib.md5(s.encode()).hexdigest()[:16], return_dtype=pl.String).alias("seq_id")
        ).to_dicts()
        out = number_chunk(rows, annotator, model)
        tmp = dest.with_suffix(".tmp")
        pl.DataFrame(out, schema=SCHEMA).write_parquet(tmp, compression="zstd")
        tmp.rename(dest)  # atomic: a crash leaves no half-written part
        print(f"chunk {c}: {lo + len(rows)}/{total}", flush=True)
        del rows, out
    pl.concat([pl.scan_parquet(f).cast(SCHEMA) for f in sorted(parts.glob("*.parquet"))]).sink_parquet(
        args.out, compression="zstd")  # streamed, with the pinned dtypes
    print(pl.scan_parquet(args.out).group_by("chain", "species", "teacher", "reason", "ok").len()
          .sort("chain", "species").collect(engine="streaming"))


if __name__ == "__main__":
    main()
