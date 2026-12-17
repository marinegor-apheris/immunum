"""Combine the four teacher-numbering outputs and check them. Run after teacher_all_done.flag exists.

Usage: python scripts/assemble_teacher.py [--data data] [--report data/teacher_report.txt]

1. Concatenates teacher_anarcii{0,1,2}.parquet and teacher_immunum.parquet into teacher_numbering.parquet
   (streamed, nothing held in memory) and checks the row count against corpus_v2.parquet.
2. Reports rows per chain / species / teacher / reason / ok.
3. Re-numbers a random sample of the ANARCII rows with ANARCII's default settings (batch size 32, no MPS,
   one process) and compares the positions with the cache, to show that batch size and MPS don't change results.
"""

import argparse
from pathlib import Path

import polars as pl

from scripts.teacher_numbering import FAMILY, positions_from  # noqa: F401  (same parsing as the cache)

PARTS = ["teacher_anarcii0", "teacher_anarcii1", "teacher_anarcii2", "teacher_immunum"]
SAMPLE = {"anarcii-antibody": 3000, "anarcii-tcr": 3000, "anarcii-shark": 941}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--report", type=Path, default=Path("data/teacher_report.txt"))
    ap.add_argument("--sample-scale", type=float, default=1.0, help="scale the consistency-check sample sizes (testing)")
    args = ap.parse_args()
    out = args.data / "teacher_numbering.parquet"
    lines: list[str] = []

    pl.scan_parquet([args.data / f"{p}.parquet" for p in PARTS]).sink_parquet(out, compression="zstd")
    n = pl.scan_parquet(out).select(pl.len()).collect().item()
    expected = pl.scan_parquet(args.data / "corpus_v2.parquet").select(pl.len()).collect().item()
    lines.append(f"rows: {n:,} (corpus_v2: {expected:,}) -> {'OK' if n == expected else 'MISMATCH'}")
    table = (pl.scan_parquet(out).group_by("chain", "species", "teacher", "reason", "ok").len()
             .sort("chain", "species", "teacher", "reason", "ok").collect(engine="streaming"))
    with pl.Config(tbl_rows=200, tbl_width_chars=200):
        lines.append(str(table))

    # consistency check against ANARCII defaults
    from anarcii import Anarcii

    total_bad = 0
    for teacher, size in SAMPLE.items():
        kind = teacher.removeprefix("anarcii-")
        rows = (pl.scan_parquet(out).filter((pl.col("teacher") == teacher) & pl.col("ok"))
                .select("sequence", "positions").collect(engine="streaming"))
        rows = rows.sample(min(max(int(size * args.sample_scale), 1), rows.height), seed=0).to_dicts()
        model = Anarcii(seq_type=kind, mode="accuracy", batch_size=32, verbose=False)  # defaults, no MPS
        res = model.number({str(i): r["sequence"] for i, r in enumerate(rows)})
        bad = []
        for i, r in enumerate(rows):
            x = res.get(str(i)) or {}
            items = [(f"{p[0]}{p[1].strip()}", aa) for p, aa in (x.get("numbering") or []) if aa != "-"]
            pos = positions_from(r["sequence"], items, x["query_start"]) if items else None
            if pos != r["positions"]:
                bad.append(r["sequence"])
        total_bad += len(bad)
        lines.append(f"consistency {teacher}: {len(rows)} re-numbered at batch 32 / no MPS, {len(bad)} differ"
                     + (f"; first: {bad[:3]}" if bad else ""))
    lines.append(f"consistency total differing: {total_bad}")
    args.report.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
