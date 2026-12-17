# /// script
# requires-python = ">=3.13"
# dependencies = [
#   "anarcii==2.0.8",
#   "torch>=2.6",
# ]
# ///

"""Every immunum model method against the ANARCII Python package, on the same sequences.

Usage, from a checkout whose Python extension is built (`task build`):

    uv run benches/model_package_comparison.py

Everything runs on one core of the CPU. immunum is measured through its Python
interface and numbers one sequence per call. The ANARCII package helper loads
its model again on every `number` call, so per-sequence times are measured two
ways: calls with one sequence (load plus one sequence), and one call with a
batch of `BATCH` sequences.

For each checkpoint the immunum side uses the matching `anarcii_*` method, so
the numbers compare like with like, refusals included.

Optional arguments: `--reads N` sets how many sequences the batched run
numbers (default 200); `--repeats R` repeats the timed runs and keeps the
best (default 2).
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import anarcii  # noqa: F401  (the dependency; the class is imported below)
from anarcii import Anarcii

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import immunum  # noqa: E402

VALIDATION = REPO / "fixtures" / "validation"
READS = 200
BATCH = 32
SINGLES = 5


def timed(function, repeats):
    """The shortest time of `repeats` calls of `function`, in seconds."""
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        best = min(best, time.perf_counter() - start)
    return best


def read_sequences(path, count):
    with path.open(newline="") as table:
        reader = csv.reader(table)
        next(reader)
        return [row[1] for row in reader][:count]


def first_reads(count):
    sequences = []
    with (REPO / "fixtures" / "SRR_HKL_10k.fasta").open() as fasta:
        for line in fasta:
            if not line.startswith(">"):
                sequences.append(line.strip())
            if len(sequences) >= count:
                break
    return sequences


# (package seq_type, package mode, immunum chains, immunum anarcii_* method)
MODELS = [
    ("antibody", "accuracy", ["ig"], "anarcii_antibody", "antibody"),
    ("antibody", "speed", ["ig"], "anarcii_antibody_speed", "antibody"),
    ("tcr", "accuracy", ["tcr"], "anarcii_tcr", "tcr"),
    ("tcr", "speed", ["tcr"], "anarcii_tcr_speed", "tcr"),
    ("shark", "accuracy", ["IGH"], "anarcii_vnar", "vnar"),
]


def batch_sequences(family, reads):
    if family == "antibody":
        return first_reads(reads)
    if family == "tcr":
        sequences = []
        for chain in "ABGD":
            sequences.extend(
                read_sequences(VALIDATION / f"tcr_{chain}_imgt.csv", reads)
            )
        return (sequences * (reads // len(sequences) + 1))[:reads]
    sequences = read_sequences(VALIDATION / "vnar_imgt.csv", reads)
    return (sequences * (reads // len(sequences) + 1))[:reads]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reads", type=int, default=READS)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()

    print(f"ANARCII package {anarcii.__version__}; immunum on one core, one sequence per call")
    row = "{:34} {:>16} {:>16} {:>16} {:>16}"
    print(
        row.format(
            "checkpoint",
            "package, 1 seq",
            "package, batch",
            "immunum, 1 seq",
            "immunum over reads",
        )
    )
    print(row.format("", "ms/sequence", "ms/sequence", "ms/sequence", "ms/sequence"))
    for seq_type, mode, chains, method, family in MODELS:
        sequences = batch_sequences(family, args.reads)
        singles = sequences[:SINGLES]
        name = f"{seq_type} / {mode} ({method})"
        package = Anarcii(
            seq_type=seq_type,
            mode=mode,
            batch_size=BATCH,
            cpu=True,
            verbose=False,
            low_score_warn=False,
        )

        def package_one_by_one():
            for index, sequence in enumerate(singles):
                package.number({f"s{index}": sequence})

        def package_batched():
            package.number({f"s{i}": s for i, s in enumerate(sequences)})

        package_single = timed(package_one_by_one, args.repeats) / len(singles)
        package_batch = timed(package_batched, args.repeats) / len(sequences)

        annotator = immunum.Annotator(chains, "imgt", min_confidence=0.0, method=method)
        annotator.number(singles[0])  # warm up; loads the model

        def immunum_one_by_one():
            for sequence in singles:
                annotator.number(sequence)

        def immunum_batched():
            for sequence in sequences:
                annotator.number(sequence)

        immunum_single = timed(immunum_one_by_one, args.repeats) / len(singles)
        immunum_batch = timed(immunum_batched, args.repeats) / len(sequences)
        print(
            row.format(
                name,
                f"{1000 * package_single:.1f}",
                f"{1000 * package_batch:.1f}",
                f"{1000 * immunum_single:.2f}",
                f"{1000 * immunum_batch:.2f}",
            )
        )


if __name__ == "__main__":
    main()
