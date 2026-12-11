"""Speed of the model methods, native Python and through Polars.

Usage, from a checkout whose Python extension is built (`task build`):

    uv run benches/model_speed.py                 # 200 sequences per family
    uv run benches/model_speed.py --reads 1000
    POLARS_MAX_THREADS=1 uv run benches/model_speed.py --reads 200

Every method numbers the same sequences one at a time (native) and then, for
the model methods, as one Polars expression over a frame of them, so Polars'
own thread pool is the only parallelism. Timing is the best of two runs after
a warm-up call, so the model's load time is reported separately from the
per-sequence time. Everything runs at `min_confidence=0.0`: the score does not
change the model's work.
"""

import argparse
import csv
import os
import time
from pathlib import Path

import immunum
import immunum.polars as imp
import polars as pl

REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / "fixtures" / "validation"

# family -> (annotator chains, accuracy method, speed method or None, sequences)
def sequences_for(family, reads):
    if family == "antibody":
        sequences = []
        with (REPO / "fixtures" / "SRR_HKL_10k.fasta").open() as fasta:
            for line in fasta:
                if not line.startswith(">"):
                    sequences.append(line.strip())
                if len(sequences) >= reads:
                    break
        return sequences
    if family == "tcr":
        sequences = []
        for chain in "ABGD":
            with (FIXTURES / f"tcr_{chain}_imgt.csv").open(newline="") as table:
                reader = csv.reader(table)
                next(reader)
                sequences.extend(row[1] for row in reader)
        return (sequences * (reads // len(sequences) + 1))[:reads]
    # vnar: only 22 distinct sequences exist; cycle them.
    with (FIXTURES / "vnar_imgt.csv").open(newline="") as table:
        reader = csv.reader(table)
        next(reader)
        sequences = [row[1] for row in reader]
    return (sequences * (reads // len(sequences) + 1))[:reads]


FAMILIES = {
    "antibody": (["ig"], "burn_antibody", "burn_antibody_speed", "anarcii_antibody"),
    "tcr": (["tcr"], "burn_tcr", "burn_tcr_speed", "anarcii_tcr"),
    "vnar": (["IGH"], "burn_vnar", None, "anarcii_vnar"),
}


def best_time(function, repeats=2):
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        best = min(best, time.perf_counter() - start)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reads", type=int, default=200)
    args = parser.parse_args()

    print(f"polars threads: {os.environ.get('POLARS_MAX_THREADS', 'default')}")
    row = "{:28} {:>14} {:>14} {:>14}"
    print(row.format("family / method", "native", "polars", "speedup"))
    print(row.format("", "ms/sequence", "ms/sequence", "polars/native"))

    for family, (chains, accuracy, speed, anarcii_accuracy) in FAMILIES.items():
        sequences = sequences_for(family, args.reads)
        methods = ["alignment", accuracy] + ([speed] if speed else []) + [anarcii_accuracy]
        frame = pl.DataFrame({"sequence": sequences})
        for method in methods:
            start = time.perf_counter()
            annotator = immunum.Annotator(
                chains, "imgt", min_confidence=0.0, method=method
            )
            annotator.number(sequences[0])  # warm up; loads the model if any
            load_ms = (time.perf_counter() - start) * 1000

            def native(ann=annotator):
                for sequence in sequences:
                    ann.number(sequence)

            native_seconds = best_time(native)
            native_ms = 1000 * native_seconds / len(sequences)

            polars_ms = speedup = None
            if method != "alignment":
                def via_polars(m=method):
                    frame.select(
                        imp.number(
                            "sequence",
                            chains=chains,
                            scheme="imgt",
                            min_confidence=0.0,
                            method=m,
                        )
                    )

                polars_seconds = best_time(via_polars)
                polars_ms = 1000 * polars_seconds / len(sequences)
                speedup = native_seconds / polars_seconds

            print(
                row.format(
                    f"{family} / {method}",
                    f"{native_ms:.3f}",
                    f"{polars_ms:.3f}" if polars_ms is not None else "-",
                    f"{speedup:.1f}x" if speedup is not None else "-",
                )
            )
            print(f"{'':28} first call (incl. load): {load_ms:.1f} ms")


if __name__ == "__main__":
    main()
