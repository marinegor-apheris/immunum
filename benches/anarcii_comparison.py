# /// script
# requires-python = ">=3.13"
# dependencies = [
#   "anarcii==2.0.8",
# ]
# ///

"""The two immunum methods against the ANARCII Python package, on the same sequences.

Usage, from a checkout whose Python extension is built (`task build`):

    uv run benches/anarcii_comparison.py

Everything runs on one core of the CPU. immunum is measured through its Python
interface and numbers one sequence per call. The ANARCII package runs the
antibody model of its "accuracy" mode, which is the model immunum ports, with
one thread: once with its sequences one at a time, as immunum does, and once
with its default batch size.

The package loads its model again on every `number` call, so the time of one
call is the load plus its sequences. Calls with one sequence and with 21 copies
of it tell the two apart.
"""

import json
import sys
import time
from pathlib import Path

import anarcii
from anarcii import Anarcii

# The extension module built in the checkout this script belongs to
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import immunum  # noqa: E402

FASTA = REPO / "fixtures" / "SRR_HKL_10k.fasta"
GOLDEN = REPO / "fixtures" / "anarcii_golden.jsonl"

# How many reads of the FASTA are numbered, as in benches/anarcii_benchmark.rs
READS = 200
# ANARCII's default batch size
BATCH_SIZE = 32


def timed(function, repeats):
    """The mean and the shortest time of `repeats` calls of `function`, in seconds."""
    total, shortest = 0.0, float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        seconds = time.perf_counter() - start
        total += seconds
        shortest = min(shortest, seconds)
    return total / repeats, shortest


def chains():
    """One heavy, one kappa and one lambda chain, as the golden file holds them."""
    wanted = {"heavy": "H0", "kappa": "K0", "lambda": "L0"}
    found = {}
    for line in GOLDEN.read_text().splitlines():
        record = json.loads(line)
        for name, golden in wanted.items():
            if record["name"] == golden:
                found[name] = record["sequence"]
    return found


def reads():
    """The first `READS` sequences of the FASTA fixture."""
    sequences = []
    with FASTA.open() as fasta:
        for line in fasta:
            if not line.startswith(">"):
                sequences.append(line.strip())
            if len(sequences) == READS:
                break
    return sequences


def immunum_times(sequences):
    """Seconds per call for each chain, and for the reads, with each method."""
    alignment = immunum.Annotator(["ig"], "imgt", min_confidence=0.0)
    model = immunum.Annotator(["ig"], "imgt", min_confidence=0.0, method="anarcii_antibody")

    times = {}
    # The first call also loads the model into memory
    times["first call, which loads the model"] = timed(
        lambda: model.number(sequences["heavy"]), 1
    )[0]
    for name, sequence in sequences.items():
        alignment.number(sequence)
        model.number(sequence)
        times[f"alignment, {name} chain"] = timed(
            lambda: alignment.number(sequence), 300
        )[0]
        times[f"model, {name} chain"] = timed(lambda: model.number(sequence), 20)[0]

    def number_reads(annotator):
        for sequence in reads():
            annotator.number(sequence)

    times["alignment, reads"] = timed(lambda: number_reads(alignment), 5)[0]
    times["model, reads"] = timed(lambda: number_reads(model), 3)[0]
    return times


def anarcii_times(sequences):
    """Seconds per sequence for each chain, and for the reads, from the package."""

    def package(batch_size):
        return Anarcii(
            seq_type="antibody",
            mode="accuracy",
            batch_size=batch_size,
            cpu=True,
            ncpu=1,
            verbose=False,
            low_score_warn=False,
        )

    def numbered(runner, batch):
        return runner.number(
            {str(index): sequence for index, sequence in enumerate(batch)}
        )

    times = {}
    single = package(1)
    for name, sequence in sequences.items():
        one, _ = timed(lambda: numbered(single, [sequence]), 5)
        twenty_one, _ = timed(lambda: numbered(single, [sequence] * 21), 3)
        times[f"one at a time, {name} chain"] = (twenty_one - one) / 20

    for batch_size in (1, BATCH_SIZE):
        runner = package(batch_size)
        batch = reads()
        numbered(runner, batch)
        times[f"batch of {batch_size}, reads"] = timed(
            lambda: numbered(runner, batch), 3
        )[0]
    return times


def duration(seconds):
    """A time for the table: microseconds or milliseconds below a second, else seconds."""
    if seconds < 0.001:
        return f"{seconds * 1_000_000:,.0f} µs"
    if seconds < 1:
        return f"{seconds * 1000:,.1f} ms"
    return f"{seconds:,.2f} s"


def main():
    sequences = chains()
    print(f"immunum {immunum.__version__}, ANARCII {anarcii.__version__}, one core\n")

    immunum_seconds = immunum_times(sequences)
    anarcii_seconds = anarcii_times(sequences)

    row = "{:14}  {:>12}  {:>12}  {:>18}  {:>18}"
    print(
        row.format(
            "", "alignment", "model", "ANARCII", f"ANARCII, batches of {BATCH_SIZE}"
        )
    )
    print(row.format("", "", "", "one at a time", ""))
    for name in sequences:
        print(
            row.format(
                f"{name} chain",
                duration(immunum_seconds[f"alignment, {name} chain"]),
                duration(immunum_seconds[f"model, {name} chain"]),
                duration(anarcii_seconds[f"one at a time, {name} chain"]),
                "",
            )
        )
    print(
        row.format(
            f"{READS} reads",
            duration(immunum_seconds["alignment, reads"]),
            duration(immunum_seconds["model, reads"]),
            duration(anarcii_seconds["batch of 1, reads"]),
            duration(anarcii_seconds[f"batch of {BATCH_SIZE}, reads"]),
        )
    )
    print(
        "\nThe model's first call also loads it into memory: "
        f"{duration(immunum_seconds['first call, which loads the model'])}."
    )


if __name__ == "__main__":
    main()
