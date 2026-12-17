# /// script
# requires-python = ">=3.13"
# dependencies = ["anarcii==2.0.8", "torch>=2.6"]
# ///

"""The single-pass NAT against alignment, immunum's ANARCII port and the ANARCII package.

Usage, from a checkout whose Python extension is built with the `anarcii` feature
(`maturin develop --release`):

    python benches/nat_benchmark.py [--family antibody|tcr|vnar|all] [--reads N] [--no-package]

Accuracy is scored on the reference numberings of `fixtures/validation` (IMGT), the
way benches/anarcii_accuracy.py scores them: a residue is right when it gets the
reference's label, a sequence is exact when all its residues are. The methods are

- `alignment`: immunum's default Needleman-Wunsch alignment ("naive immunum");
- `anarcii port`: immunum's port of the ANARCII seq2seq model (`burn_*`), with
  min_confidence 0 so that every sequence it numbers is compared;
- `nat`: the single-pass model with its Viterbi decode (`method="nat"`), min_confidence 0;
- `anarcii pkg`: the ANARCII Python package itself, accuracy mode, on the CPU.

Speed is ms per sequence on one core: immunum one sequence per call, the package in
one batched call (its per-call model load excluded by the batch).
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import immunum  # noqa: E402

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "validation"

# family -> (annotator chains, package seq_type, burn method, [(display, file)])
FAMILIES = {
    "antibody": (["ig"], "antibody", "burn_antibody",
                 [("heavy", "ab_H_imgt.csv"), ("kappa", "ab_K_imgt.csv"), ("lambda", "ab_L_imgt.csv")]),
    "tcr": (["tcr"], "tcr", "burn_tcr",
            [("alpha", "tcr_A_imgt.csv"), ("beta", "tcr_B_imgt.csv"),
             ("gamma", "tcr_G_imgt.csv"), ("delta", "tcr_D_imgt.csv")]),
    "vnar": (["IGH"], "shark", "burn_vnar", [("VNAR", "vnar_imgt.csv")]),
}


def reference(filename):
    with (FIXTURES / filename).open(newline="") as table:
        reader = csv.reader(table)
        labels = next(reader)[3:]
        return [
            (fields[1], [(label, field) for label, field in zip(labels, fields[3:]) if field])
            for fields in reader
        ]


def score(numberings, rows, wildcard_x):
    """(residues, right, exact, refused) for one numbering (label -> residue) per row."""
    residues = right = exact = refused = 0
    for got, (_sequence, expected) in zip(numberings, rows):
        refused += got is None
        got = got or {}
        correct = sum(
            1 for label, residue in expected
            if got.get(label) == residue or (wildcard_x and residue == "X" and label in got)
        )
        residues += len(expected)
        right += correct
        exact += correct == len(expected)
    return residues, right, exact, refused


def immunum_numberings(annotator, rows):
    out = []
    for sequence, _ in rows:
        result = annotator.number(sequence)
        out.append(result.numbering if result.error is None else None)
    return out


def package_numberings(package, rows):
    result = package.number({f"s{i}": sequence for i, (sequence, _) in enumerate(rows)})
    out = []
    for i in range(len(rows)):
        entry = result[f"s{i}"]
        if entry.get("error") or not entry.get("numbering"):
            out.append(None)
            continue
        numbering = {}
        for (position, insertion), residue in entry["numbering"]:
            if residue != "-":
                numbering[f"{position}{insertion.strip()}"] = residue
        out.append(numbering)
    return out


def timed(function, repeats):
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        best = min(best, time.perf_counter() - start)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=[*FAMILIES, "all"], default="all")
    parser.add_argument("--reads", type=int, default=200, help="sequences timed per family")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--no-package", action="store_true", help="skip the ANARCII Python package")
    args = parser.parse_args()

    package_cls = None
    if not args.no_package:
        import torch
        from anarcii import Anarcii

        torch.set_num_threads(1)
        package_cls = Anarcii
    families = list(FAMILIES) if args.family == "all" else [args.family]
    methods = ["alignment", "anarcii port", "nat"] + ([] if args.no_package else ["anarcii pkg"])

    accuracy_row = "{:10} {:>6} " + " {:>15}" * len(methods) + "   " + " {:>15}" * len(methods)
    print("accuracy on fixtures/validation (IMGT), residues right | sequences exact")
    print(accuracy_row.format("chain", "n", *methods, *methods))
    speed_rows = []
    for family in families:
        chains, seq_type, burn, files = FAMILIES[family]
        annotators = {
            "alignment": immunum.Annotator(chains, "imgt"),
            "anarcii port": immunum.Annotator(chains, "imgt", min_confidence=0.0, method=burn),
            "nat": immunum.Annotator(chains, "imgt", min_confidence=0.0, method="nat"),
        }
        package = (
            package_cls(seq_type=seq_type, mode="accuracy", batch_size=32, cpu=True, verbose=False, low_score_warn=False)
            if package_cls
            else None
        )
        totals = {m: [0, 0, 0, 0] for m in methods}
        count = 0
        for name, filename in files:
            rows = reference(filename)
            cells = {}
            for method in methods:
                numberings = (
                    package_numberings(package, rows)
                    if method == "anarcii pkg"
                    else immunum_numberings(annotators[method], rows)
                )
                cells[method] = score(numberings, rows, wildcard_x=family == "vnar")
                totals[method] = [a + b for a, b in zip(totals[method], cells[method])]
            count += len(rows)
            print(accuracy_row.format(
                name, len(rows),
                *(f"{100 * cells[m][1] / cells[m][0]:.3f}%" for m in methods),
                *(f"{100 * cells[m][2] / len(rows):.2f}%" for m in methods),
            ))
        if len(files) > 1:
            print(accuracy_row.format(
                f"all {family}", count,
                *(f"{100 * totals[m][1] / totals[m][0]:.3f}%" for m in methods),
                *(f"{100 * totals[m][2] / count:.2f}%" for m in methods),
            ))
        refused = {m: totals[m][3] for m in methods if totals[m][3]}
        if refused:
            print(f"  refused sequences ({family}): {refused}")

        # Speed: the first `reads` reference sequences of the family, cycled.
        pool = [sequence for _, filename in files for sequence, _ in reference(filename)]
        sequences = (pool * (args.reads // len(pool) + 1))[: args.reads]
        times = {}
        for method in methods:
            if method == "anarcii pkg":
                batch = {f"s{i}": s for i, s in enumerate(sequences)}
                times[method] = timed(lambda: package.number(batch), args.repeats) / len(sequences)
            else:
                annotator = annotators[method]
                annotator.number(sequences[0])  # loads the model
                times[method] = timed(lambda: [annotator.number(s) for s in sequences], args.repeats) / len(sequences)
        speed_rows.append((family, times))

    print("\nspeed, ms per sequence on one core (immunum one sequence per call; package batched)")
    speed_row = "{:10} " + " {:>14}" * len(methods)
    print(speed_row.format("family", *methods))
    for family, times in speed_rows:
        print(speed_row.format(family, *(f"{1000 * times[m]:.2f}" for m in methods)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
