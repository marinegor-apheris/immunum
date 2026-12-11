"""The numbering methods against the reference numberings in `fixtures/validation`.

Usage, from a checkout whose Python extension is built (`task build`):

    uv run benches/anarcii_accuracy.py                  # antibodies, as before
    uv run benches/anarcii_accuracy.py --family tcr
    uv run benches/anarcii_accuracy.py --family vnar

Each family's reference set is numbered under IMGT with alignment and with the
family's model methods (accuracy, and speed where ANARCII ships one), through
the `burn_*` plain aligners at `min_confidence=0` so that every sequence the
model numbers is compared. A residue is right when it gets the position the
reference gives it, and a sequence is numbered exactly when every one of its
residues is right, as immunum's own validation does. The script also counts
the sequences alignment and the accuracy model number differently, and which
of the two matches the reference on those.

The VNAR reference is ANARCII's own expected output for its 22 `shark_check`
sequences (`fixtures/validation/vnar_imgt.csv`), not an independent numbering.
It normalises residues it does not know to `X`, where immunum reports the
sequence's own letter, so for that family an `X` in the reference accepts any
residue at its label.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import immunum

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "validation"

# The IMGT regions, by the number part of a position label
REGIONS = (
    ("FR1", 1, 26),
    ("CDR1", 27, 38),
    ("FR2", 39, 55),
    ("CDR2", 56, 65),
    ("FR3", 66, 104),
    ("CDR3", 105, 117),
    ("FR4", 118, 128),
)

# family -> (annotator chains, [(chain letter, display name, reference file)],
#            accuracy method, speed method or None)
FAMILIES = {
    "antibody": (
        ["ig"],
        [
            ("H", "heavy", "ab_H_imgt.csv"),
            ("K", "kappa", "ab_K_imgt.csv"),
            ("L", "lambda", "ab_L_imgt.csv"),
        ],
        "burn_antibody",
        "burn_antibody_speed",
    ),
    "tcr": (
        ["tcr"],
        [
            ("A", "alpha", "tcr_A_imgt.csv"),
            ("B", "beta", "tcr_B_imgt.csv"),
            ("G", "gamma", "tcr_G_imgt.csv"),
            ("D", "delta", "tcr_D_imgt.csv"),
        ],
        "burn_tcr",
        "burn_tcr_speed",
    ),
    "vnar": (
        ["IGH"],
        [("H", "heavy (VNAR)", "vnar_imgt.csv")],
        "burn_vnar",
        None,
    ),
}


def percentage(part, whole):
    return f"{100 * part / whole:.4f}%"


def region(label):
    number = int("".join(character for character in label if character.isdigit()))
    for name, low, high in REGIONS:
        if low <= number <= high:
            return name
    return "past 128"


def reference(filename):
    """(header, sequence, [(position, residue)]) for each row of a reference set."""
    with (FIXTURES / filename).open(newline="") as table:
        reader = csv.reader(table)
        labels = next(reader)[3:]
        return [
            (
                fields[0],
                fields[1],
                [(label, field) for label, field in zip(labels, fields[3:]) if field],
            )
            for fields in reader
        ]


def evaluate(annotator, chains, wildcard_x=False):
    """How many residues and sequences `annotator` numbers as the reference does.

    A residue is right when the numbering gives it the label the reference gives it,
    whatever else the numbering holds; a sequence is exact when all its reference
    residues are right. With `wildcard_x`, an `X` in the reference accepts any
    residue at its label.
    """
    residues = right = exact = refused = 0
    for _header, sequence, expected in chains:
        result = annotator.number(sequence)
        if result.error is not None:
            refused += 1
        got = result.numbering if result.error is None else {}
        residues += len(expected)
        correct = sum(
            1
            for label, residue in expected
            if got.get(label) == residue
            or (wildcard_x and residue == "X" and label in got)
        )
        right += correct
        exact += correct == len(expected)
    return residues, right, exact, refused


def differences(alignment, model, chains):
    """The sequences the two methods number differently, by region and by which of
    the two matches the reference where they first differ."""
    identical = 0
    counted = Counter()
    for _header, sequence, expected in chains:
        first = alignment.number(sequence)
        second = model.number(sequence)
        first_numbering = first.numbering or {}
        second_numbering = second.numbering or {}
        if first_numbering == second_numbering:
            identical += 1
            continue
        for label, residue in expected:
            got_alignment = first_numbering.get(label)
            got_model = second_numbering.get(label)
            if got_alignment != got_model:
                who = (
                    "the model"
                    if got_model == residue
                    else "alignment"
                    if got_alignment == residue
                    else "neither"
                )
                counted[f"{who} matches the reference ({region(label)})"] += 1
                break
    return identical, counted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--family",
        choices=sorted(FAMILIES),
        default="antibody",
        help="which chain family's reference set to measure (default: antibody)",
    )
    args = parser.parse_args()

    chains_arg, chain_files, accuracy, speed = FAMILIES[args.family]
    method_names = ["alignment", "accuracy"] + (["speed"] if speed else [])
    annotators = {
        "alignment": immunum.Annotator(chains_arg, "imgt"),
        "accuracy": immunum.Annotator(
            chains_arg, "imgt", min_confidence=0.0, method=accuracy
        ),
    }
    if speed:
        annotators["speed"] = immunum.Annotator(
            chains_arg, "imgt", min_confidence=0.0, method=speed
        )

    label = {
        "alignment": "alignment",
        "accuracy": f"model ({accuracy})",
        "speed": f"model ({speed})",
    }
    totals = {name: [0, 0, 0, 0] for name in method_names}
    totals["sequences"] = 0
    totals["identical"] = 0
    counted = Counter()

    widths = ["{:12}", " {:>10}"] + ["   {:>19}"] * len(method_names) + [
        "   {:>19}"
    ] * len(method_names)
    row = "".join(widths)
    print(
        row.format(
            "chain",
            "sequences",
            *(["residues right"] * len(method_names)),
            *(["numbered exactly"] * len(method_names)),
        )
    )
    print(row.format("", "", *([label[name] for name in method_names] * 2)))
    for _letter, name, filename in chain_files:
        chains = reference(filename)
        score = {
            method: evaluate(
                annotators[method], chains, wildcard_x=args.family == "vnar"
            )
            for method in method_names
        }
        identical, first = differences(
            annotators["alignment"], annotators["accuracy"], chains
        )
        counted.update(first)
        cells = [name, f"{len(chains):,}"]
        cells += [percentage(score[m][1], score[m][0]) for m in method_names]
        cells += [percentage(score[m][2], len(chains)) for m in method_names]
        for method in method_names:
            for index in range(4):
                totals[method][index] += score[method][index]
        totals["sequences"] += len(chains)
        totals["identical"] += identical
        print(row.format(*cells))

    cells = ["all", f"{totals['sequences']:,}"]
    cells += [percentage(totals[m][1], totals[m][0]) for m in method_names]
    cells += [percentage(totals[m][2], totals["sequences"]) for m in method_names]
    print(row.format(*cells))

    refused = {m: totals[m][3] for m in method_names if totals[m][3]}
    if refused:
        print("\nSequences a method returned an error for:", refused)
    print(
        f"\nAlignment and the accuracy model number {totals['identical']:,} of the "
        f"{totals['sequences']:,} sequences identically. Where they first differ:"
    )
    for what, count in counted.most_common():
        print(f"  {what}: {count}")


if __name__ == "__main__":
    main()
