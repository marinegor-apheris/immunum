"""Both numbering methods against the reference numberings in `fixtures/validation`.

Usage, from a checkout whose Python extension is built (`task build`):

    uv run benches/anarcii_accuracy.py

Each antibody chain's reference set is numbered under IMGT with each method, and
compared residue by residue with its reference numbering as immunum's own
validation does: a residue is right when it gets the position the reference
gives it, and a sequence is numbered exactly when every one of its residues is
right. The script also counts the sequences the two methods number differently,
and which of the two matches the reference on those.
"""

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


METHODS = ("alignment", "model")


def percentage(part, whole):
    return f"{100 * part / whole:.4f} %"


def region(label):
    number = int("".join(character for character in label if character.isdigit()))
    for name, low, high in REGIONS:
        if low <= number <= high:
            return name
    return "past 128"


def reference(chain):
    """(header, sequence, [(position, residue)]) for each chain in the reference set."""
    with (FIXTURES / f"ab_{chain}_imgt.csv").open(newline="") as table:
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


def positions(numbering):
    """The position of every numbered residue, in sequence order."""
    return list(numbering)


def evaluate(annotator, chains):
    """How many residues and sequences `annotator` numbers as the reference does."""
    residues = right = exact = 0
    for _header, sequence, expected in chains:
        result = annotator.number(sequence)
        got = positions(result.numbering) if result.error is None else []
        residues += len(expected)
        correct = sum(
            1
            for index, (label, _) in enumerate(expected)
            if index < len(got) and got[index] == label
        )
        right += correct
        exact += correct == len(expected)
    return residues, right, exact


def differences(alignment, model, chains):
    """The sequences the two methods number differently, by region and by which of
    the two matches the reference where they first differ."""
    identical = 0
    counted = Counter()
    for _header, sequence, expected in chains:
        first = alignment.number(sequence)
        second = model.number(sequence)
        if first.numbering == second.numbering:
            identical += 1
            continue
        first_positions = positions(first.numbering)
        second_positions = positions(second.numbering)
        for index, (label, _) in enumerate(expected):
            got_alignment = (
                first_positions[index] if index < len(first_positions) else None
            )
            got_model = (
                second_positions[index] if index < len(second_positions) else None
            )
            if got_alignment != got_model:
                who = (
                    "the model"
                    if got_model == label
                    else "alignment"
                    if got_alignment == label
                    else "neither"
                )
                counted[f"{who} matches the reference ({region(label)})"] += 1
                break
    return identical, counted


def main():
    alignment = immunum.Annotator(["ig"], "imgt")
    model = immunum.Annotator(["ig"], "imgt", method="anarcii")
    totals = {
        "sequences": 0,
        "alignment": [0, 0, 0],
        "model": [0, 0, 0],
        "identical": 0,
    }
    counted = Counter()

    row = "{:8} {:>10}   {:>14}   {:>14}   {:>19}   {:>19}"
    print(
        row.format(
            "chain",
            "sequences",
            "residues right",
            "residues right",
            "numbered exactly",
            "numbered exactly",
        )
    )
    print(row.format("", "", "alignment", "model", "alignment", "model"))
    for chain, name in (("H", "heavy"), ("K", "kappa"), ("L", "lambda")):
        chains = reference(chain)
        score = {
            "alignment": evaluate(alignment, chains),
            "model": evaluate(model, chains),
        }
        identical, first = differences(alignment, model, chains)
        counted.update(first)
        cells = [name, f"{len(chains):,}"]
        # Residues right for both methods, then sequences numbered exactly for both
        cells += [percentage(score[method][1], score[method][0]) for method in METHODS]
        cells += [percentage(score[method][2], len(chains)) for method in METHODS]
        for method in METHODS:
            residues, right, exact = score[method]
            totals[method][0] += residues
            totals[method][1] += right
            totals[method][2] += exact
        totals["sequences"] += len(chains)
        totals["identical"] += identical
        print(row.format(*cells))

    cells = ["all", f"{totals['sequences']:,}"]
    cells += [percentage(totals[method][1], totals[method][0]) for method in METHODS]
    cells += [percentage(totals[method][2], totals["sequences"]) for method in METHODS]
    print(row.format(*cells))

    print(
        f"\nThe two methods number {totals['identical']:,} of the {totals['sequences']:,} "
        "sequences identically. Where they first differ:"
    )
    for what, count in counted.most_common():
        print(f"  {what}: {count}")


if __name__ == "__main__":
    main()
