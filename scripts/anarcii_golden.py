# /// script
# requires-python = ">=3.13"
# dependencies = [
#   "anarcii==2.0.8",
# ]
# ///

"""Write the expected ANARCII numbering of a set of sequences, for the Rust port.

Usage:
    uv run scripts/anarcii_golden.py                     # the committed golden set
    uv run scripts/anarcii_golden.py --full --limit 500  # a large parity set

The committed golden file (`fixtures/anarcii_golden.jsonl`) is small and covers
what the Rust test needs: real heavy, kappa and lambda chains, N- and
C-terminal truncations, sequences padded with non-antibody residues, and a
non-antibody sequence. One JSON object per line:

    {"name": ..., "sequence": ..., "chain": "H",
     "score": 21.5, "query_start": 0, "query_end": 118,
     "error": null, "numbering": [["1", "Q"], ...]}

`numbering` holds every IMGT position from 1 to 128 in order, with `"-"` for a
gap: `["92", "-"]` is position 92 with no residue, and the position label keeps
an insertion letter (`"111A"`). A record whose run failed has an error and no
numbering (`"chain"` is then `"F"`, as the reference reports it).

`--full` writes every antibody sequence of `fixtures/validation`, which the
ignored `full_scale` parity test reads from the path in `--output`:

    uv run scripts/anarcii_golden.py --full --output /tmp/anarcii_full.jsonl
    ANARCII_FULL_PARITY=/tmp/anarcii_full.jsonl \
        cargo test --features anarcii --test anarcii_parity -- --ignored full_scale

The reference is the ANARCII release the ported weights came from (see
`resources/anarcii/README.md`); the port's test fails rather than silently
comparing against a different model.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from anarcii import Anarcii

REPO_ROOT = Path(__file__).resolve().parent.parent
VALIDATION_DIR = REPO_ROOT / "fixtures" / "validation"
DEFAULT_OUTPUT = REPO_ROOT / "fixtures" / "anarcii_golden.jsonl"

# The most residues the model reads, `MAX_SEQUENCE_LENGTH` in src/anarcii/mod.rs
MODEL_LIMIT = 200

# Chains of the validation fixtures, and their CSV filenames
VALIDATION_CHAINS = ("H", "K", "L")

# The first 150 residues of a green fluorescent protein, the sequence docs/concepts.md
# shows failing an alignment: nothing an antibody model should number. It fits the
# model's limit on purpose: the reference searches through longer sequences with a window
# model that immunum does not port, and reports them as too long instead.
NON_ANTIBODY = (
    "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYP"
    "DHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNV"
)


def fail(message: str) -> None:
    sys.exit(f"error: {message}")


def read_sequences(path: Path, limit: int | None) -> list[str]:
    with path.open(newline="") as f:
        sequences = [row["sequence"] for row in csv.DictReader(f) if row["sequence"]]
    return sequences if limit is None else sequences[:limit]


def golden_cases(limit: int | None) -> list[tuple[str, str]]:
    """The small, committed set: named (name, sequence) pairs."""
    real = {
        chain: read_sequences(VALIDATION_DIR / f"ab_{chain}_imgt.csv", limit or 3)
        for chain in VALIDATION_CHAINS
    }
    heavy, kappa, lam = (real[chain][0] for chain in VALIDATION_CHAINS)

    cases = []
    for chain in VALIDATION_CHAINS:
        for index, sequence in enumerate(real[chain]):
            cases.append((f"{chain}{index}", sequence))
    # A case past the model's limit would not compare the two numberings
    for _, sequence in cases:
        assert len(sequence) <= MODEL_LIMIT, (
            f"a golden case of {len(sequence)} residues"
        )
    cases += [
        ("heavy_n_truncated", heavy[30:]),
        ("heavy_c_truncated", heavy[:100]),
        ("kappa_c_truncated", kappa[:85]),
        ("lambda_n_truncated", lam[15:]),
        ("heavy_padded", "MMMM" + heavy + "KKKK"),
        ("kappa_padded", "GGGG" + kappa[:90] + "GGGG"),
        ("non_antibody", NON_ANTIBODY),
    ]
    return cases


def full_cases(limit: int | None) -> list[tuple[str, str]]:
    """Every antibody sequence in the validation fixtures."""
    cases = []
    for chain in VALIDATION_CHAINS:
        sequences = read_sequences(VALIDATION_DIR / f"ab_{chain}_imgt.csv", None)
        cases += [
            (f"{chain}{index}", sequence) for index, sequence in enumerate(sequences)
        ]
    return cases if limit is None else cases[:limit]


def position_label(position: int, insertion: object) -> str:
    letter = str(insertion or "").strip()
    return f"{position}{letter}"


def number(cases: list[tuple[str, str]]) -> list[dict]:
    # The reference prints progress unless quiet, and uses one process's device
    model = Anarcii(
        seq_type="antibody",
        mode="accuracy",
        batch_size=32,
        cpu=True,
        verbose=False,
        low_score_warn=False,
    )
    sequences = dict(cases)
    results = model.number(sequences)
    if not isinstance(results, dict):
        fail(
            f"the reference serialised its output to {results} instead of returning it"
        )

    records = []
    for name, sequence in cases:
        result = results.get(name)
        if result is None:
            fail(f"the reference returned no result for {name}")
        numbering = result.get("numbering")
        record = {
            "name": name,
            "sequence": sequence,
            "chain": result.get("chain_type"),
            "score": result.get("score"),
            "query_start": result.get("query_start"),
            "query_end": result.get("query_end"),
            "error": result.get("error"),
            "numbering": (
                [
                    [position_label(position, insertion), residue]
                    for (position, insertion), residue in numbering
                ]
                if numbering
                else []
            ),
        }
        records.append(record)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="number every antibody sequence in the validation fixtures",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"output path (default: {DEFAULT_OUTPUT.relative_to(REPO_ROOT)} for the "
        "golden set, or /tmp/anarcii_full.jsonl with --full)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="number only the first N sequences (and 3 per chain for the golden set)",
    )
    args = parser.parse_args()

    cases = full_cases(args.limit) if args.full else golden_cases(args.limit)
    records = number(cases)
    output = args.output or (
        Path("/tmp/anarcii_full.jsonl") if args.full else DEFAULT_OUTPUT
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    # Written beside the output and moved into place, so a test reading the golden file never
    # sees it half written
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("w") as f:
        for record in records:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")
    temporary.replace(output)

    failed = sum(1 for record in records if record["error"])
    print(f"wrote {len(records)} sequences ({failed} with errors) to {output}")


if __name__ == "__main__":
    main()
