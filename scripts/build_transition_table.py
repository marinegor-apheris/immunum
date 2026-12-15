# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.6", "polars>=1.30", "numpy>=1.26", "pyarrow>=15"]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# ///
"""Re-create resources/nat/transitions.json from the pre-computed teacher numberings.

Draws up to --per-group training rows from every (chain, species) group of the teacher
parquet (scripts/teacher_numbering.py's output; the same eligibility and 5% validation
hold-out as train_nat.py --teacher-parquet), counts the table with train_nat's own
`count_transitions` (species averaged, per-chain shrunk to the shared table, ends trimmed by
the training augmentation) and writes the rows src/nat/decode.rs embeds, in the format of
scripts/export_transition_table.py.

Usage: uv run --no-project scripts/build_transition_table.py data/teacher_numbering.parquet \
           resources/nat/transitions.json [--per-group 20000] [--seed 0] [--no-augment]
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import train_nat as nat  # noqa: E402
from export_transition_table import rows as table_rows  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("teacher_parquet", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--per-group", type=int, default=20_000, help="rows drawn per chain|species group (default 20000)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-augment", action="store_true", help="count the labels as they are, without the end trimming")
    ap.add_argument("--mode", choices=["per-chain", "shared"], default="per-chain")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    corpus = nat.TeacherCorpus(args.teacher_parquet)
    training_pools, _ = corpus.pools(500, rng)  # the validation hold-out stays out of the counts
    wanted = np.concatenate([rng.choice(p, size=min(args.per_group, len(p)), replace=False) for p in training_pools.values()])
    rows, _ = corpus.read(wanted)
    print(f"counting {len(rows)} rows from {len(training_pools)} groups")
    augment = None if args.no_augment else (40, 0.15, 0.3)  # train_nat's --max-flank / --truncation-3p-rate / --extra-flank-rate
    table = nat.count_transitions(rows, args.mode, np.random.default_rng([args.seed, 1]), augment)
    tables = {"shared": table_rows(table.shared_steps, table.shared_insertions, table.shared_ends)}
    for chain, name in enumerate(nat.NAT_CHAIN_NAMES):
        tables[name] = table_rows(table.steps[chain], table.insertions[chain], table.ends[chain])
    out = {"mode": table.mode, "learned": False, "floor": round(math.log(nat.TRANSITION_FLOOR), 4),
           "kappa": nat.TRANSITION_KAPPA, "skip_break_penalty": nat.SKIP_BREAK_PENALTY, "tables": tables}
    args.out.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
