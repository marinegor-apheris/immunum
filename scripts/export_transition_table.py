# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.6", "polars>=1.30", "numpy>=1.26"]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# ///
"""Convert a reference-numbering transition table (extract_transition_table.py's JSON)
into the rows src/nat/decode.rs reads: `floor` and per-chain `step` / `insertion`
tables, plus `shared`. The conversion is train_nat.py's own `load_transition_table`, so
the binary and the training loss see the same scores.

Usage: uv run --no-project scripts/export_transition_table.py <table.json> <out.json>
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import train_nat as nat  # noqa: E402


def rows(steps, insertions, ends=None):
    table = {
        "step": [[s, p, round(v, 4)] for (s, p), v in sorted(steps.items())],
        "insertion": [[s, round(v, 4)] for s, v in sorted(insertions.items())],
    }
    if ends:
        table["end"] = [[s, round(v, 4)] for s, v in sorted(ends.items())]
    return table


def main() -> None:
    table = nat.load_transition_table(Path(sys.argv[1]))
    tables = {"shared": rows(table.shared_steps, table.shared_insertions)}
    for chain, name in enumerate(nat.NAT_CHAIN_NAMES):
        tables[name] = rows(table.steps[chain], table.insertions[chain])
    out = {"mode": table.mode, "learned": False, "floor": round(math.log(nat.TRANSITION_FLOOR), 4),
           "kappa": nat.TRANSITION_KAPPA, "skip_break_penalty": nat.SKIP_BREAK_PENALTY, "tables": tables}
    Path(sys.argv[2]).write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
