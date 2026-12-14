"""Flanking augmentation for the numbering-model training data.

Every training sequence is put in one of four flanking modes, 25% each:

    none   the domain sequence as it is
    front  1-15 random amino acids in front of it (N-terminus)
    rear   1-15 random amino acids behind it (C-terminus)
    both   1-15 in front and, drawn independently, 1-15 behind

Flank lengths are uniform on 1..MAX_FLANK and the residues uniform over the 20 standard amino acids.
The teacher numbering is computed once on the clean domain, so a flanked sequence keeps its labels and
the flank residues get `pad_label` (they belong to no IMGT position) plus `True` in the returned flank mask.

`FlankAugmenter.batch` splits a batch exactly 25% per mode (the remainder of a batch whose size isn't a
multiple of 4 goes to random modes), `FlankAugmenter.one` draws the mode per sequence, which gives 25%
only in expectation.
"""

import random
from collections.abc import Sequence
from typing import Any

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
MAX_FLANK = 15
MODES = ("none", "front", "rear", "both")


class FlankAugmenter:
    def __init__(self, seed: int | None = None, max_flank: int = MAX_FLANK, pad_label: Any = None):
        self.rng = random.Random(seed)
        self.max_flank = max_flank
        self.pad_label = pad_label

    def _flank(self) -> str:
        n = self.rng.randint(1, self.max_flank)
        return "".join(self.rng.choices(AMINO_ACIDS, k=n))

    def one(
        self, sequence: str, labels: Sequence[Any], mode: str | None = None
    ) -> tuple[str, list[Any], list[bool]]:
        """Flank one sequence. `labels` has one entry per residue; returns (sequence, labels, flank_mask)."""
        if len(labels) != len(sequence):
            raise ValueError(f"{len(labels)} labels for {len(sequence)} residues")
        mode = mode or self.rng.choice(MODES)
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}, expected one of {MODES}")
        front = self._flank() if mode in ("front", "both") else ""
        rear = self._flank() if mode in ("rear", "both") else ""
        return (
            front + sequence + rear,
            [self.pad_label] * len(front) + list(labels) + [self.pad_label] * len(rear),
            [True] * len(front) + [False] * len(sequence) + [True] * len(rear),
        )

    def batch(
        self, items: Sequence[tuple[str, Sequence[Any]]]
    ) -> list[tuple[str, list[Any], list[bool]]]:
        """Flank a batch of (sequence, labels), exactly 25% per mode up to the remainder."""
        modes = [MODES[i % 4] for i in range(len(items))]
        modes[len(items) - len(items) % 4 :] = self.rng.choices(MODES, k=len(items) % 4)
        self.rng.shuffle(modes)
        return [self.one(s, lab, m) for (s, lab), m in zip(items, modes)]
