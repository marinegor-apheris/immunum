from collections import Counter

import pytest

from scripts.flank_augment import AMINO_ACIDS, MAX_FLANK, MODES, FlankAugmenter

ITEMS = [("EVQLVESGGG", list(range(10)))] * 400


def kind(seq: str, mask: list[bool]) -> str:
    return ("front" if mask[0] else "") + ("rear" if mask[-1] else "") or "none"


def test_batch_is_exactly_balanced():
    out = FlankAugmenter(seed=0).batch(ITEMS)
    counts = Counter({"frontrear": "both"}.get(k, k) for k in (kind(s, m) for s, _, m in out))
    assert counts == {m: 100 for m in MODES}


def test_batch_remainder_still_covers_every_item():
    assert len(FlankAugmenter(seed=0).batch(ITEMS[:7])) == 7


def test_flanks_are_random_aas_of_length_1_to_15_and_labels_follow():
    aug = FlankAugmenter(seed=1)
    lengths = set()
    for seq, labels, mask in aug.batch(ITEMS):
        core = [i for i, f in enumerate(mask) if not f]
        assert seq[core[0] : core[-1] + 1] == "EVQLVESGGG"
        assert [labels[i] for i in core] == list(range(10))
        assert all(labels[i] is None for i, f in enumerate(mask) if f)
        assert set(seq) <= set(AMINO_ACIDS)
        lengths.update([core[0], len(seq) - 1 - core[-1]])
    assert lengths - {0} == set(range(1, MAX_FLANK + 1))


def test_both_flanks_are_drawn_independently():
    aug = FlankAugmenter(seed=2)
    pairs = {(m.index(False), m[::-1].index(False)) for _, _, m in (aug.one("AAAA", [0] * 4, "both") for _ in range(300))}
    assert len(pairs) > 100 and any(a != b for a, b in pairs)


def test_bad_inputs():
    aug = FlankAugmenter()
    with pytest.raises(ValueError):
        aug.one("AAA", [1, 2])
    with pytest.raises(ValueError):
        aug.one("AAA", [1, 2, 3], "sideways")
