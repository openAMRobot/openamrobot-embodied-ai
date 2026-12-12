"""Train, validation and test seeds. A seed fixes a scenario (see scenarios.py), so disjoint seeds give disjoint episodes.

The splits are disjoint by construction: each owns its own range of 32-bit seeds. They stay below 2**32 because common seeding calls
(`numpy.random.seed`, used by several simulators and trainers) reject anything larger.

    train  [0,     2**30)   expert demonstrations
    val    [2**30, 2**31)   picking checkpoints and tuning
    test   [2**31, 2**32)   the final report only
"""

from __future__ import annotations

from typing import List

TRAIN = "train"
VAL = "val"
TEST = "test"
SPLITS = (TRAIN, VAL, TEST)

_RANGES = {TRAIN: (0, 2 ** 30), VAL: (2 ** 30, 2 ** 31), TEST: (2 ** 31, 2 ** 32)}


def split_of(seed: int) -> str:
    for split, (low, high) in _RANGES.items():
        if low <= seed < high:
            return split
    raise ValueError(f"seed {seed} is outside [0, 2**32)")


def seeds(split: str, count: int, start: int = 0) -> List[int]:
    """`count` consecutive seeds of a split, from offset `start` within it."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")
    if count < 0 or start < 0:
        raise ValueError("count and start must not be negative")
    low, high = _RANGES[split]
    if low + start + count > high:
        raise ValueError("not enough seeds in the split")
    return [low + start + i for i in range(count)]
