"""Seed derivation for independent random streams.

Every random stream in a run (episode starts, PPO's network init / action
sampling / minibatch shuffling, the Random benchmark) gets its own seed,
derived from ``(training seed, fold, window)`` plus a stream tag, so streams
never share a generator and each (seed, fold, window) cell is reproducible
on its own.

Tags must be nonzero and come last: ``np.random.SeedSequence`` ignores
trailing zeros (``[1, 2, 3]`` and ``[1, 2, 3, 0]`` give the same seed).
"""

from typing import Tuple

import numpy as np

EPISODE_STARTS = 1
PPO = 2
EVALUATION = 3
RANDOM_BENCHMARK = 4
PROBE_STATES = 5


def seed_parts(*parts: int) -> Tuple[int, ...]:
    """``parts`` checked for use as a ``SeedSequence`` entropy prefix."""
    if any(int(p) < 0 for p in parts):
        raise ValueError(f"seed parts must be non-negative, got {parts}")
    return tuple(int(p) for p in parts)


def derive_seed(*parts: int) -> int:
    """A 32-bit seed from a sequence of non-negative ints (last one nonzero)."""
    parts = seed_parts(*parts)
    if not parts or parts[-1] == 0:
        raise ValueError(f"the last seed part must be a nonzero stream tag, got {parts}")
    return int(np.random.SeedSequence(list(parts)).generate_state(1)[0])
