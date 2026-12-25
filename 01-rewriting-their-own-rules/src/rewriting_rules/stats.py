"""Seed-level statistics, as in the paper: exact sign-flip test and bootstrap interval."""
from __future__ import annotations

import itertools
import random
from statistics import mean


def sign_flip_p(differences: list[float]) -> float:
    """One-sided exact p-value for a mean difference above zero."""
    observed = sum(differences)
    flips = itertools.product((1, -1), repeat=len(differences))
    hits = sum(sum(s * d for s, d in zip(signs, differences)) >= observed - 1e-9 for signs in flips)
    return hits / 2 ** len(differences)


def bootstrap_interval(differences: list[float], samples: int = 20_000) -> tuple[float, float]:
    rng = random.Random(0)
    means = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(samples))
    return means[int(0.025 * samples)], means[int(0.975 * samples) - 1]
