"""Tie-aware diagnostics. These do not replace protocol p2's primary metrics."""
import numpy as np


def rank_bounds(primary, secondary=None, positive_indices=0):
    primary = np.atleast_2d(np.asarray(primary))
    if primary.ndim != 2 or not np.isfinite(primary).all():
        raise ValueError('Every primary score must be finite')
    index = np.broadcast_to(np.asarray(positive_indices, dtype=int), (len(primary),))
    truth = primary[np.arange(len(primary)), index][:, None]
    greater, equal = primary > truth, primary == truth
    if secondary is not None:
        secondary = np.atleast_2d(np.asarray(secondary))
        if secondary.shape != primary.shape or not np.isfinite(secondary).all():
            raise ValueError('Secondary scores must be aligned and finite')
        value = secondary[np.arange(len(primary)), index][:, None]
        greater = greater | (equal & (secondary > value))
        equal = equal & (secondary == value)
    best = 1 + greater.sum(1)
    worst = best + equal.sum(1) - 1
    return best, worst


def per_query(primary, secondary=None):
    best, worst = rank_bounds(primary, secondary)
    average = (best + worst) / 2.
    harmonic = np.concatenate([[0.], np.cumsum(1. / np.arange(1, np.asarray(primary).shape[-1] + 1))])
    count = worst - best + 1
    result = {'realistic_mrr': 1. / average,
              'expected_mrr_under_uniform_tie_permutations': (harmonic[worst] - harmonic[best - 1]) / count}
    for k in (1, 3, 5, 10):
        result['realistic_hits@%d' % k] = (average <= k).astype(float)
        result['expected_hits@%d_under_uniform_tie_permutations' % k] = np.clip(k - best + 1, 0, count) / count
    return result


def summarize(primary, secondary=None, subset=None):
    rows = per_query(primary, secondary)
    if subset is None:
        subset = np.ones(len(next(iter(rows.values()))), dtype=bool)
    return {key: float(value[subset].mean()) for key, value in rows.items()}
