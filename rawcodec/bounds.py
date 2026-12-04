"""The noise-shaped integer quantiser of the bound |x - r| <= k sigma(x) (numpy only; identical rule to tools/floor_check.bins,
checked by tools/test_bounds.py). Used by the learned L2 coder; the decoder rebuilds it from (k, a, b, black, white).

starts(k, ...) returns the first code of every bin and its representative; q(x) = searchsorted(starts, x, right) - 1.
k = 0: every code is its own bin (lossless).
"""
import numpy as np


def bins_starts(k, a, b, black, white):
    if k == 0:
        s = np.arange(white + 1, dtype=np.int64)
        return s, s.copy()
    sig = lambda x: np.sqrt(a * max(x - black, 0.0) + b)
    starts, reps = [], []
    lo = 0
    while lo <= white:
        r = min(lo + int(np.floor(k * sig(lo))), white)
        hi = min(r + int(np.floor(k * sig(r))), white)
        starts.append(lo); reps.append(r)
        lo = hi + 1
    return np.array(starts, np.int64), np.array(reps, np.int64)


def quantise(x, starts):
    return np.searchsorted(starts, x, side="right") - 1
