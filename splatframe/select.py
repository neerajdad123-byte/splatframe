"""Frame selection strategies."""
import math

import numpy as np


def window_boundaries(n: int, count: int):
    """Equal windows over [0, n), matching Postshot's round(k * n / count)."""
    count = max(1, min(count, n))
    for k in range(count):
        lo = int(math.floor(k * n / count + 0.5))
        hi = int(math.floor((k + 1) * n / count + 0.5))
        if hi > lo:
            yield lo, hi


def select_window(scores, count=None, window=None, allowed=None):
    """Keep the best frame of every window (Postshot's behaviour).

    count   - number of windows. Defaults to round(n / window).
    window  - window length in frames.
    allowed - optional bool array; False frames are never chosen.
    """
    n = len(scores)
    scores = np.asarray(scores, dtype=np.float64)
    if allowed is None:
        allowed = np.ones(n, bool)
    if count is None:
        if window is None:
            raise ValueError("pass count or window")
        count = max(1, int(round(n / window)))

    picked = []
    for lo, hi in window_boundaries(n, count):
        cand = np.where(allowed[lo:hi])[0]
        if len(cand) == 0:
            continue
        picked.append(lo + int(cand[np.argmax(scores[lo:hi][cand])]))
    return picked


def select_global(scores, count, min_gap=0, allowed=None):
    """Take the globally best frames, optionally enforcing a minimum spacing."""
    scores = np.asarray(scores, dtype=np.float64)
    n = len(scores)
    if allowed is None:
        allowed = np.ones(n, bool)

    order = [i for i in np.argsort(scores)[::-1] if allowed[i]]
    picked = []
    for i in order:
        if all(abs(i - j) >= min_gap for j in picked):
            picked.append(int(i))
            if len(picked) >= count:
                break
    return sorted(picked)


def dedupe(indices, hashes, max_distance=4):
    """Drop frames whose perceptual hash is very close to an earlier kept one."""
    kept = []
    for i in indices:
        if all(bin(hashes[i] ^ hashes[j]).count("1") > max_distance for j in kept):
            kept.append(i)
    return kept
