import numpy as np

from splatframe.select import dedupe, select_global, select_window, window_boundaries


def test_window_boundaries_tile_the_range():
    bounds = list(window_boundaries(100, 10))
    assert bounds[0][0] == 0 and bounds[-1][1] == 100
    for (_, hi), (lo, _) in zip(bounds, bounds[1:]):
        assert hi == lo


def test_window_selection_takes_one_max_per_window():
    scores = np.zeros(100)
    scores[3] = 10
    scores[15] = 99          # best in the second window
    scores[57] = 50          # best in the sixth window
    picked = select_window(scores, count=10)
    assert len(picked) == 10
    assert 3 in picked and 15 in picked and 57 in picked


def test_window_selection_respects_allowed_mask():
    scores = np.arange(100, dtype=float)
    allowed = np.ones(100, bool)
    allowed[95:] = False
    picked = select_window(scores, count=10, allowed=allowed)
    assert all(p < 95 for p in picked)


def test_global_selection_and_min_gap():
    scores = np.zeros(100)
    scores[[10, 11, 12, 50]] = [5, 9, 8, 7]
    picked = select_global(scores, count=2, min_gap=5)
    assert picked == [11, 50]


def test_dedupe_drops_near_identical_hashes():
    hashes = [0b1111, 0b1110, 0b0000]
    assert dedupe([0, 1, 2], hashes, max_distance=0) == [0, 1, 2]
    assert dedupe([0, 1], hashes, max_distance=1) == [0]
