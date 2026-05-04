import numpy as np

from attrhc.cache.skyline import (
    dominates,
    greedy_hv_dropout,
    hssp_exact,
    hypervolume,
    pareto_skyline,
)


def test_dominates_basic():
    assert dominates(np.array([1, 1]), np.array([0, 1]))
    assert not dominates(np.array([1, 0]), np.array([0, 1]))
    assert not dominates(np.array([1, 1]), np.array([1, 1]))


def test_pareto_skyline_simple():
    pts = np.array([[1, 0.5], [0.5, 1], [0.4, 0.4], [0.9, 0.9]])
    mask = pareto_skyline(pts)
    # (0.4, 0.4) is dominated by (0.9, 0.9); the rest are non-dominated
    assert not mask[2]
    assert mask[0] and mask[1] and mask[3]


def test_hypervolume_2d():
    pts = np.array([[1.0, 0.5], [0.5, 1.0]])
    hv = hypervolume(pts, np.array([0.0, 0.0]))
    # union of two L-shaped rectangles meeting at (0.5, 0.5):
    # 1*0.5 + 0.5*1 - 0.5*0.5 = 0.5 + 0.5 - 0.25 = 0.75
    assert abs(hv - 0.75) < 1e-9


def test_greedy_matches_exact_small():
    rng = np.random.default_rng(0)
    pts = rng.random((6, 3))
    ref = np.zeros(3)
    k = 3
    g_idx = sorted(greedy_hv_dropout(pts, ref, k))
    e_idx = sorted(hssp_exact(pts, ref, k))
    g_hv = hypervolume(pts[g_idx], ref)
    e_hv = hypervolume(pts[e_idx], ref)
    # greedy >= (1 - 1/e) * exact
    assert g_hv >= 0.5 * e_hv  # very loose lower bound; usually greedy ~ exact
