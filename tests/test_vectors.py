"""Vector helpers, especially their behaviour on the zero vector.

A single NaN leaking out of one of these contaminates every boid on the next
step through the neighbour sums, so the degenerate cases are tested directly
rather than trusted.
"""
import numpy as np
import pytest

from swarm.vectors import clamp_speed, cross2, limit, norms, unit


def test_unit_normalises_rows():
    v = np.array([[3.0, 4.0], [0.0, 2.0], [-5.0, 0.0]])
    u = unit(v)
    assert np.allclose(norms(u), 1.0)
    assert np.allclose(u[0], [0.6, 0.8])


def test_unit_leaves_zero_rows_at_zero():
    v = np.array([[0.0, 0.0], [1.0, 0.0]])
    u = unit(v)
    assert np.all(np.isfinite(u))
    assert np.allclose(u[0], [0.0, 0.0])


def test_limit_shortens_only_long_rows():
    v = np.array([[10.0, 0.0], [1.0, 0.0]])
    out = limit(v, 5.0)
    assert np.allclose(out[0], [5.0, 0.0])
    assert np.allclose(out[1], [1.0, 0.0])      # already short, untouched


def test_limit_preserves_direction():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(200, 2)) * 30.0
    out = limit(v, 4.0)
    assert np.all(norms(out) <= 4.0 + 1e-9)
    assert np.allclose(cross2(unit(v), unit(out)), 0.0, atol=1e-12)


@pytest.mark.parametrize("speed,expected", [(0.5, 2.0), (5.0, 5.0), (99.0, 8.0)])
def test_clamp_speed_bounds(speed, expected):
    v = np.array([[speed, 0.0]])
    assert np.allclose(clamp_speed(v, 2.0, 8.0), [[expected, 0.0]])


def test_clamp_speed_leaves_zero_rows_for_caller():
    # A zero row has no direction to scale, so it cannot be raised to
    # min_speed without inventing a heading.
    out = clamp_speed(np.zeros((1, 2)), 2.0, 8.0)
    assert np.allclose(out, 0.0)


def test_cross2_matches_3d_cross():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(50, 2)), rng.normal(size=(50, 2))
    a3 = np.column_stack([a, np.zeros(50)])
    b3 = np.column_stack([b, np.zeros(50)])
    assert np.allclose(cross2(a, b), np.cross(a3, b3)[:, 2])
