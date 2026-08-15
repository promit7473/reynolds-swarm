"""Order parameters, checked against configurations with known values.

These are the numbers the project reports as its result, so each one is
pinned to a case where the answer is analytic: a perfectly aligned flock, a
perfect mill, and random headings against the Rayleigh prediction.
"""
import numpy as np
import pytest

from swarm import metrics


def ring(n, radius=10.0, clockwise=False):
    """n boids evenly spaced on a circle, each flying tangentially."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = np.column_stack([np.cos(a), np.sin(a)]) * radius
    tangent = np.column_stack([-np.sin(a), np.cos(a)])
    return pos, tangent * (-1.0 if clockwise else 1.0)


# --- polarization ----------------------------------------------------------

def test_polarization_is_one_for_a_perfectly_aligned_flock():
    vel = np.tile([3.0, 4.0], (60, 1))
    assert np.isclose(metrics.polarization(vel), 1.0)


def test_polarization_ignores_speed_differences():
    # Only heading counts, so a fast boid must not outvote a slow one.
    vel = np.array([[100.0, 0.0], [0.01, 0.0]])
    assert np.isclose(metrics.polarization(vel), 1.0)


def test_polarization_is_zero_for_opposed_pairs():
    vel = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    assert np.isclose(metrics.polarization(vel), 0.0, atol=1e-12)


@pytest.mark.parametrize("n", [50, 200, 800])
def test_random_headings_match_the_rayleigh_prediction(n):
    r"""E[Phi] -> (1/2) sqrt(pi/N) for uniformly random headings.

    This is the disorder baseline the simulation has to beat, so the
    prediction itself is verified rather than assumed.
    """
    rng = np.random.default_rng(12345)
    vals = []
    for _ in range(400):
        a = rng.uniform(0, 2 * np.pi, n)
        vals.append(metrics.polarization(np.column_stack([np.cos(a), np.sin(a)])))
    predicted = metrics.expected_random_polarization(n)
    assert np.isclose(np.mean(vals), predicted, rtol=0.06)


# --- milling ---------------------------------------------------------------

def test_milling_is_one_for_a_perfect_vortex():
    pos, vel = ring(40)
    assert np.isclose(metrics.milling(pos, vel), 1.0)


def test_milling_is_one_regardless_of_rotation_sense():
    pos, vel = ring(40, clockwise=True)
    assert np.isclose(metrics.milling(pos, vel), 1.0)


def test_milling_is_zero_for_a_flock_flying_straight():
    pos, _ = ring(40)
    vel = np.tile([1.0, 0.0], (40, 1))
    assert np.isclose(metrics.milling(pos, vel), 0.0, atol=1e-12)


def test_a_vortex_is_not_polarized_and_a_column_is_not_milling():
    """The two order parameters must separate the two regimes."""
    pos, vel = ring(60)
    assert metrics.milling(pos, vel) > 0.99
    assert metrics.polarization(vel) < 0.02

    straight = np.tile([0.0, 5.0], (60, 1))
    assert metrics.polarization(straight) > 0.99
    assert metrics.milling(pos, straight) < 0.02


# --- spatial ---------------------------------------------------------------

def test_mean_nearest_neighbour_on_a_uniform_lattice():
    grid = np.stack(np.meshgrid(np.arange(6) * 2.5, np.arange(6) * 2.5), -1)
    assert np.isclose(metrics.mean_nearest_neighbour(grid.reshape(-1, 2)), 2.5)


def test_radius_of_gyration_of_a_ring_is_its_radius():
    pos, _ = ring(50, radius=7.0)
    assert np.isclose(metrics.radius_of_gyration(pos), 7.0)


def test_radius_of_gyration_is_translation_invariant():
    pos, _ = ring(30, radius=4.0)
    assert np.isclose(metrics.radius_of_gyration(pos),
                      metrics.radius_of_gyration(pos + [1e3, -5e2]))


def test_summarise_reports_every_metric():
    pos, vel = ring(20)
    out = metrics.summarise(pos, vel)
    assert set(out) == {"polarization", "milling", "mean_nn_distance",
                        "radius_of_gyration", "mean_speed"}
    assert all(np.isfinite(v) for v in out.values())
