"""The k-d tree neighbour search, checked against a naive reference.

The fast path flattens pairs into index arrays and masks them by field of
view; that is exactly the kind of code where an off-by-one or a mixed-up
direction produces plausible-looking flocking that is subtly wrong. So it is
compared against an independent O(N^2) implementation on random layouts.
"""
import numpy as np
import pytest

from swarm import neighbourhood


def random_state(n, seed, box=40.0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, box, size=(n, 2)), rng.normal(size=(n, 2)) * 5.0


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("fov_deg", [360.0, 300.0, 120.0])
def test_matches_brute_force(seed, fov_deg):
    pos, vel = random_state(40, seed)
    radius, fov_cos = 12.0, float(np.cos(np.radians(fov_deg) / 2))

    nb = neighbourhood.build(pos, vel, radius, fov_cos)
    fast = sorted(zip(nb.src[nb.visible].tolist(), nb.dst[nb.visible].tolist()))
    slow = neighbourhood.brute_force_pairs(pos, vel, radius, fov_cos)
    assert fast == slow


def test_offsets_point_from_observer_to_neighbour():
    pos, vel = random_state(25, 3)
    nb = neighbourhood.build(pos, vel, 15.0, -1.0)
    assert np.allclose(nb.offset, pos[nb.dst] - pos[nb.src])
    assert np.allclose(nb.distance, np.linalg.norm(nb.offset, axis=1))


def test_pairs_are_stored_in_both_directions():
    pos, vel = random_state(20, 5)
    nb = neighbourhood.build(pos, vel, 15.0, -1.0)   # full circle of vision
    forward = set(zip(nb.src.tolist(), nb.dst.tolist()))
    assert all((b, a) in forward for a, b in forward)


def test_full_vision_keeps_every_pair_within_radius():
    pos, vel = random_state(30, 7)
    nb = neighbourhood.build(pos, vel, 10.0, -1.0)
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    assert nb.visible.sum() == int((d <= 10.0).sum())


def test_blind_arc_hides_a_follower():
    # b sits directly behind a; a is flying +x with a 300 deg field of view.
    pos = np.array([[0.0, 0.0], [-3.0, 0.0]])
    vel = np.array([[5.0, 0.0], [5.0, 0.0]])
    fov_cos = float(np.cos(np.radians(300.0) / 2))
    nb = neighbourhood.build(pos, vel, 10.0, fov_cos)
    seen = set(zip(nb.src[nb.visible].tolist(), nb.dst[nb.visible].tolist()))
    assert (0, 1) not in seen      # a cannot see behind itself
    assert (1, 0) in seen          # b sees a straight ahead


def test_stationary_boid_sees_everything():
    pos = np.array([[0.0, 0.0], [-3.0, 0.0]])
    vel = np.array([[0.0, 0.0], [1.0, 0.0]])
    nb = neighbourhood.build(pos, vel, 10.0, 0.5)
    seen = set(zip(nb.src[nb.visible].tolist(), nb.dst[nb.visible].tolist()))
    assert (0, 1) in seen


def test_empty_when_all_far_apart():
    pos = np.array([[0.0, 0.0], [500.0, 500.0]])
    vel = np.ones((2, 2))
    nb = neighbourhood.build(pos, vel, 5.0, -1.0)
    assert len(nb) == 0
    assert np.allclose(nb.counts(), 0.0)
    assert nb.sum_over(np.empty((0, 2))).shape == (2, 2)


def test_counts_and_sums_agree_with_a_loop():
    pos, vel = random_state(35, 11)
    nb = neighbourhood.build(pos, vel, 13.0, -1.0)
    counts = nb.counts()
    totals = nb.sum_over(nb.offset)
    for i in range(len(pos)):
        sel = nb.src == i
        assert counts[i] == sel.sum()
        assert np.allclose(totals[i], nb.offset[sel].sum(axis=0))
