"""Whole-simulation behaviour: the claims the README actually makes.

The unit tests cover the pieces; these check the emergent result, which is
the only thing a reader cares about. They are slower than the rest of the
suite by design -- an assertion that flocking emerges has to actually run the
flock.
"""
import numpy as np
import pytest

from swarm import Flock, SwarmConfig, default_obstacles, metrics

SETTLE = 1500          # steps before the flock is considered converged
SEEDS = range(6)


@pytest.fixture(scope="module")
def runs():
    """One converged run per seed, shared across the tests in this module."""
    out = {}
    for seed in SEEDS:
        cfg = SwarmConfig(seed=seed)
        flock = Flock(cfg, obstacles=default_obstacles(cfg.arena))
        out[seed] = (flock, flock.run(2400))
    return out


# --- the headline result ---------------------------------------------------

def test_flocking_emerges_from_a_disordered_start(runs):
    """Polarization must start at the disorder baseline and end far above it."""
    baseline = metrics.expected_random_polarization(SwarmConfig().n_agents)
    for seed, (_, r) in runs.items():
        # Frame 0 only. Alignment bites within the first second, so averaging
        # over early frames measures a flock that has already started to
        # order itself and understates the change.
        start = r["polarization"][0]
        steady = r["polarization"][SETTLE:].mean()
        assert start < 3 * baseline, "seed %d began too ordered" % seed
        assert steady > 0.70, "seed %d only reached %.3f" % (seed, steady)
        # Measured against the analytic disorder baseline, not against this
        # run's own first frame: that frame is a single Rayleigh draw with
        # large variance, so a ratio test on it fails on lucky initial
        # conditions rather than on any change in the model.
        assert steady > 4 * baseline


def test_initial_polarization_matches_the_random_prediction(runs):
    """Frame 0 is random headings, so it should sit on the Rayleigh value."""
    predicted = metrics.expected_random_polarization(SwarmConfig().n_agents)
    first = np.array([r["polarization"][0] for _, r in runs.values()])
    assert np.isclose(first.mean(), predicted, rtol=0.5)


# --- constraints that must never be violated -------------------------------

def test_no_agent_ever_enters_an_obstacle(runs):
    """The safety net in _resolve_contacts must never have to fire.

    Steering alone is supposed to keep the flock out of the discs; counting
    contacts rather than silently correcting them is what makes that a
    testable claim instead of an assumption.
    """
    for seed, (flock, r) in runs.items():
        assert r["contacts"] == 0, "seed %d had %d contacts" % (seed, r["contacts"])
        assert flock._clearance(flock.position).min() >= 0.0


def test_speed_is_regulated_not_clamped(runs):
    """Mean speed must sit at cruise, not parked on a limit.

    Both earlier versions of the dynamics failed here: the flock decayed onto
    min_speed and stayed there, which looks fine in a render but means the
    steering was fighting a phantom brake.
    """
    cfg = SwarmConfig()
    for seed, (_, r) in runs.items():
        steady = r["mean_speed"][SETTLE:].mean()
        assert np.isclose(steady, cfg.cruise_speed, rtol=0.05)
        assert steady > cfg.min_speed * 1.2


def test_agents_stay_inside_the_arena(runs):
    for _, (flock, _) in runs.items():
        assert flock.position.min() >= 0.0
        assert flock.position[:, 0].max() <= flock.cfg.arena[0]
        assert flock.position[:, 1].max() <= flock.cfg.arena[1]


def test_speeds_stay_within_the_configured_band(runs):
    cfg = SwarmConfig()
    for _, (flock, _) in runs.items():
        speed = np.linalg.norm(flock.velocity, axis=1)
        assert speed.min() >= cfg.min_speed - 1e-9
        assert speed.max() <= cfg.max_speed + 1e-9


def test_state_never_goes_non_finite(runs):
    for _, (flock, r) in runs.items():
        assert np.all(np.isfinite(flock.position))
        assert np.all(np.isfinite(flock.velocity))
        for key, series in r.items():
            if key != "contacts":
                assert np.all(np.isfinite(series)), key


def test_the_flock_stays_together(runs):
    """Cohesion has to beat the arena: a converged flock is far smaller."""
    cfg = SwarmConfig()
    diagonal = float(np.hypot(*cfg.arena))
    for seed, (_, r) in runs.items():
        assert r["radius_of_gyration"][SETTLE:].mean() < diagonal / 4


def test_separation_keeps_the_flock_from_collapsing(runs):
    """Nearest-neighbour distance must not fall to zero."""
    for seed, (_, r) in runs.items():
        assert r["mean_nn_distance"][SETTLE:].mean() > 1.0


# --- mechanics -------------------------------------------------------------

def test_runs_are_reproducible():
    def once():
        cfg = SwarmConfig(seed=99)
        f = Flock(cfg, obstacles=default_obstacles(cfg.arena))
        f.run(300)
        return f.position, f.velocity

    p1, v1 = once()
    p2, v2 = once()
    assert np.array_equal(p1, p2) and np.array_equal(v1, v2)


def test_different_seeds_give_different_runs():
    def once(seed):
        cfg = SwarmConfig(seed=seed)
        f = Flock(cfg, obstacles=default_obstacles(cfg.arena))
        f.run(300)
        return f.position

    assert not np.allclose(once(1), once(2))


def test_rules_see_a_single_snapshot():
    """No boid may react to a flockmate that already moved this step.

    Updating in place would make the outcome depend on agent ordering, so a
    relabelled flock must integrate to the same state up to that relabelling.
    """
    cfg = SwarmConfig(n_agents=24, seed=5)
    obstacles = default_obstacles(cfg.arena)

    a = Flock(cfg, obstacles=obstacles)
    order = np.random.default_rng(0).permutation(cfg.n_agents)
    b = Flock(cfg, obstacles=obstacles)
    b.position, b.velocity = a.position[order].copy(), a.velocity[order].copy()

    for _ in range(120):
        a.step()
        b.step()
    assert np.allclose(a.position[order], b.position, atol=1e-9)


def test_isolated_boid_flies_straight_at_cruise():
    """With no neighbours and no obstacles, only speed regulation acts."""
    cfg = SwarmConfig(n_agents=1, seed=1)
    f = Flock(cfg, obstacles=None)
    f.position = np.array([[cfg.arena[0] / 2, cfg.arena[1] / 2]])
    f.velocity = np.array([[8.0, 0.0]])
    for _ in range(240):
        f.step()
    assert np.isclose(np.linalg.norm(f.velocity[0]), cfg.cruise_speed, rtol=1e-3)
    assert np.isclose(f.velocity[0][1], 0.0, atol=1e-9)     # never turned


def test_obstacle_free_runs_work():
    cfg = SwarmConfig(seed=3)
    r = Flock(cfg, obstacles=None).run(900)
    assert r["contacts"] == 0
    assert r["polarization"][-300:].mean() > 0.70


def test_trace_shapes_line_up():
    cfg = SwarmConfig(n_agents=10, seed=2)
    r = Flock(cfg).run(60, record_every=5, trace=True)
    assert r["position"].shape == (12, 10, 2)
    assert r["velocity"].shape == (12, 10, 2)
    assert len(r["frame"]) == 12


# --- configuration ---------------------------------------------------------

@pytest.mark.parametrize("kw", [
    dict(separation_radius=50.0, perception_radius=10.0),
    dict(min_speed=10.0, max_speed=5.0),
    dict(fov_degrees=0.0),
    dict(fov_degrees=400.0),
    dict(cruise_speed=99.0),
])
def test_invalid_configs_are_rejected(kw):
    with pytest.raises(ValueError):
        SwarmConfig(**kw)
