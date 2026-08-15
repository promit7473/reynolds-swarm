"""Each rule in isolation, on layouts whose right answer is obvious.

Tested by *direction* rather than exact magnitude: the steering formulation
is a design choice, but which way a boid should turn given two neighbours is
not, and that is what a regression would break.
"""
import numpy as np
import pytest

from swarm import neighbourhood, rules
from swarm.config import SwarmConfig
from swarm.vectors import unit


def make(pos, vel, **kw):
    cfg = SwarmConfig(n_agents=len(pos), **kw)
    pos, vel = np.asarray(pos, float), np.asarray(vel, float)
    nb = neighbourhood.build(pos, vel, cfg.perception_radius, cfg.fov_cos)
    return cfg, pos, vel, nb


def direction_of(v):
    return unit(np.atleast_2d(v))[0]


# --- separation ------------------------------------------------------------

def test_separation_pushes_apart():
    cfg, pos, vel, nb = make([[0.0, 0.0], [2.0, 0.0]], [[1.0, 0.0], [-1.0, 0.0]])
    s = rules.separation(nb, vel, cfg)
    assert s[0][0] < 0        # left boid pushed further left
    assert s[1][0] > 0


def test_separation_ignores_neighbours_beyond_its_radius():
    cfg, pos, vel, nb = make([[0.0, 0.0], [20.0, 0.0]], [[1.0, 0.0], [1.0, 0.0]],
                             separation_radius=6.0)
    assert np.allclose(rules.separation(nb, vel, cfg), 0.0)


def test_separation_is_dominated_by_the_closest_neighbour():
    """The 1/d^2 weighting has to decide the *direction* of the push.

    It cannot be checked as a magnitude: steer_towards normalises the desired
    direction, so a lone neighbour produces the same force at any distance
    inside the radius. The weighting only shows up once neighbours compete,
    which is the case that matters.
    """
    # Crowded on the left at 1.5 units, loosely on the right at 5.
    cfg, _, vel, nb = make([[0.0, 0.0], [-1.5, 0.0], [5.0, 0.0]],
                           [[1.0, 0.0]] * 3)
    s = rules.separation(nb, vel, cfg)
    assert s[0][0] > 0        # pushed right, away from the nearer boid


def test_separation_sees_behind_it():
    """The blind arc must not apply here -- see the note in rules.separation.

    A boid with a follower directly astern has to feel it; if the field of
    view were applied, every close neighbour a boid could feel would be in
    front of it and separation would act as a brake.
    """
    cfg, _, vel, nb = make([[0.0, 0.0], [-2.0, 0.0]], [[5.0, 0.0], [5.0, 0.0]],
                           fov_degrees=300.0)
    s = rules.separation(nb, vel, cfg)
    assert s[0][0] > 0        # pushed forward, away from the follower


# --- alignment -------------------------------------------------------------

def test_alignment_turns_towards_the_neighbour_heading():
    # Observer flies +x; its neighbour flies +y.
    cfg, _, vel, nb = make([[0.0, 0.0], [5.0, 0.0]], [[10.0, 0.0], [0.0, 10.0]])
    a = rules.alignment(nb, vel, cfg)
    assert a[0][1] > 0        # steered toward +y


def test_alignment_is_zero_when_already_matched():
    cfg, _, vel, nb = make([[0.0, 0.0], [5.0, 0.0]], [[12.0, 0.0], [12.0, 0.0]],
                           cruise_speed=12.0, max_speed=12.0, min_speed=12.0)
    assert np.allclose(rules.alignment(nb, vel, cfg), 0.0, atol=1e-9)


def test_alignment_needs_neighbours():
    cfg, _, vel, nb = make([[0.0, 0.0], [900.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]])
    assert np.allclose(rules.alignment(nb, vel, cfg), 0.0)


# --- cohesion --------------------------------------------------------------

def test_cohesion_pulls_towards_the_local_centroid():
    cfg, _, vel, nb = make([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]],
                           [[1.0, 0.0]] * 3)
    c = rules.cohesion(nb, vel, cfg)
    assert c[0][0] > 0 and c[0][1] > 0     # centroid lies up and to the right


def test_cohesion_is_zero_at_the_centre_of_a_symmetric_ring():
    angles = np.linspace(0, 2 * np.pi, 9)[:-1]
    ring = np.column_stack([np.cos(angles), np.sin(angles)]) * 8.0
    pos = np.vstack([[0.0, 0.0], ring])
    vel = np.tile([1.0, 0.0], (len(pos), 1))
    cfg, _, vel, nb = make(pos, vel, fov_degrees=360.0)
    assert np.allclose(rules.cohesion(nb, vel, cfg)[0], 0.0, atol=1e-9)


# --- speed regulation ------------------------------------------------------

@pytest.mark.parametrize("speed,sign", [(6.0, +1), (12.0, 0), (15.0, -1)])
def test_speed_regulation_drives_towards_cruise(speed, sign):
    cfg = SwarmConfig(n_agents=1, cruise_speed=12.0)
    vel = np.array([[speed, 0.0]])
    a = rules.speed_regulation(vel, cfg)
    assert np.sign(a[0][0]) == sign
    assert np.allclose(a[0][1], 0.0)       # purely along the heading


def test_speed_regulation_is_proportional_to_the_error():
    cfg = SwarmConfig(n_agents=2, cruise_speed=12.0)
    vel = np.array([[6.0, 0.0], [9.0, 0.0]])
    a = rules.speed_regulation(vel, cfg)
    assert np.isclose(a[0][0] / a[1][0], 2.0)


# --- obstacle avoidance ----------------------------------------------------

def test_avoidance_pushes_radially_outward():
    cfg = SwarmConfig(n_agents=1)
    obstacles = np.array([[10.0, 0.0, 3.0]])
    pos = np.array([[4.0, 0.0]])           # closing head-on
    vel = np.array([[12.0, 0.0]])
    steer, urgency = rules.obstacle_avoidance(pos, vel, obstacles, cfg)
    assert urgency[0] > 0.0
    assert steer[0][0] < 0                 # decelerating into the disc


def test_avoidance_never_steers_into_the_obstacle():
    """Regression: the push direction must not invert on a close approach.

    Taking the outward normal at the *look-ahead* point flips it once that
    point passes the far side of the disc, so a boid on a head-on course was
    steered straight through the obstacle. The direction now comes from the
    boid's current position, which cannot invert.
    """
    cfg = SwarmConfig(n_agents=1)
    centre, radius = np.array([10.0, 0.0]), 3.0
    obstacles = np.array([[centre[0], centre[1], radius]])

    for gap in np.linspace(0.1, cfg.obstacle_margin, 25):
        for offset in (-2.0, -0.5, 0.0, 0.5, 2.0):     # head-on and glancing
            pos = np.array([[centre[0] - radius - gap, offset]])
            vel = np.array([[cfg.cruise_speed, 0.0]])
            steer, _ = rules.obstacle_avoidance(pos, vel, obstacles, cfg)
            towards = direction_of(centre - pos[0])
            assert np.dot(steer[0], towards) <= 1e-9, \
                "steered toward the obstacle at gap %.2f offset %.1f" % (gap, offset)


def test_avoidance_swerves_when_dead_centre():
    """A perfectly head-on boid must still turn, not merely brake.

    Steering is projected onto the lateral axis, so a purely radial push on
    an exact collision course cancels to nothing and the boid sails in.
    """
    cfg = SwarmConfig(n_agents=1)
    obstacles = np.array([[30.0, 0.0, 5.0]])
    pos = np.array([[18.0, 0.0]])
    vel = np.array([[cfg.cruise_speed, 0.0]])
    steer, _ = rules.obstacle_avoidance(pos, vel, obstacles, cfg)
    assert abs(steer[0][1]) > 1e-6      # a real lateral component


def test_avoidance_urgency_rises_as_the_gap_closes():
    cfg = SwarmConfig(n_agents=3)
    obstacles = np.array([[50.0, 0.0, 5.0]])
    pos = np.array([[20.0, 0.0], [38.0, 0.0], [44.0, 0.0]])
    vel = np.tile([1.0, 0.0], (3, 1))
    _, urgency = rules.obstacle_avoidance(pos, vel, obstacles, cfg)
    assert urgency[0] < urgency[1] < urgency[2]
    assert 0.0 <= urgency.min() and urgency.max() <= 1.0


def test_avoidance_is_inert_with_no_obstacles():
    cfg = SwarmConfig(n_agents=4)
    vel = np.ones((4, 2))
    steer, urgency = rules.obstacle_avoidance(np.zeros((4, 2)), vel,
                                              np.zeros((0, 3)), cfg)
    assert np.allclose(steer, 0.0) and np.allclose(urgency, 0.0)


# --- boundary --------------------------------------------------------------

@pytest.mark.parametrize("pos,axis,sign", [
    ([[2.0, 45.0]], 0, +1),      # near the left wall  -> pushed right
    ([[158.0, 45.0]], 0, -1),    # near the right wall -> pushed left
    ([[80.0, 2.0]], 1, +1),      # near the floor      -> pushed up
    ([[80.0, 88.0]], 1, -1),     # near the ceiling    -> pushed down
])
def test_boundary_turns_the_flock_inward(pos, axis, sign):
    cfg = SwarmConfig(n_agents=1)
    vel = np.array([[0.0, 0.0]])
    b = rules.boundary(np.asarray(pos, float), vel, cfg)
    assert np.sign(b[0][axis]) == sign


def test_boundary_is_inert_in_open_space():
    cfg = SwarmConfig(n_agents=1)
    mid = np.array([[cfg.arena[0] / 2, cfg.arena[1] / 2]])
    assert np.allclose(rules.boundary(mid, np.array([[5.0, 0.0]]), cfg), 0.0)


# --- steering contract -----------------------------------------------------

def test_steering_never_exceeds_max_force():
    rng = np.random.default_rng(4)
    vel = rng.normal(size=(100, 2)) * 12.0
    steer = rules.steer_towards(rng.normal(size=(100, 2)), vel, 12.0, 34.0)
    assert np.all(np.linalg.norm(steer, axis=1) <= 34.0 + 1e-9)


def test_turn_rate_is_zero_for_pure_thrust():
    vel = np.array([[10.0, 0.0]])
    assert np.allclose(rules.turn_rate(vel, np.array([[5.0, 0.0]])), 0.0)


def test_turn_rate_matches_v_over_r():
    # Uniform circular motion: a = v^2 / r perpendicular, so omega = v / r.
    v, r = 10.0, 4.0
    vel = np.array([[v, 0.0]])
    accel = np.array([[0.0, v * v / r]])
    assert np.isclose(rules.turn_rate(vel, accel)[0], v / r)
