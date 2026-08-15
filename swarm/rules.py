"""The three Reynolds rules, plus the two that keep the flock on screen.

Each rule returns a steering *acceleration*, following Reynolds' formulation:
a rule proposes a desired velocity at full speed, and the steering force is
the correction needed to reach it, capped at max_force.

    steer = clip(desired_direction * max_speed - v, max_force)

Written this way the rules compose additively and none of them can dominate
by producing an arbitrarily large vector.
"""
import numpy as np

from .vectors import EPS, cross2, limit, unit


def steer_towards(direction, velocity, max_speed, max_force):
    """Reynolds steering: turn a desired *direction* into a bounded force.

    Rows whose direction is zero (no neighbours, no obstacle in range)
    contribute no force at all rather than braking the boid.
    """
    desired = unit(direction) * max_speed
    active = np.linalg.norm(direction, axis=1) > EPS
    steer = np.zeros_like(velocity)
    steer[active] = desired[active] - velocity[active]
    return limit(steer, max_force)


def separation(nb, velocity, cfg):
    """Push away from close flockmates, weighted by 1/distance.

    The inverse weighting is what makes this a *personal space* rule rather
    than a second cohesion term: a boid one unit away pushes far harder than
    one at the edge of the separation radius.

    Unlike alignment and cohesion this rule ignores the field of view. It is
    a short-range crowding reflex, and a blind arc behind the boid biases the
    visible close neighbours forward, so "away from them" comes out pointing
    backwards. Applying the arc here cost 29 units/s^2 of steady brake and
    parked the flock on its minimum speed.
    """
    if len(nb) == 0:
        return np.zeros_like(velocity)
    close = nb.distance < cfg.separation_radius
    if not np.any(close):
        return np.zeros_like(velocity)
    # Built over every pair and then selected, so the array stays aligned
    # with the neighbourhood's own indexing.
    d = np.maximum(nb.distance, EPS)
    away = -nb.offset / d[:, None] ** 2
    return steer_towards(nb.sum_over(away, mask=close),
                         velocity, cfg.max_speed, cfg.max_force)


def alignment(nb, velocity, cfg):
    """Match the average heading of visible flockmates."""
    if len(nb) == 0:
        return np.zeros_like(velocity)
    counts = nb.counts(mask=nb.visible)
    total = nb.sum_over(velocity[nb.dst], mask=nb.visible)
    mean_vel = np.zeros_like(velocity)
    seen = counts > 0
    mean_vel[seen] = total[seen] / counts[seen, None]
    return steer_towards(mean_vel, velocity, cfg.max_speed, cfg.max_force)


def cohesion(nb, velocity, cfg):
    """Steer toward the centroid of visible flockmates.

    The offsets already point from observer to neighbour, so averaging them
    gives the vector to the local centroid directly -- no need to subtract
    the observer's own position.
    """
    if len(nb) == 0:
        return np.zeros_like(velocity)
    counts = nb.counts(mask=nb.visible)
    total = nb.sum_over(nb.offset, mask=nb.visible)
    to_centroid = np.zeros_like(velocity)
    seen = counts > 0
    to_centroid[seen] = total[seen] / counts[seen, None]
    return steer_towards(to_centroid, velocity, cfg.max_speed, cfg.max_force)


def speed_regulation(velocity, cfg):
    """Hold airspeed near a cruise value.

    The three flocking rules only ever propose *directions*, and their
    steering vectors have a persistent component opposing travel -- a boid
    at the front of the group is pulled backwards by cohesion, one in the
    middle is braked by separation. Left alone the whole flock decays onto
    whatever lower speed limit exists and flies at that floor forever, which
    is an artefact of the clamp rather than a result.

    This restores the missing longitudinal degree of freedom: a proportional
    term along the direction of travel, so speed is regulated rather than
    clipped.

    .. math:: a_{\\parallel} = k\\,(v_{cruise} - \\|v\\|)\\,\\hat{v}
    """
    speed = np.linalg.norm(velocity, axis=1)
    error = cfg.cruise_speed - speed
    return unit(velocity) * (cfg.k_speed * error)[:, None]


def obstacle_avoidance(position, velocity, obstacles, cfg):
    """Steer around discs, using the position the boid is heading for.

    Avoidance is evaluated at a look-ahead point rather than the boid's
    current position. Reacting only on contact is too late at these speeds:
    the turn rate is capped by max_force, so the boid needs to begin turning
    while the obstacle is still ahead of it.

    The push is radial and grows as the gap closes, reaching full strength at
    the surface.

    Returns the steering force and a per-boid *urgency* in [0, 1]. Urgency is
    what lets the caller give avoidance priority over the flocking rules
    rather than averaging it in with them: blended equally, a boid in a dense
    crowd gets pushed into an obstacle by its neighbours, because separation
    from 18 flockmates outvotes one wall.
    """
    if obstacles.size == 0:
        return np.zeros_like(velocity), np.zeros(len(velocity))

    centres = obstacles[:, :2]
    radii = obstacles[:, 2]
    influence = cfg.obstacle_margin

    def ramp(points):
        delta = points[:, None, :] - centres[None, :, :]
        dist = np.linalg.norm(delta, axis=2)
        gap = dist - radii[None, :]
        return delta, dist, np.clip((influence - gap) / influence, 0.0, 1.0)

    # Both *when* and *which way* come from the closest point of approach:
    # how near this boid's current path takes it to the disc. The time to
    # that point is clamped into [0, lookahead], which is what stops the
    # outward normal ever inverting. Evaluating it at a fixed look-ahead
    # instead lets that point slide past the far side of the disc, flipping
    # the normal and steering the boid straight through the obstacle.
    to_centre = centres[None, :, :] - position[:, None, :]
    v_hat = unit(velocity)[:, None, :]
    speed = np.maximum(np.linalg.norm(velocity, axis=1), EPS)[:, None]

    t_closest = np.clip((to_centre * v_hat).sum(axis=2) / speed,
                        0.0, cfg.lookahead)
    closest = position[:, None, :] + velocity[:, None, :] * t_closest[:, :, None]

    delta = closest - centres[None, :, :]
    dist = np.linalg.norm(delta, axis=2)
    gap = dist - radii[None, :]
    weight = np.clip((influence - gap) / influence, 0.0, 1.0)

    # At the closest approach this offset is the miss vector, so the normal
    # points the way round. Clamped at t = 0 it degenerates to the plain
    # outward radial, which is right for a boid already alongside.
    escape = delta / np.maximum(dist, EPS)[:, :, None]

    # A dead-centre approach has a zero miss vector and no escape direction,
    # and a purely radial push would be projected away by the lateral-only
    # steering. Break the tie with a swerve perpendicular to travel, faded in
    # only as the approach becomes genuinely head-on -- applying it to every
    # disc merely ahead made boids veer away from obstacles they were already
    # going to miss and broke the flock up (polarization fell to 0.30).
    perpendicular = np.stack([-v_hat[..., 1], v_hat[..., 0]], axis=-1)
    to_hat = to_centre / np.maximum(
        np.linalg.norm(to_centre, axis=2), EPS)[:, :, None]
    side = v_hat[..., 0] * to_hat[..., 1] - v_hat[..., 1] * to_hat[..., 0]
    # side >= 0 puts the obstacle on the left, so turn right; the exact tie
    # is broken deterministically rather than left to sign(0) == 0.
    swerve = perpendicular * np.where(side >= 0.0, -1.0, 1.0)[:, :, None]
    head_on = np.clip((v_hat * to_hat).sum(axis=2), 0.0, 1.0) ** 4

    push = ((escape + swerve * head_on[:, :, None])
            * weight[:, :, None]).sum(axis=1)
    urgency = weight.max(axis=1)
    return steer_towards(push, velocity, cfg.max_speed, cfg.max_force), urgency


def boundary(position, velocity, cfg):
    """Soft walls: turn the flock back before it leaves the arena.

    A hard reflection would inject energy and show up as a visible kink; a
    ramped inward force lets the flock bank away from the wall instead.
    """
    w, h = cfg.arena
    m = cfg.boundary_margin
    x, y = position[:, 0], position[:, 1]

    push = np.zeros_like(position)
    push[:, 0] = np.clip((m - x) / m, 0, None) - np.clip((x - (w - m)) / m, 0, None)
    push[:, 1] = np.clip((m - y) / m, 0, None) - np.clip((y - (h - m)) / m, 0, None)
    return steer_towards(push, velocity, cfg.max_speed, cfg.max_force)


def turn_rate(velocity, acceleration):
    """Signed angular rate implied by an acceleration, rad/s.

    Only the component of acceleration perpendicular to travel turns a boid;
    the parallel component changes speed. Reported so a run can be checked
    against a plausible turn radius instead of trusting it by eye.
    """
    speed = np.linalg.norm(velocity, axis=1)
    lateral = cross2(unit(velocity), acceleration)
    rate = np.zeros_like(speed)
    moving = speed > EPS
    rate[moving] = lateral[moving] / speed[moving]
    return rate
