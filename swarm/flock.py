"""The simulation itself: state, one step, and a recorded run.

State is two (N, 2) arrays. Every rule is evaluated against the *same*
snapshot before anything is integrated, so no boid reacts to a flockmate that
has already moved this step -- updating in place would make the result depend
on agent ordering.
"""
import numpy as np

from . import metrics, neighbourhood, rules
from .config import SwarmConfig
from .vectors import clamp_speed, limit, unit


class Flock:
    """A population of boids in a bounded arena with disc obstacles.

    `obstacles` is an (K, 3) array of (x, y, radius). Pass None for none.
    """

    def __init__(self, config=None, obstacles=None, rng=None):
        self.cfg = config or SwarmConfig()
        self.rng = rng if rng is not None else np.random.default_rng(self.cfg.seed)
        self.obstacles = (np.zeros((0, 3)) if obstacles is None
                          else np.asarray(obstacles, dtype=float))
        # Counts how often the non-penetration safety net had to fire. The
        # steering is supposed to make this unnecessary; a non-zero value at
        # the end of a run means avoidance is under-tuned, so it is asserted
        # on in the tests rather than quietly tolerated.
        self.contacts = 0
        self.position, self.velocity = self._seed_state()

    # -- setup ------------------------------------------------------------
    def _seed_state(self):
        """Random positions clear of obstacles, random headings at max speed."""
        cfg = self.cfg
        w, h = cfg.arena
        pos = np.empty((cfg.n_agents, 2))

        placed = 0
        # Rejection sampling keeps the start state legal, so frame 0 is not
        # already inside an obstacle.
        for _ in range(10000):
            if placed >= cfg.n_agents:
                break
            p = self.rng.uniform([w * 0.05, h * 0.05], [w * 0.95, h * 0.95], size=2)
            if self._clearance(p[None, :]).min() > cfg.obstacle_margin * 0.5:
                pos[placed] = p
                placed += 1
        if placed < cfg.n_agents:
            raise RuntimeError("could not place %d agents clear of obstacles"
                               % cfg.n_agents)

        angle = self.rng.uniform(0.0, 2.0 * np.pi, size=cfg.n_agents)
        vel = np.stack([np.cos(angle), np.sin(angle)], axis=1) * cfg.max_speed
        return pos, vel

    def _clearance(self, position):
        """Distance from each point to the nearest obstacle surface."""
        if self.obstacles.size == 0:
            return np.full(position.shape[0], np.inf)
        d = np.linalg.norm(position[:, None, :] - self.obstacles[None, :, :2], axis=2)
        return (d - self.obstacles[None, :, 2]).min(axis=1)

    # -- dynamics ---------------------------------------------------------
    def acceleration(self, position=None, velocity=None):
        """Total steering acceleration, and the per-rule breakdown."""
        cfg = self.cfg
        p = self.position if position is None else position
        v = self.velocity if velocity is None else velocity

        nb = neighbourhood.build(p, v, cfg.perception_radius, cfg.fov_cos)

        # Steering rules compete for one budget: they all change *where* the
        # boid is pointing, and a real animal has a single bounded turn rate
        # to spend. Their sum is capped once, not individually, so a large
        # avoidance demand genuinely overrides cohesion instead of adding to
        # an already-saturated total.
        avoid, urgency = rules.obstacle_avoidance(p, v, self.obstacles, cfg)

        # Avoidance takes priority instead of being averaged in: the flocking
        # rules are faded out by the same urgency that fades avoidance in, so
        # a boid closing on an obstacle stops listening to its neighbours
        # first and rejoins the flock once it is clear.
        attenuate = (1.0 - cfg.obstacle_priority * urgency)[:, None]
        steering = {
            "separation": attenuate * cfg.w_separation * rules.separation(nb, v, cfg),
            "alignment": attenuate * cfg.w_alignment * rules.alignment(nb, v, cfg),
            "cohesion": attenuate * cfg.w_cohesion * rules.cohesion(nb, v, cfg),
            "obstacle": cfg.w_obstacle * avoid,
            "boundary": cfg.w_boundary * rules.boundary(p, v, cfg),
        }
        # Steering is projected onto the lateral axis before it is capped, so
        # the rules can only change heading. Reynolds' steer = desired - v
        # carries a -v term, so *every* simultaneously active rule subtracts
        # a full speed's worth of longitudinal acceleration whether or not it
        # wants to slow the boid down. With five rules live that is a large
        # phantom brake. Splitting the axes removes it by construction and
        # makes max_force mean what it claims: a bounded turn rate, giving a
        # minimum turn radius of v^2 / max_force.
        raw = sum(steering.values())
        v_hat = unit(v)
        longitudinal = np.einsum("ij,ij->i", raw, v_hat)[:, None] * v_hat
        turn = limit(raw - longitudinal, cfg.max_force)

        # Speed is then owned solely by the cruise controller, outside the
        # turn budget -- thrust and turn rate are independent for a flier.
        cruise = cfg.w_speed * rules.speed_regulation(v, cfg)

        parts = dict(steering, speed=cruise)
        return turn + cruise, parts, nb

    def step(self):
        """Advance one timestep with semi-implicit Euler."""
        cfg = self.cfg
        accel, _, _ = self.acceleration()

        self.velocity = clamp_speed(self.velocity + accel * cfg.dt,
                                    cfg.min_speed, cfg.max_speed)
        self.position = self.position + self.velocity * cfg.dt

        self._resolve_contacts()
        self._contain()
        return self

    def _resolve_contacts(self):
        """Safety net: eject anything that got inside an obstacle.

        Steering should prevent this outright. If it ever fires the boid is
        pushed back to the surface and its inward radial velocity removed,
        which is what a grazing contact would do physically.
        """
        if self.obstacles.size == 0:
            return
        for cx, cy, radius in self.obstacles:
            d = self.position - np.array([cx, cy])
            dist = np.linalg.norm(d, axis=1)
            inside = dist < radius
            if not np.any(inside):
                continue
            self.contacts += int(inside.sum())
            n = d[inside] / np.maximum(dist[inside], 1e-12)[:, None]
            self.position[inside] = np.array([cx, cy]) + n * radius
            radial = np.einsum("ij,ij->i", self.velocity[inside], n)
            self.velocity[inside] -= np.minimum(radial, 0.0)[:, None] * n

    def _contain(self):
        """Last-resort clamp so nothing can leave the arena entirely."""
        w, h = self.cfg.arena
        np.clip(self.position, [0.0, 0.0], [w, h], out=self.position)

    # -- running ----------------------------------------------------------
    def run(self, steps, record_every=1, trace=False):
        """Run `steps` timesteps, returning per-frame metrics.

        With trace=True the full position and velocity history comes back as
        well, which is what the renderer uses.
        """
        history = {"frame": [], "position": [], "velocity": []}
        series = {k: [] for k in
                  ("polarization", "milling", "mean_nn_distance",
                   "radius_of_gyration", "mean_speed")}

        for i in range(steps):
            if i % record_every == 0:
                for k, v in metrics.summarise(self.position, self.velocity).items():
                    series[k].append(v)
                if trace:
                    history["frame"].append(i)
                    history["position"].append(self.position.copy())
                    history["velocity"].append(self.velocity.copy())
            self.step()

        out = {k: np.asarray(v) for k, v in series.items()}
        if trace:
            out["position"] = np.asarray(history["position"])
            out["velocity"] = np.asarray(history["velocity"])
            out["frame"] = np.asarray(history["frame"])
        out["contacts"] = self.contacts
        return out


def default_obstacles(arena):
    """Three discs the flock has to negotiate, placed across its path.

    Sized and spaced so the gaps are wider than the separation radius but
    narrower than the flock at rest -- the group has to deform to get
    through rather than sailing past untouched.
    """
    w, h = arena
    return np.array([
        [w * 0.38, h * 0.30, 8.0],
        [w * 0.55, h * 0.68, 10.5],
        [w * 0.78, h * 0.36, 7.0],
    ])
