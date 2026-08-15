"""Tunable parameters for the flock.

Everything the simulation can be steered by lives here, so a run is fully
described by one object and a seed. Units are arena-units and seconds; the
arena is sized 16:9 so a render fills a video frame without letterboxing.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class SwarmConfig:
    # --- population and arena -------------------------------------------
    n_agents: int = 50
    arena: tuple = (160.0, 90.0)      # width, height (16:9)
    dt: float = 1.0 / 60.0

    # --- kinematic limits -----------------------------------------------
    # A minimum speed matters: real flocking animals cannot hover, and
    # without it the swarm can settle into a static clump that trivially
    # maximises the alignment metric.
    min_speed: float = 6.0
    max_speed: float = 16.0
    cruise_speed: float = 12.0        # speed regulation target
    k_speed: float = 2.6              # 1/s, gain on the cruise error
    max_force: float = 34.0           # steering acceleration limit

    # --- perception ------------------------------------------------------
    perception_radius: float = 36.0   # alignment + cohesion range
    separation_radius: float = 6.0    # short-range repulsion only
    # Reynolds gives each boid a blind arc behind it. 300 deg of vision
    # leaves a 60 deg rear blind spot.
    fov_degrees: float = 300.0

    # --- rule weights ----------------------------------------------------
    w_separation: float = 2.4
    w_alignment: float = 2.2
    w_cohesion: float = 1.7
    w_obstacle: float = 5.0
    w_boundary: float = 3.0
    w_speed: float = 1.0              # weight on the cruise-hold term

    # --- obstacle handling ----------------------------------------------
    obstacle_margin: float = 9.0      # start steering this far from surface
    lookahead: float = 0.7            # s of velocity projected ahead
    # How far the flocking rules are faded out at full avoidance urgency.
    # 1.0 suppresses them entirely; below that the boid keeps some of its
    # flocking instinct while dodging, which holds the group together at the
    # cost of cutting the obstacle margin finer.
    obstacle_priority: float = 0.85

    # --- boundary --------------------------------------------------------
    boundary_margin: float = 12.0     # soft wall thickness

    seed: int = 7

    def __post_init__(self):
        if self.separation_radius > self.perception_radius:
            raise ValueError("separation_radius must not exceed perception_radius")
        if self.min_speed > self.max_speed:
            raise ValueError("min_speed must not exceed max_speed")
        if not 0.0 < self.fov_degrees <= 360.0:
            raise ValueError("fov_degrees must be in (0, 360]")
        if not self.min_speed <= self.cruise_speed <= self.max_speed:
            raise ValueError("cruise_speed must lie within [min_speed, max_speed]")

    @property
    def fov_cos(self) -> float:
        """cos of the half-angle, precomputed for the visibility test."""
        return float(np.cos(np.radians(self.fov_degrees) / 2.0))
