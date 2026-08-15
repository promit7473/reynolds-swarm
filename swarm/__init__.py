"""Reynolds flocking with measured order parameters.

    from swarm import Flock, SwarmConfig, default_obstacles

    flock = Flock(SwarmConfig(n_agents=50),
                  obstacles=default_obstacles((160.0, 90.0)))
    result = flock.run(1800)
    print(result["polarization"][-1])
"""
from .config import SwarmConfig
from .flock import Flock, default_obstacles
from .metrics import (expected_random_polarization, mean_nearest_neighbour,
                      milling, polarization, radius_of_gyration, summarise)

__all__ = [
    "Flock", "SwarmConfig", "default_obstacles",
    "polarization", "milling", "mean_nearest_neighbour",
    "radius_of_gyration", "expected_random_polarization", "summarise",
]
