# Reynolds Swarm

A vectorised Python implementation of [Craig Reynolds' boid flocking model](https://www.red3d.com/cwr/boid/) with measured order parameters, obstacle avoidance, and a card renderer.

<p align="center">
  <img src="media/flocking.mp4" width="720" alt="Flock simulation">
</p>

## What it does

50 boids navigate a bounded arena with three disc obstacles, following five steering rules:

| Rule | What it does |
|---|---|
| **Separation** | Short-range repulsion to maintain personal space |
| **Alignment** | Match the average heading of visible flockmates |
| **Cohesion** | Steer toward the centroid of visible flockmates |
| **Obstacle avoidance** | Look-ahead steering around discs with urgency priority |
| **Boundary** | Soft walls to keep the flock inside the arena |

Colour encodes heading: a disordered flock is a rainbow, an aligned one collapses to a single hue. The inset traces the polarization order parameter over time.

## Order parameters

The simulation reports five metrics every frame:

- **Polarization** (Phi) -- alignment order parameter, 1 = perfectly aligned
- **Milling** (M) -- rotational order, 1 = perfect vortex
- **Mean nearest-neighbour distance** -- how tightly packed the flock is
- **Radius of gyration** -- spatial spread about the centroid
- **Mean speed** -- average airspeed

## Install

```bash
pip install -r requirements.txt
```

## Quick start

```python
from swarm import Flock, SwarmConfig, default_obstacles

cfg = SwarmConfig(n_agents=50)
flock = Flock(cfg, obstacles=default_obstacles(cfg.arena))
result = flock.run(1800)  # 30 seconds at 60 Hz

print(result["polarization"][-1])  # final alignment
print(result["contacts"])          # obstacle penetrations (should be 0)
```

## Render a video

```bash
python scripts/render_card.py --out media/flocking.mp4
```

Options: `--seed`, `--agents`, `--frames`, `--fps`, `--no-obstacles`.

## Tests

```bash
pytest
```

94 tests covering the rules, neighbourhood queries, metrics, and end-to-end flock convergence.

## Project structure

```
swarm/
  config.py          # Tunable simulation parameters
  flock.py           # State, step, run loop
  rules.py           # Reynolds steering rules
  neighbourhood.py   # Spatial queries with FOV
  metrics.py         # Order parameters
  vectors.py         # 2D vector utilities
tests/
  test_flock.py      # End-to-end convergence
  test_rules.py      # Individual rule tests
  test_metrics.py    # Metric correctness
  test_neighbourhood.py
  test_vectors.py
scripts/
  render_card.py     # Matplotlib renderer -> mp4
```

## How it works

This is not a toy. Key design choices:

- **Lateral-only steering.** Rules change heading, not speed. The longitudinal axis is owned by a cruise controller, so a boid at the front of the group is not dragged backwards by cohesion.
- **Look-ahead avoidance.** The obstacle normal is evaluated at the closest point of approach along the flight path, not at the boid's current position. This prevents the normal from inverting on a dead-centre approach.
- **Urgency priority.** Avoidance fades in independently and suppresses the flocking rules via a shared attenuation factor, so a boid near an obstacle stops listening to its neighbours rather than averaging the two demands.
- **Safety net.** A non-penetration check ejects boids that get inside an obstacle and removes the inward radial velocity. Zero contacts in a run means avoidance is correctly tuned.

## License

MIT
