"""Small vector helpers shared by the rules and the metrics.

These all handle the zero vector explicitly. A boid momentarily at rest, or
sitting exactly on the flock centroid, would otherwise divide by zero and
poison the whole state array with NaN on the next step.
"""
import numpy as np

EPS = 1e-12


def norms(v):
    """Row-wise magnitude, shape (N,)."""
    return np.linalg.norm(v, axis=1)


def unit(v):
    """Row-wise normalisation; zero rows stay zero rather than becoming NaN."""
    n = norms(v)
    out = np.zeros_like(v)
    nz = n > EPS
    out[nz] = v[nz] / n[nz, None]
    return out


def limit(v, max_norm):
    """Scale down any row longer than max_norm, leaving shorter rows alone."""
    n = norms(v)
    out = v.copy()
    over = n > max_norm
    out[over] = v[over] / n[over, None] * max_norm
    return out


def clamp_speed(vel, min_speed, max_speed):
    """Hold every speed inside [min_speed, max_speed], preserving direction.

    Rows that are exactly zero have no direction to preserve, so they are
    left at zero for the caller to seed.
    """
    n = norms(vel)
    out = vel.copy()
    nz = n > EPS
    scale = np.ones_like(n)
    scale[nz & (n > max_speed)] = max_speed / n[nz & (n > max_speed)]
    scale[nz & (n < min_speed)] = min_speed / n[nz & (n < min_speed)]
    out[nz] = vel[nz] * scale[nz, None]
    return out


def cross2(a, b):
    """Scalar z-component of the 2-D cross product, row-wise."""
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
