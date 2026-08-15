"""Who can see whom.

The three Reynolds rules all need the same thing: for every boid, the set of
flockmates inside its perception radius and in front of its blind spot. Doing
that with an N x N distance matrix is simple but quadratic in memory, so the
pairs come from a k-d tree instead and are then expanded into flat index
arrays that the rules can reduce over with np.add.at.

Only pairs closer than perception_radius are built once per step; separation
reuses them under a tighter distance mask rather than querying again.
"""
import numpy as np
from scipy.spatial import cKDTree

from .vectors import EPS, unit


class Neighbourhood:
    """Flattened, direction-aware neighbour pairs for one simulation step.

    Attributes are parallel arrays over *directed* pairs: entry k means
    "boid src[k] can see boid dst[k]". Every undirected pair appears twice,
    once in each direction, because visibility is not symmetric -- a boid
    behind another is inside its blind arc but not the reverse.

    Pairs are kept regardless of the field of view; `visible` flags which
    ones fall inside the observer's arc. Alignment and cohesion filter on it,
    separation deliberately does not -- see `rules.separation`.
    """

    __slots__ = ("src", "dst", "offset", "distance", "visible", "n_agents")

    def __init__(self, src, dst, offset, distance, visible, n_agents):
        self.src = src
        self.dst = dst
        self.offset = offset        # dst position minus src position
        self.distance = distance
        self.visible = visible
        self.n_agents = n_agents

    def __len__(self):
        return int(self.src.size)

    def counts(self, mask=None):
        """How many visible neighbours each boid has, shape (N,)."""
        c = np.zeros(self.n_agents)
        idx = self.src if mask is None else self.src[mask]
        np.add.at(c, idx, 1.0)
        return c

    def sum_over(self, values, mask=None):
        """Sum a per-neighbour quantity back onto each observing boid.

        `values` is indexed by pair, shape (P, D); the result is (N, D).
        """
        out = np.zeros((self.n_agents, values.shape[1]))
        idx = self.src if mask is None else self.src[mask]
        vals = values if mask is None else values[mask]
        np.add.at(out, idx, vals)
        return out


def build(positions, velocities, radius, fov_cos):
    """Find every visible neighbour pair within `radius`.

    A pair is kept in the src -> dst direction only if dst lies within the
    observer's field of view, measured from its heading. Boids that are
    stationary have no heading, so they are treated as seeing everything.
    """
    n = positions.shape[0]
    tree = cKDTree(positions)
    pairs = tree.query_pairs(radius, output_type="ndarray")

    if pairs.size == 0:
        empty_i = np.empty(0, dtype=np.intp)
        empty_f = np.empty((0, 2))
        return Neighbourhood(empty_i, empty_i, empty_f, np.empty(0),
                             np.empty(0, dtype=bool), n)

    i, j = pairs[:, 0], pairs[:, 1]
    delta = positions[j] - positions[i]

    # Expand to both directions.
    src = np.concatenate([i, j])
    dst = np.concatenate([j, i])
    offset = np.concatenate([delta, -delta])
    distance = np.linalg.norm(offset, axis=1)

    # Field-of-view test against the observer's heading.
    heading = unit(velocities)[src]
    bearing = unit(offset)
    moving = np.linalg.norm(heading, axis=1) > EPS
    cos_angle = np.einsum("ij,ij->i", heading, bearing)
    visible = (~moving) | (cos_angle >= fov_cos)

    return Neighbourhood(src, dst, offset, distance, visible, n)


def brute_force_pairs(positions, velocities, radius, fov_cos):
    """Reference implementation used only to test `build`.

    Deliberately the naive O(N^2) version with explicit loops, so a bug in
    the k-d tree path or in the pair flattening cannot hide behind shared
    code.
    """
    n = positions.shape[0]
    out = []
    for a in range(n):
        speed = float(np.linalg.norm(velocities[a]))
        for b in range(n):
            if a == b:
                continue
            d = positions[b] - positions[a]
            dist = float(np.linalg.norm(d))
            if dist > radius:      # cKDTree.query_pairs is inclusive of r
                continue
            if speed > EPS and dist > EPS:
                cos_angle = float(np.dot(velocities[a] / speed, d / dist))
                if cos_angle < fov_cos:
                    continue
            out.append((a, b))
    return sorted(out)
