"""Order parameters that say whether flocking actually happened.

"It looks like a flock" is not a result. These are the standard collective-
motion observables, so a run can be reported as numbers: how aligned the
group is, whether it is rotating, and how tightly it is packed.
"""
import numpy as np
from scipy.spatial import cKDTree

from .vectors import cross2, unit


def polarization(velocity):
    r"""Alignment order parameter.

    .. math:: \Phi = \left\| \frac{1}{N} \sum_i \hat{v}_i \right\|

    1 is a perfectly aligned flock. For N independent random headings the
    sum is a 2-D random walk of N unit steps, so the expectation is of order
    :math:`1/\sqrt{N}` -- the baseline a real result has to beat.
    """
    return float(np.linalg.norm(unit(velocity).mean(axis=0)))


def milling(position, velocity):
    r"""Rotational order parameter, measured about the flock centroid.

    .. math:: M = \left| \frac{1}{N} \sum_i (\hat{r}_i \times \hat{v}_i) \right|

    1 is a perfect mill (every boid circling the centre the same way), 0 is
    no net rotation. High :math:`\Phi` with low :math:`M` is a flock moving
    in a straight line; the reverse is a vortex.
    """
    centroid = position.mean(axis=0)
    r_hat = unit(position - centroid)
    v_hat = unit(velocity)
    return float(abs(cross2(r_hat, v_hat).mean()))


def mean_nearest_neighbour(position):
    """Average distance to the single closest flockmate.

    The direct measure of what separation is doing: it should settle near
    the separation radius, not collapse toward zero.
    """
    if position.shape[0] < 2:
        return float("nan")
    tree = cKDTree(position)
    d, _ = tree.query(position, k=2)   # k=1 is the point itself
    return float(d[:, 1].mean())


def radius_of_gyration(position):
    """RMS spread about the centroid -- how big the flock is."""
    centroid = position.mean(axis=0)
    return float(np.sqrt(((position - centroid) ** 2).sum(axis=1).mean()))


def expected_random_polarization(n_agents):
    r"""Mean :math:`\Phi` for N uniformly random headings.

    The resultant of N random unit steps in 2-D is Rayleigh distributed with
    :math:`\sigma = \sqrt{N/2}`, so :math:`\langle R \rangle = \sqrt{\pi N}/2`
    and

    .. math:: \langle \Phi \rangle = \frac{\langle R \rangle}{N}
                                   = \frac{1}{2}\sqrt{\frac{\pi}{N}}

    This is the disorder baseline. A polarization that does not clear it is
    not evidence of flocking.
    """
    return float(0.5 * np.sqrt(np.pi / n_agents))


def summarise(position, velocity):
    """All order parameters for one frame, as a plain dict."""
    return {
        "polarization": polarization(velocity),
        "milling": milling(position, velocity),
        "mean_nn_distance": mean_nearest_neighbour(position),
        "radius_of_gyration": radius_of_gyration(position),
        "mean_speed": float(np.linalg.norm(velocity, axis=1).mean()),
    }
