"""Exploratory shooting, adapted from the earlier spatial-dynamics study."""

import numpy as np
from scipy.integrate import solve_ivp

from .model import EPS, LAMINAR, TURBULENT, field, jacobian
from .waves import D0, S0, unstable_vector


def shoot(front, d=D0, speed=S0, eps=EPS, delta=1e-6, length=400.0):
    """Follow one unstable ray. An early stop is not a connecting orbit."""
    start = LAMINAR if front else TURBULENT
    v = unstable_vector(jacobian(start, speed, d, eps))
    sign = (1 if front else -1) * np.sign(v[0])
    initial = start + delta * sign * v / np.linalg.norm(v)

    def bounds(xi, y):
        q, p, u = y
        return 1.0 - max(abs(q) / 20, abs(p) / 50, abs(u) / 5)

    def singularity(xi, y):
        return y[2] - speed - 1e-5

    bounds.terminal = singularity.terminal = True
    bounds.direction = singularity.direction = -1
    sol = solve_ivp(
        lambda xi, y: field(y, speed, d, eps),
        (0.0, length),
        initial,
        method="DOP853",
        max_step=0.01,
        rtol=1e-9,
        atol=1e-12,
        events=(bounds, singularity),
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    reason = "interval complete"
    if sol.t_events[0].size:
        reason = "state cutoff"
    if sol.t_events[1].size:
        reason = "near U=s"
    return sol.t, sol.y, reason
