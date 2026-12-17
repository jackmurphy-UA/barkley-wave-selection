"""Reactions, equilibria and spatial dynamics in the report's normalization.

The reference study fixes r and zeta. Diffusion, response rate and wave
speed are the control variables of the boundary-value computation.
"""

import numpy as np
from scipy.optimize import brentq

R = 1.2
ZETA = 0.79
A = R + 0.1
EPS = 0.01


def reaction(q, u):
    return q * (R + u - 2 - A * (q - 1) ** 2)


def recovery(q, u):
    return 2 - u + 2 * q * (1 - u)


def q_plus(u):
    """Upper nonzero fast-equilibrium branch."""
    return 1 + np.sqrt((R + u - 2) / A)


UB = brentq(lambda u: recovery(q_plus(u), u), 1.0, 2.0, xtol=1e-14)
_QM = brentq(lambda q: reaction(q, 1 + 1 / (1 + 2 * q)), 0.01, 0.2)
LAMINAR = np.array([0.0, 0.0, 2.0])
MIDDLE = np.array([_QM, 0.0, 1 + 1 / (1 + 2 * _QM)])
TURBULENT = np.array([q_plus(UB), 0.0, UB])
STATES = {"L": LAMINAR, "M": MIDDLE, "T": TURBULENT}


def _denominator(u, speed):
    if np.any(np.abs(u - speed) < 1e-12):
        raise ValueError("The spatial equations are singular at U = s.")
    return u - speed


def field(state, speed, d, eps):
    """Spatial vector field for a state (Q,P,U) or an array with shape (3,n)."""
    q, p, u = state
    return np.array(
        [
            p,
            ((u - ZETA - speed) * p - reaction(q, u)) / d,
            eps * recovery(q, u) / _denominator(u, speed),
        ]
    )


def jacobian(state, speed, d, eps):
    """Full derivative in (Q,P,U), including terms that vanish only at equilibria."""
    q, p, u = state
    den = _denominator(u, speed)
    fq = R + u - 2 - A * (q - 1) ** 2 - 2 * A * q * (q - 1)
    return np.array(
        [
            [0, 1, 0],
            [-fq / d, (u - ZETA - speed) / d, (p - q) / d],
            [
                2 * eps * (1 - u) / den,
                0,
                eps * (-(1 + 2 * q) / den - recovery(q, u) / den**2),
            ],
        ]
    )


def spectrum(state, speed, d, eps):
    """Eigenvalues in descending order of real part."""
    vals = np.linalg.eigvals(jacobian(state, speed, d, eps))
    return vals[np.argsort(-vals.real, kind="stable")]
