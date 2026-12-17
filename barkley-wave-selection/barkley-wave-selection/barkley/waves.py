"""Singular layers, adjoint quadrature and spatial collocation (Sections 3–5)."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad, solve_bvp
from scipy.optimize import brentq
from scipy.special import expit

from .model import LAMINAR, TURBULENT, UB, ZETA, A, field, jacobian, q_plus, recovery


def layer_factor(u):
    # q_plus - 2*q_minus, using q_plus + q_minus = 2.
    return 3 * q_plus(u) - 4


D0 = 2 / A * ((2 - UB) / (layer_factor(2.0) + layer_factor(UB))) ** 2


def singular_speed(d, front):
    u, sign = (2.0, -1) if front else (UB, 1)
    return u - ZETA + sign * np.sqrt(d * A / 2) * layer_factor(u)


def inner_speed_slope(d, front):
    """Formal derivative ds/d(eps) from the adjoint solvability integral."""
    u = 2.0 if front else UB
    height = q_plus(u)
    speed = singular_speed(d, front)
    k = height * np.sqrt(A / (2 * d))
    drift = u - ZETA - speed
    final_fast_q = height if front else 0.0
    forcing = recovery(final_fast_q, u) / (u - speed)
    sign = 1 if front else -1

    def integrand(h, numerator):
        # h = k*xi; use both logistic tails to avoid cancellation.
        z = expit(h)
        w = expit(-h)
        q = height * (z if front else w)
        p = sign * k * height * z * w
        v = forcing * np.logaddexp(0.0, h) / k
        adjoint = np.exp(-drift * h / (d * k)) * p
        factor = (p - q) * v if numerator else p
        return adjoint * factor / k

    def integral(numerator):
        return quad(
            integrand, -80.0, 80.0, args=(numerator,), epsabs=1e-12, epsrel=1e-12
        )[0]

    return integral(True) / integral(False)


def crossing_slopes():
    sigma_f = inner_speed_slope(D0, True)
    sigma_b = inner_speed_slope(D0, False)
    factor = np.sqrt(A / (2 * D0)) / 2
    front_d = -factor * layer_factor(2)
    back_d = factor * layer_factor(UB)
    diffusion_slope = (sigma_f - sigma_b) / (back_d - front_d)
    speed_slope = sigma_f + front_d * diffusion_slope
    return sigma_f, sigma_b, diffusion_slope, speed_slope


def unstable_vector(matrix):
    values, vectors = np.linalg.eig(matrix)
    indices = np.flatnonzero(values.real > 0)
    if len(indices) != 1 or abs(values[indices[0]].imag) > 1e-9:
        raise ValueError("Endpoint must have one real unstable eigenvalue.")
    vector = vectors[:, indices[0]].real
    # Consistent sign for finite-difference evaluation of the boundary Jacobian.
    return vector / vector[np.argmax(np.abs(vector))]


@dataclass(frozen=True)
class Mesh:
    left: float = 8.0
    right_scale: float = 18.0  # Right endpoint is right_scale / eps.
    nodes: int = 180
    tol: float = 2e-7


BASE = Mesh()
REFINED = Mesh(left=11, right_scale=26, nodes=260, tol=2e-8)
S0 = singular_speed(D0, True)


def solve_wave(d, eps, front, mesh=BASE):
    """Fit a front (True) or back (False) and its speed on a split interval.

    Both halves run from the jump at t=0 to their far endpoint at t=1.
    The first three components are X(-left*t), the last three X(right_x(t)).
    """
    if not (np.isfinite(d) and d > 0 and np.isfinite(eps) and eps > 0):
        raise ValueError("The finite-recovery solver requires D > 0 and epsilon > 0.")

    start, end = (LAMINAR, TURBULENT) if front else (TURBULENT, LAMINAR)
    speed0 = singular_speed(d, front)
    q_jump = q_plus(start[2])
    half_amplitude = q_jump / 2.0
    k = np.sqrt(A / (2 * d)) * q_jump
    t = np.linspace(0.0, 1.0, mesh.nodes)
    stretch = np.log1p(mesh.right_scale / (5 * eps))

    def right_x(t):
        return 5 * np.expm1(stretch * t)

    def guess(x):
        # Frozen logistic fast layer and an exponential guess for the slow tail.
        rate = 4.0 if front else 1.0 / (2 - speed0)
        tail = np.exp(-eps * rate * np.maximum(x, 0.0))
        u = end[2] + (start[2] - end[2]) * tail
        du = np.where(x > 0, -eps * rate * (u - end[2]), 0.0)
        sign = 1 if front else -1
        sigmoid = expit(sign * k * x)
        top = q_plus(u) if front else q_jump
        dtop = du / (2 * A * (top - 1)) if front else 0.0
        q = top * sigmoid
        p = dtop * sigmoid + top * sign * k * sigmoid * (1 - sigmoid)
        return np.array([q, p, u])

    def rhs(t, y, par):
        return np.vstack(
            (
                -mesh.left * field(y[:3], par[0], d, eps),
                5 * stretch * np.exp(stretch * t) * field(y[3:], par[0], d, eps),
            )
        )

    def boundary(center, ends, par):
        left = ends[:3] - start
        right = ends[3:] - end
        unstable = unstable_vector(jacobian(start, par[0], d, eps))
        adjoint = unstable_vector(jacobian(end, par[0], d, eps).T)
        # Left offset lies in the unstable line. Right offset lies in the
        # stable plane, which is orthogonal to the left unstable eigenvector.
        return np.r_[
            center[:3] - center[3:],
            center[0] - half_amplitude,
            left[1:] - left[0] * unstable[1:] / unstable[0],
            np.dot(right, adjoint),
        ]

    y = np.vstack((guess(-mesh.left * t), guess(right_x(t))))
    solution = solve_bvp(
        rhs,
        boundary,
        t,
        y,
        p=[speed0],
        tol=mesh.tol,
        bc_tol=mesh.tol * 0.01,
        max_nodes=16000,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    if min(solution.y[2].min(), solution.y[5].min()) <= solution.p[0]:
        raise RuntimeError("Computed wave left the reference region U > s.")
    return solution, right_x


def pair(d, eps, mesh=BASE):
    return tuple(
        float(solve_wave(d, eps, front, mesh)[0].p[0]) for front in (True, False)
    )


def crossing(eps, mesh=BASE):
    """Return (diffusion, front speed, back speed) on the reference branch."""

    def gap(d):
        sf, sb = pair(d, eps, mesh)
        return sb - sf

    d = brentq(gap, 0.117, 0.143, xtol=2e-12)
    sf, sb = pair(d, eps, mesh)
    return d, sf, sb


def diagnostics(sol, front):
    """Measure truncation, collocation and sampled distance from U=s."""
    start, end = (LAMINAR, TURBULENT) if front else (TURBULENT, LAMINAR)
    endpoints = sol.y[:, -1]
    return {
        "departure_distance": np.linalg.norm(endpoints[:3] - start),
        "arrival_distance": np.linalg.norm(endpoints[3:] - end),
        "max_rms_residual": sol.rms_residuals.max(),
        "min_u_minus_s": min(sol.y[2].min(), sol.y[5].min()) - sol.p[0],
        "nodes_per_half": sol.x.size,
    }
