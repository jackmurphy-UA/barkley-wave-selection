"""Time-dependent Barkley example for the final figure, extracted from the project simulation."""

import numpy as np

from .model import EPS, ZETA, reaction, recovery
from .waves import D0 as D

LENGTH, END_TIME, PROBE = 220.0, 80.0, 60.0


def slope(v):
    """Cell increments limited by minmod, with periodic neighbors."""
    left, right = v - np.roll(v, 1), np.roll(v, -1) - v
    return 0.5 * (np.sign(left) + np.sign(right)) * np.minimum(abs(left), abs(right))


def rhs(q, u, dx):
    # Reconstruct values on either side of each cell's right face.
    ul = u + 0.5 * slope(u)
    ur = np.roll(2 * u - ul, -1)
    flux_u = 0.25 * (ul**2 + ur**2) - 0.5 * np.maximum(abs(ul), abs(ur)) * (ur - ul)
    a = 0.5 * (u + np.roll(u, -1)) - ZETA
    ql = q + 0.5 * slope(q)
    qr = np.roll(2 * q - ql, -1)
    flux_q = a * np.where(a >= 0, ql, qr)
    # Account for the product rule because q has nonconservative advection.
    transport = (q * (a - np.roll(a, 1)) - (flux_q - np.roll(flux_q, 1))) / dx
    diffusion = D * (np.roll(q, 1) - 2 * q + np.roll(q, -1)) / dx**2
    f = reaction(q, u)
    g = recovery(q, u)
    return transport + diffusion + f, -(flux_u - np.roll(flux_u, 1)) / dx + EPS * g


def simulate(points=2200, frames=321):
    """Second-order SSP Runge-Kutta steps, with equally spaced saved times."""
    if points < 3 or frames < 2:
        raise ValueError("Need at least three cells and two sample times.")
    dx = LENGTH / points
    x = np.arange(points) * dx
    q = 0.8 * (np.tanh((x - 15) / 1.3) - np.tanh((x - 42) / 1.3))
    u = np.full_like(q, 2.0)
    times = np.linspace(0, END_TIME, frames)
    qs, us = np.empty((frames, points)), np.empty((frames, points))
    qs[0], us[0] = q, u
    limit = 0.72 / (2.1 / dx + 2 * D / dx**2 + 5)
    steps = int(np.ceil((times[1] - times[0]) / limit))
    dt = (times[1] - times[0]) / steps
    for i in range(1, frames):
        for _ in range(steps):
            dq, du = rhs(q, u, dx)
            q1, u1 = q + dt * dq, u + dt * du
            dq, du = rhs(q1, u1, dx)
            q, u = 0.5 * (q + q1 + dt * dq), 0.5 * (u + u1 + dt * du)
        qs[i], us[i] = q, u
    if not (np.isfinite(qs).all() and np.isfinite(us).all()):
        raise ArithmeticError("Non-finite PDE solution.")
    return x, times, qs, us
