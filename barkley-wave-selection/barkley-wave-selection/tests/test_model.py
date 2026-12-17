"""Checks independent of the reference CSV files."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from barkley import model, patch, waves
from barkley.shooting import shoot

PARAMS = (waves.S0, waves.D0, model.EPS)


class SpatialTests(unittest.TestCase):
    def test_equilibria_are_stationary(self):
        self.assertAlmostEqual(model.TURBULENT[0], 1.58188486, places=7)
        for name, y in model.STATES.items():
            with self.subTest(state=name):
                assert_allclose(model.field(y, *PARAMS), 0, atol=1e-11)
                self.assertAlmostEqual(y[2], 1 + 1 / (1 + 2 * y[0]), places=11)

    def test_jacobian_on_and_off_equilibria(self):
        # Nonzero P and g are essential to detect both missing terms.
        for y in [*model.STATES.values(), np.array([0.8, 0.5, 1.6])]:
            h = 1e-6
            fd = np.column_stack(
                [
                    (model.field(y + h * e, *PARAMS) - model.field(y - h * e, *PARAMS))
                    / (2 * h)
                    for e in np.eye(3)
                ]
            )
            assert_allclose(model.jacobian(y, *PARAMS), fd, atol=2e-8, rtol=1e-7)

    def test_singular_surface(self):
        for func in [model.field, model.jacobian]:
            with self.assertRaises(ValueError):
                func((0, 0, waves.S0), *PARAMS)

    def test_saddle_dimensions(self):
        for name, count in [("L", 1), ("M", 2), ("T", 1)]:
            spectrum = model.spectrum(model.STATES[name], *PARAMS)
            self.assertEqual(np.count_nonzero(spectrum.real > 0), count)

    def test_shooting_orientation(self):
        for front in [True, False]:
            _, state, reason = shoot(front, length=0.05)
            self.assertEqual(reason, "interval complete")
            self.assertEqual(bool(state[0, -1] > state[0, 0]), front)


class SelectionTests(unittest.TestCase):
    def test_singular_crossing(self):
        self.assertAlmostEqual(waves.D0, 0.12861304646, places=10)
        self.assertAlmostEqual(waves.S0, 0.66576108146, places=10)
        self.assertAlmostEqual(
            waves.singular_speed(waves.D0, False), waves.S0, places=12
        )

    def test_adjoint_slopes(self):
        sf, sb, d1, s1 = waves.crossing_slopes()
        assert_allclose(
            [sf, sb, d1, s1],
            [-0.11106325, 0.62721640, -0.24992964, 0.41773783],
            atol=1e-8,
            rtol=0,
        )
        self.assertAlmostEqual(
            sb - sf + (2 - model.UB) * d1 / (2 * waves.D0), 0, places=12
        )

    def test_equal_speed_pair(self):
        sf, sb = waves.pair(waves.D0, model.EPS)
        self.assertAlmostEqual(sb - sf, 0.00736121, places=7)
        d, sf, sb = waves.crossing(model.EPS)
        self.assertLess(abs(sf - sb), 1e-9)
        assert_allclose([d, sf], [0.12616455358, 0.66985716125], atol=5e-9, rtol=0)

    def test_wave_phase_and_matching(self):
        for front in [True, False]:
            sol, _ = waves.solve_wave(waves.D0, model.EPS, front)
            y = sol.y[:, 0]
            assert_allclose(y[:3], y[3:], atol=1e-9)
            self.assertAlmostEqual(
                y[0], model.q_plus(2 if front else model.UB) / 2, places=8
            )
            self.assertGreater(waves.diagnostics(sol, front)["min_u_minus_s"], 0.5)


class PeriodicTests(unittest.TestCase):
    def test_constant_equilibria(self):
        for q, _, u in model.STATES.values():
            state = patch.rhs(np.full(20, q), np.full(20, u), 0.1)
            assert_allclose(state, 0, atol=1e-12)

    def test_nonconservative_transport(self):
        x = np.arange(32) * 2 * np.pi / 32
        q = np.full_like(x, 0.7)
        u = 1.5 + 0.2 * np.sin(x)
        dq, du = patch.rhs(q, u, 2 * np.pi / 32)
        assert_allclose(dq, model.reaction(q, u), atol=1e-12)
        self.assertAlmostEqual(
            du.sum(), model.EPS * model.recovery(q, u).sum(), places=11
        )
