# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np

from EasyFEA import TimeSchemes

from _numerics import rel_error
from .._reference import DT

Hyperbolic = TimeSchemes.Hyperbolic


def test_TimeSchemes_HHT_Evaluate_shifts_the_displacement_only():
    alpha = 0.2
    scheme = Hyperbolic.HHT(DT, alpha=alpha)
    u_n, v_n, a_n, u_np1 = np.random.default_rng(0).standard_normal((4, 6))

    u_t, v_t, a_t = scheme.Evaluate(u_np1, u_n, v_n, a_n)
    _, v_np1, a_np1 = scheme.Evaluate_np1(u_np1, u_n, v_n, a_n)

    assert rel_error(u_t, (1 - alpha) * u_np1 + alpha * u_n) < 1e-14
    assert np.array_equal(v_t, v_np1) and np.array_equal(a_t, a_np1)


def _spectral_radius(scheme: Hyperbolic._Hyperbolic, omega: float) -> float:
    """Spectral radius of `scheme`'s step on the undamped spring ``a + omega² u = 0``."""

    def step(u_n: float, v_n: float, a_n: float) -> np.ndarray:
        state = [np.array([value]) for value in (u_n, v_n, a_n)]
        residual = lambda x: sum(  # noqa: E731
            c * f for c, f in zip((omega**2, 0, 1), scheme.Evaluate(x, *state))
        )
        r0, r1 = residual(np.zeros(1)), residual(np.ones(1))
        x = -r0 / (r1 - r0)
        return np.concatenate(scheme.Evaluate_np1(x, *state))

    amplification = np.column_stack([step(*row) for row in np.eye(3)])
    return float(np.abs(np.linalg.eigvals(amplification)).max())


def test_TimeSchemes_HHT_damps_the_high_frequencies():
    omega = 1000 / DT

    assert _spectral_radius(Hyperbolic.Newmark(DT), omega) > 1 - 1e-9
    assert _spectral_radius(Hyperbolic.HHT(DT, alpha=1 / 6), omega) < 0.9
