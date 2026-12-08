# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np

from easyfea import time_schemes

from tests._numerics import rel_error
from .._reference import DT

hyperbolic = time_schemes.hyperbolic


def test_time_schemes_HHT_evaluate_t_shifts_the_displacement_only():
    alpha = 0.2
    scheme = hyperbolic.HHT(DT, alpha=alpha)
    u_tn, v_tn, a_tn, u_tnp1 = np.random.default_rng(0).standard_normal((4, 6))

    u_t, v_t, a_t = scheme.evaluate_t(u_tnp1, u_tn, v_tn, a_tn)
    _, v_tnp1, a_tnp1 = scheme.evaluate_tnp1(u_tnp1, u_tn, v_tn, a_tn)

    assert rel_error(u_t, (1 - alpha) * u_tnp1 + alpha * u_tn) < 1e-14
    assert np.array_equal(v_t, v_tnp1) and np.array_equal(a_t, a_tnp1)


def _spectral_radius(scheme: hyperbolic._Hyperbolic, omega: float) -> float:
    """Spectral radius of `scheme`'s step on the undamped spring ``a + omega² u = 0``."""

    def step(u_tn: float, v_tn: float, a_tn: float) -> np.ndarray:
        state = [np.array([value]) for value in (u_tn, v_tn, a_tn)]
        residual = lambda x: sum(  # noqa: E731
            c * f for c, f in zip((omega**2, 0, 1), scheme.evaluate_t(x, *state))
        )
        r0, r1 = residual(np.zeros(1)), residual(np.ones(1))
        x = -r0 / (r1 - r0)
        return np.concatenate(scheme.evaluate_tnp1(x, *state))

    amplification = np.column_stack([step(*row) for row in np.eye(3)])
    return float(np.abs(np.linalg.eigvals(amplification)).max())


def test_time_schemes_HHT_damps_the_high_frequencies():
    omega = 1000 / DT

    assert _spectral_radius(hyperbolic.Newmark(DT), omega) > 1 - 1e-9
    assert _spectral_radius(hyperbolic.HHT(DT, alpha=1 / 6), omega) < 0.9
