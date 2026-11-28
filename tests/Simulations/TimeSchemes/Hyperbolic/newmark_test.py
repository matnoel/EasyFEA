# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np

from EasyFEA import TimeSchemes

from _numerics import rel_error
from .._reference import BETA, DT, GAMMA

Hyperbolic = TimeSchemes.Hyperbolic


def test_TimeSchemes_Newmark_Evaluate_np1_applies_the_corrector():
    u_n, v_n, a_n, u_np1 = np.random.default_rng(0).standard_normal((4, 6))

    u, speed, accel = Hyperbolic.Newmark(DT).Evaluate_np1(u_np1, u_n, v_n, a_n)

    predictor = u_n + DT * v_n + DT**2 / 2 * (1 - 2 * BETA) * a_n
    expected_a = (u_np1 - predictor) / (BETA * DT**2)
    assert u is u_np1
    assert rel_error(accel, expected_a) < 1e-12
    expected_v = v_n + DT * ((1 - GAMMA) * a_n + GAMMA * expected_a)
    assert rel_error(speed, expected_v) < 1e-12
