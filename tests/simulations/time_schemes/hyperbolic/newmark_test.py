# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np

from easyfea import time_schemes

from tests._numerics import rel_error
from .._reference import BETA, DT, GAMMA

hyperbolic = time_schemes.hyperbolic


def test_time_schemes_Newmark_evaluate_tnp1_applies_the_corrector():
    u_tn, v_tn, a_tn, u_tnp1 = np.random.default_rng(0).standard_normal((4, 6))

    u, speed, accel = hyperbolic.Newmark(DT).evaluate_tnp1(u_tnp1, u_tn, v_tn, a_tn)

    predictor = u_tn + DT * v_tn + DT**2 / 2 * (1 - 2 * BETA) * a_tn
    expected_a = (u_tnp1 - predictor) / (BETA * DT**2)
    assert u is u_tnp1
    assert rel_error(accel, expected_a) < 1e-12
    expected_v = v_tn + DT * ((1 - GAMMA) * a_tn + GAMMA * expected_a)
    assert rel_error(speed, expected_v) < 1e-12
