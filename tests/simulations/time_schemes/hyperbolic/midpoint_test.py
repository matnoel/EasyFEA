# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np

from easyfea import time_schemes

from tests._numerics import rel_error
from .._reference import DT

hyperbolic = time_schemes.hyperbolic


def test_time_schemes_Midpoint_evaluate_t_averages():
    u_tn, v_tn, a_tn, u_tnp1 = np.random.default_rng(0).standard_normal((4, 6))

    u_t, v_t, a_t = hyperbolic.Midpoint(DT).evaluate_t(u_tnp1, u_tn, v_tn, a_tn)

    v_tnp1 = 2 / DT * (u_tnp1 - u_tn) - v_tn
    a_tnp1 = 2 / DT * (v_tnp1 - v_tn) - a_tn
    assert rel_error(u_t, (u_tn + u_tnp1) / 2) < 1e-14
    assert rel_error(v_t, (v_tn + v_tnp1) / 2) < 1e-14
    assert rel_error(a_t, (a_tn + a_tnp1) / 2) < 1e-14
