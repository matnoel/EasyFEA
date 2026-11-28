# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np

from EasyFEA import TimeSchemes

from _numerics import rel_error
from .._reference import DT

Hyperbolic = TimeSchemes.Hyperbolic


def test_TimeSchemes_Midpoint_Evaluate_averages():
    u_n, v_n, a_n, u_np1 = np.random.default_rng(0).standard_normal((4, 6))

    u_t, v_t, a_t = Hyperbolic.Midpoint(DT).Evaluate(u_np1, u_n, v_n, a_n)

    v_np1 = 2 / DT * (u_np1 - u_n) - v_n
    a_np1 = 2 / DT * (v_np1 - v_n) - a_n
    assert rel_error(u_t, (u_n + u_np1) / 2) < 1e-14
    assert rel_error(v_t, (v_n + v_np1) / 2) < 1e-14
    assert rel_error(a_t, (a_n + a_np1) / 2) < 1e-14
