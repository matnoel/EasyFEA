# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""`EulerExplicit`: forward Euler, a the unknown, u and v advanced from step n."""

import numpy as np

from easyfea import time_schemes

from tests._numerics import rel_error
from .._reference import DT

hyperbolic = time_schemes.hyperbolic


def test_euler_explicit_unknown_is_a():
    assert hyperbolic.EulerExplicit(DT).unknown == "a"


def test_euler_explicit_evaluate_t_is_the_state_at_n_with_the_unknown_acceleration():
    u_tn, v_tn, a_tn, a = np.random.default_rng(0).standard_normal((4, 6))

    u_t, v_t, a_t = hyperbolic.EulerExplicit(DT).evaluate_t(a, u_tn, v_tn, a_tn)

    assert np.array_equal(u_t, u_tn)
    assert np.array_equal(v_t, v_tn)
    assert np.array_equal(a_t, a)


def test_euler_explicit_evaluate_tnp1_advances_u_and_v():
    u_tn, v_tn, a_tn, a = np.random.default_rng(1).standard_normal((4, 6))

    u, v, a_tnp1 = hyperbolic.EulerExplicit(DT).evaluate_tnp1(a, u_tn, v_tn, a_tn)

    assert rel_error(u, u_tn + DT * v_tn) < 1e-14
    assert rel_error(v, v_tn + DT * a) < 1e-14
    assert np.array_equal(a_tnp1, a)


def test_euler_explicit_coefs_put_only_the_mass_on_the_left():
    assert hyperbolic.EulerExplicit(DT).coefs == (0.0, 0.0, 1.0)
