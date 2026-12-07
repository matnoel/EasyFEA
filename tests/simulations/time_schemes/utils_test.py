# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np

from EasyFEA import time_schemes

from ._reference import BETA, DT, GAMMA

hyperbolic = time_schemes.hyperbolic

ALPHA_HHT = 1 / 6
BETA_HHT, GAMMA_HHT = (1 + ALPHA_HHT) ** 2 / 4, 0.5 + ALPHA_HHT
COEFS = {
    "newmark": (hyperbolic.Newmark, {}, (1, GAMMA / (BETA * DT), 1 / (BETA * DT**2))),
    "hht": (
        hyperbolic.HHT,
        {"alpha": ALPHA_HHT},
        (1 - ALPHA_HHT, GAMMA_HHT / (BETA_HHT * DT), 1 / (BETA_HHT * DT**2)),
    ),
    "midpoint": (hyperbolic.Midpoint, {}, (0.5, 1 / DT, 2 / DT**2)),
    "euler_implicit": (hyperbolic.EulerImplicit, {}, (1, 1 / DT, 1 / DT**2)),
    "euler_explicit": (hyperbolic.EulerExplicit, {}, (0, 0, 1)),
}


def test_time_schemes_Elliptic_evaluate_t_is_the_unknown_alone():
    x = np.arange(3.0)

    assert time_schemes.Elliptic().evaluate_t(x, 0, 0, 0) == (x, None, None)


def test_time_schemes_coefs_are_the_chain_rule_factors(subtests):
    for name, (scheme, params, expected) in COEFS.items():
        with subtests.test(scheme=name):
            coefs = scheme(DT, **params).coefs

            assert np.allclose(coefs, expected, rtol=1e-14)


def test_time_schemes_Parabolic_coefs():
    assert time_schemes.Parabolic(DT, alpha=0.5).coefs == (1, 1 / (0.5 * DT), 0)


def test_time_schemes_Elliptic_evaluate_tnp1_leaves_v_and_a():
    assert time_schemes.Elliptic().evaluate_tnp1(np.zeros(1), 0, 0, 0)[1:] == (
        None,
        None,
    )


LOAD_SHARES = {
    "elliptic": (time_schemes.Elliptic(), 1),
    "parabolic": (time_schemes.Parabolic(DT), 1),
    "newmark": (hyperbolic.Newmark(DT), 1),
    "hht": (hyperbolic.HHT(DT, alpha=ALPHA_HHT), 1 - ALPHA_HHT),
    "midpoint": (hyperbolic.Midpoint(DT), 0.5),
    "euler_implicit": (hyperbolic.EulerImplicit(DT), 1),
    "euler_explicit": (hyperbolic.EulerExplicit(DT), 0),
}
"""Each scheme and the share of the end-of-step load its evaluation point takes."""


def test_time_schemes_evaluate_load_blends_the_step_loads_like_the_evaluation_point(
    subtests,
):
    F_tn, F_tnp1 = np.array([1.0, 2.0]), np.array([5.0, -3.0])
    for name, (scheme, share) in LOAD_SHARES.items():
        with subtests.test(scheme=name):
            load = scheme.evaluate_load(F_tn, F_tnp1)

            assert np.allclose(load, share * F_tnp1 + (1 - share) * F_tn, rtol=1e-14)
