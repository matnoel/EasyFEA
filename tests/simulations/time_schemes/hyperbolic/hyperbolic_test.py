# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""`_Hyperbolic` carries a strictly positive `dt` and the roles u, v, a."""

import pytest

from easyfea import time_schemes

hyperbolic = time_schemes.hyperbolic


def test_hyperbolic_integrates_the_three_roles():
    assert hyperbolic._Hyperbolic.roles == ("u", "v", "a")


def test_hyperbolic_keeps_dt():
    assert hyperbolic.EulerImplicit(0.25).dt == 0.25


@pytest.mark.parametrize("dt", [0.0, -1.0])
def test_hyperbolic_rejects_a_dt_that_is_not_strictly_positive(dt):
    with pytest.raises(Exception):
        hyperbolic.EulerImplicit(dt)
