# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Constraints: resolution defaults and the Lagrange constraint."""

import numpy as np
import pytest

from easyfea.solvers._constraints import Constraints, LagrangeConstraint, ResolType


def _lagrange() -> LagrangeConstraint:
    return LagrangeConstraint(np.array([0, 1]), np.array([1.0, -1.0]), 0.5)


def test_res_type_prints_its_value():
    assert [str(r) for r in ResolType] == ["R1", "R2", "R3"]


def test_constraints_resolution_defaults_to_r1_without_lagrange():
    constraints = Constraints(np.array([0]), np.array([1.0]))
    assert constraints.resolution == ResolType.R1


def test_constraints_resolution_defaults_to_r2_with_lagrange():
    constraints = Constraints(np.array([0]), np.array([1.0]), (_lagrange(),))
    assert constraints.resolution == ResolType.R2


def test_constraints_keep_an_explicit_resolution():
    constraints = Constraints(np.array([0]), np.array([1.0]), (), ResolType.R3)
    assert constraints.resolution == ResolType.R3


def test_constraints_reject_lagrange_with_another_resolution():
    with pytest.raises(NotImplementedError):
        Constraints(np.array([0]), np.array([1.0]), (_lagrange(),), ResolType.R3)


def test_constraints_need_one_value_per_known_dof():
    with pytest.raises(AssertionError):
        Constraints(np.array([0, 1]), np.array([1.0]))
