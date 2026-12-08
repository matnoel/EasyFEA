# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pytest
import numpy as np

from easyfea.fem import BoundaryCondition, LagrangeCondition

UNKNOWNS = ["x", "y", "z"]


def _condition(problem_type: str = "elastic", value: float = 1.0) -> BoundaryCondition:
    """x and z of nodes 0 and 2."""
    nodes = np.array([0, 2])
    dofs = BoundaryCondition.get_dofs_nodes(UNKNOWNS, nodes, ["x", "z"])
    return BoundaryCondition(
        problem_type,
        nodes,
        dofs,
        ["x", "z"],
        np.full(dofs.size, value),
        "clamped",
    )


def test_boundary_condition_keeps_its_description():
    assert _condition().description == "clamped"


def test_boundary_condition_needs_whole_nodes_of_dofs():
    with pytest.raises(AssertionError):
        BoundaryCondition("elastic", [0, 1], [0, 1, 2], ["x"], [0, 0, 0], "")


def test_boundary_condition_problem_type_is_the_given_one():
    assert _condition("thermal").problem_type == "thermal"


def test_boundary_condition_nodes_are_a_copy():
    bc = _condition()

    bc.nodes[:] = -1

    assert np.array_equal(bc.nodes, [0, 2])


def test_boundary_condition_dofs_are_a_copy():
    bc = _condition()

    bc.dofs[:] = -1

    assert np.array_equal(bc.dofs, [0, 2, 6, 8])


def test_boundary_condition_dofs_values_are_a_float_copy():
    bc = _condition(value=3)

    bc.dofs_values[:] = -1

    assert bc.dofs_values.dtype == float
    assert np.array_equal(bc.dofs_values, [3, 3, 3, 3])


def test_boundary_condition_unknowns_are_a_copy():
    bc = _condition()

    bc.unknowns.append("y")

    assert bc.unknowns == ["x", "z"]


def test_boundary_condition_get_num_bc_counts_the_conditions_of_a_problem():
    conditions = [_condition("elastic"), _condition("thermal"), _condition("elastic")]

    assert BoundaryCondition.get_num_bc("elastic", conditions) == 2
    assert BoundaryCondition.get_num_bc("damage", conditions) == 0


def test_boundary_condition_get_dofs_concatenates_the_dofs_of_a_problem():
    conditions = [_condition("elastic"), _condition("thermal"), _condition("elastic")]

    dofs = BoundaryCondition.get_dofs("elastic", conditions)

    assert np.array_equal(dofs, [0, 2, 6, 8] * 2)
    assert BoundaryCondition.get_dofs("damage", conditions).dtype == int


def test_boundary_condition_get_values_concatenates_the_values_of_a_problem():
    conditions = [_condition("elastic", 1), _condition("thermal", 2)]
    conditions.append(_condition("elastic", 3))

    values = BoundaryCondition.get_values("elastic", conditions)

    assert np.array_equal(values, [1] * 4 + [3] * 4)


def test_boundary_condition_get_dofs_nodes_numbers_node_by_node():
    """dof = node · len(available_unknowns) + index of the unknown."""
    dofs = BoundaryCondition.get_dofs_nodes(UNKNOWNS, [[1], [4]], ["z", "x"])

    assert np.array_equal(dofs, [5, 3, 14, 12])


def test_boundary_condition_get_dofs_nodes_rejects_an_unknown_direction():
    with pytest.raises(ValueError, match="rz"):
        BoundaryCondition.get_dofs_nodes(UNKNOWNS, [0, 1], ["x", "rz"])


def test_lagrange_condition_is_a_boundary_condition_with_coefficients():
    """u0 - u1 = 0: two dofs, one value."""
    bc = LagrangeCondition("elastic", [0, 1], [0, 2], ["x"], [0.0], [1, -1])

    assert isinstance(bc, BoundaryCondition)
    assert bc.description == ""
    assert bc.dofs.size == 2 and bc.dofs_values.size == 1


def test_lagrange_condition_lagrange_coefs_are_a_copy():
    bc = LagrangeCondition("elastic", [0, 1], [0, 2], ["x"], [0.0], [1, -1])

    bc.lagrange_coefs[:] = 0

    assert np.array_equal(bc.lagrange_coefs, [1, -1])


def test_boundary_condition__get_components_indexes_the_unknowns():
    assert BoundaryCondition._get_components(UNKNOWNS, ["z", "x"]) == [2, 0]


def test_boundary_condition__get_components_rejects_an_unknown_direction():
    with pytest.raises(ValueError, match="direction"):
        BoundaryCondition._get_components(UNKNOWNS, ["t"])
