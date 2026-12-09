# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Tests of the function space a field lives on."""

import numpy as np
import pytest

from easyfea import ElemType, models, simulations
from easyfea.fem._function_space import _FunctionSpace
from easyfea.geoms import Domain
from tests._builders import grid_mesh

ELASTIC = simulations.Elastic.problem_type


@pytest.fixture
def box_p2(unit_box):
    """The 2 × 2 × 2 TETRA4 box with a P2 space: 27 geometry nodes, 125 DOF nodes."""
    mesh = unit_box(ElemType.TETRA4)
    mesh_p2 = mesh._with_function_space(ELASTIC, 2)
    return mesh, mesh_p2._get_function_space(ELASTIC)


def test_iso_space_numbers_the_mesh_nodes_as_they_are():
    mesh = grid_mesh()
    space = mesh._get_function_space(ELASTIC)
    group = mesh.group_elem
    assert space.num_nodes == mesh.num_nodes and space.order == 1
    assert np.array_equal(space.get_connect(group), group.connect)
    assert np.array_equal(space.get_dof_nodes(mesh.nodes), mesh.nodes)
    assert np.array_equal(space.coord, mesh.coord)


def test_get_assembly_lists_each_element_dofs_node_major():
    mesh = grid_mesh()
    space = mesh._get_function_space(ELASTIC)
    group = mesh.group_elem
    assembly = space.get_assembly(group, 2)
    assert assembly.shape == (group.num_elements, 8)
    assert np.array_equal(
        assembly[0, :4],
        [2 * group.connect[0, 0] + d for d in (0, 1)]
        + [2 * group.connect[0, 1] + d for d in (0, 1)],
    )


def test_get_dofs_orders_node_major_and_selects_components():
    space = grid_mesh()._get_function_space(ELASTIC)
    nodes = np.array([1, 3])
    assert np.array_equal(space.get_dofs(nodes, 2), [2, 3, 6, 7])
    assert np.array_equal(space.get_dofs(nodes, 2, [1]), [3, 7])


def test_private_dof_helpers_follow_the_node_major_layout():
    assert np.array_equal(
        _FunctionSpace._get_dofs(np.array([7, 9]), 2), [14, 15, 18, 19]
    )
    assembly = np.array([[0, 1], [2, 3]])
    assert np.array_equal(
        _FunctionSpace._get_rows(assembly), [[0, 0, 1, 1], [2, 2, 3, 3]]
    )
    assert np.array_equal(
        _FunctionSpace._get_columns(assembly), [[0, 1, 0, 1], [2, 3, 2, 3]]
    )
    assert _FunctionSpace._get_dofs(np.zeros((0, 4), dtype=int), 2).shape == (0, 8)


def test_p2_space_on_tetra4_adds_the_mid_nodes(box_p2):
    mesh, space = box_p2
    assert space.order == 2
    assert space.num_nodes > mesh.num_nodes and space.coord.shape == (
        space.num_coords,
        3,
    )
    assert np.allclose(space.coord[: mesh.num_nodes], mesh.coord)


def test_get_mesh_is_the_partner_mesh_numbered_as_the_rows(box_p2):
    _, space = box_p2
    mesh = space.get_mesh()
    assert mesh.elem_type == ElemType.TETRA10
    assert mesh.num_nodes == space.num_nodes


def test_get_mesh_values_returns_the_geometry_nodes_of_a_dof_vector(box_p2):
    mesh, space = box_p2
    values = np.arange(space.num_nodes, dtype=float)
    mesh_values = space.get_mesh_values(values, 1)
    assert mesh_values.shape == (mesh.num_nodes, 1)
    assert np.array_equal(mesh_values[:, 0], values[: mesh.num_nodes])


def test_get_node_values_is_identity_when_every_node_carries_a_dof(box_p2):
    _, space = box_p2
    values = np.arange(space.num_coords * 2, dtype=float)
    assert space.get_node_values(values, 2) is values


def test_get_node_values_zeroes_the_nodes_without_a_dof(unit_box):
    mesh_p1 = unit_box(ElemType.TETRA10)._with_function_space(ELASTIC, 1)
    space = mesh_p1._get_function_space(ELASTIC)
    values = np.ones(space.num_nodes)
    full = space.get_node_values(values, 1)
    assert full.size == space.num_coords and full.sum() == space.num_nodes


def test_get_dof_nodes_skips_the_nodes_without_a_dof(subtests):
    """P1 on a QUAD9 numbers its vertices first, so no row table holds the mid nodes."""
    contour = Domain((0, 0), (1, 1), 1.0)
    mesh = contour.create_mesh_2d([], ElemType.QUAD9, is_organised=True)
    mesh_p1 = mesh._with_function_space(ELASTIC, 1)
    space = mesh_p1._get_function_space(ELASTIC)
    vertices = mesh.group_elem.connect[:, : mesh.group_elem.num_vertices].ravel()
    for name, ids, expected in (
        ("every node", mesh.nodes, np.sort(vertices)),
        ("mid nodes only", np.setdiff1d(mesh.nodes, vertices), []),
    ):
        with subtests.test(name):
            assert np.array_equal(space.get_dof_nodes(ids), expected)
    simu = simulations.Elastic(mesh_p1, models.elastic.Isotropic(2))
    nodes_left = mesh_p1.get_nodes_where(lambda x, y, z: x == 0)
    simu.add_dirichlet(nodes_left, [0, 0], ["x", "y"])
    assert simu.bc_dofs_dirichlet(ELASTIC).size == 4
