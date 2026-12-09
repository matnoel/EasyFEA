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
from easyfea.utilities import mpi
from tests._builders import grid_mesh
from tests._owned import owned_nodes
from tests.simulations import _ranks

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
    assert simu.get_bc_dofs_dirichlet(ELASTIC).size == 4


# ----------------------------------------------
# Over the ranks, `make test-mpi`
# ----------------------------------------------


def _p2_space():
    """The cracked TRI3 plate with a P2 space, partitioned over the ranks."""
    mesh = _ranks.order_mesh(2)
    return mesh, mesh._get_function_space(ELASTIC)


@pytest.mark.mpi
def test_space_under_mpi_dof_owners_partition_the_dof_nodes():
    mesh, space = _p2_space()
    owners = space._dof_owners

    assert owners is not None and owners.shape == (space.num_nodes,)
    assert space.rank == mpi.RANK
    assert (owners >= 0).all() and (owners < mpi.SIZE).all()
    assert (owners != mpi.RANK).any(), "no ghost DOF on this rank"
    owned = space.global_nodes[owned_nodes(space)]
    ids = np.sort(np.concatenate(mpi.allgather(owned, mesh.comm)))
    assert np.array_equal(ids, np.arange(ids.size))


@pytest.mark.mpi
def test_space_under_mpi_global_nodes_are_unique_and_read_only():
    _, space = _p2_space()

    global_nodes = space.global_nodes

    assert not global_nodes.flags.writeable
    assert global_nodes.shape == (space.num_coords,)
    assert np.unique(global_nodes).size == global_nodes.size


@pytest.mark.mpi
def test_space_under_mpi_exchange_copies_the_owners_rows_onto_the_ghosts():
    mesh, space = _p2_space()
    exchange = space._get_exchange()
    assert exchange is not None and exchange.size == space._dof_nodes.size

    owners = space._dof_owners
    ids = space.global_nodes[space._dof_nodes].astype(float)
    values = np.where(owners == mpi.RANK, ids, -1.0)
    mpi._scatter_forward(values, exchange)

    is_ghost = (owners != mpi.RANK) & (owners >= 0)
    assert is_ghost.any()
    assert np.array_equal(values[owners >= 0], ids[owners >= 0])
    # built once
    assert space._get_exchange() is exchange


@pytest.mark.mpi
def test_space_under_mpi_pickled_rebuilds_its_exchange():
    _, space = _p2_space()
    space._get_exchange()

    state = space.__getstate__()

    assert state["_FunctionSpace__exchange"] is None
