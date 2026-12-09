# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Tests of the helpers shared by the IO and Viz front-ends."""

import numpy as np
import pytest

from easyfea import ElemType, models, simulations
from easyfea.io._utils import (
    _check_gathered,
    _get_space_coord,
    _get_values,
    _init_obj,
    _get_sampled_iterations,
)
from easyfea.utilities import mpi
from tests._builders import grid_mesh
from tests.simulations import _ranks


def test_sampled_iterations_spreads_evenly_with_both_ends():
    assert np.array_equal(_get_sampled_iterations(10, 4), [0, 3, 6, 9])


def test_sampled_iterations_keeps_every_iteration_when_few():
    assert np.array_equal(_get_sampled_iterations(3, 10), [0, 1, 2])
    assert np.array_equal(_get_sampled_iterations(1, 5), [0])


def test_init_obj_of_a_mesh_and_of_a_group_elem_has_no_simulation():
    mesh = grid_mesh()
    simu, same, coord, in_dim = _init_obj(mesh)
    assert simu is None and same is mesh and in_dim == 2
    assert np.array_equal(coord, mesh.coord)
    simu, wrapped, coord, in_dim = _init_obj(mesh.group_elem)
    assert simu is None and wrapped.num_elements == mesh.num_elements


def test_init_obj_refuses_anything_else():
    with pytest.raises(NotImplementedError):
        _init_obj(3)


def test_init_obj_of_a_simulation_deforms_by_the_factor(bar_simu):
    _, mesh, coord, in_dim = _init_obj(bar_simu, 0.0)
    assert np.allclose(coord, mesh.coord) and in_dim == bar_simu.in_dim
    _, _, deformed, _ = _init_obj(bar_simu, 2.0)
    u = bar_simu.get_results_displacement_matrix()
    assert np.allclose(deformed, mesh.coord + 2.0 * u)
    assert not np.allclose(deformed, mesh.coord)


def test_get_space_coord_of_an_iso_space_is_the_given_coord(bar_simu):
    problem_type = bar_simu.problem_type
    coord = bar_simu.mesh.coord + 1.0
    space_coord = _get_space_coord(bar_simu, problem_type, coord, 1.0)
    assert np.allclose(space_coord[: coord.shape[0]], coord)


def test_get_space_coord_moves_the_added_nodes_of_a_super_parametric_space():
    """P2 displacement on a TRI3 mesh: the mid nodes follow `u` by |deform_factor|, the geometry nodes are the given coord."""
    problem_type = simulations.Elastic.problem_type
    mesh = grid_mesh(ElemType.TRI3)._with_function_space(problem_type, 2)
    simu = simulations.Elastic(mesh, models.elastic.Isotropic(2))
    space = simu._get_function_space(problem_type)
    nn = mesh.num_nodes
    assert space.coord.shape[0] > nn
    u = np.linspace(0.0, 1.0, 2 * space.num_nodes)
    simu._set_dofs_values(problem_type, u)
    u_nodes = u.reshape(-1, 2)
    coord = mesh.coord + 5.0

    still = _get_space_coord(simu, problem_type, coord, 0.0)
    assert np.allclose(still[:nn], coord)
    assert np.allclose(still[nn:], space.coord[nn:])

    for factor in (2.0, -2.0):
        moved = _get_space_coord(simu, problem_type, coord, factor)
        assert np.allclose(moved[:nn], coord)
        assert np.allclose(moved[nn:, :2], space.coord[nn:, :2] + 2.0 * u_nodes[nn:])
        assert np.array_equal(moved[nn:, 2], space.coord[nn:, 2])
    assert np.allclose(
        space.coord[nn:], simu._get_function_space(problem_type).coord[nn:]
    )


def test_get_values_accepts_nodal_and_element_arrays():
    mesh = grid_mesh()
    nodal = np.arange(mesh.num_nodes, dtype=float)
    elementary = np.arange(mesh.num_elements, dtype=float)
    assert _get_values(None, mesh, nodal).shape == (mesh.num_nodes,)
    assert _get_values(None, mesh, nodal, at_nodes=False).shape == (mesh.num_elements,)
    assert _get_values(None, mesh, elementary).shape == (mesh.num_nodes,)
    assert _get_values(None, mesh, elementary, at_nodes=False) is elementary
    assert _get_values(None, mesh, None) is None


def test_get_values_refuses_what_fits_neither_nodes_nor_elements():
    mesh = grid_mesh()
    with pytest.raises(Exception, match="nn or ne"):
        _get_values(None, mesh, np.zeros(5))
    with pytest.raises(Exception, match="string or an array"):
        _get_values(None, mesh, 3)
    with pytest.raises(Exception, match="array of dimension"):
        _get_values(None, mesh, "ux")


def test_get_values_reads_a_named_result_from_the_simulation(bar_simu):
    values = _get_values(bar_simu, bar_simu.mesh, "ux")
    assert values.shape == (bar_simu.mesh.num_nodes,)


def test_check_gathered_passes_on_a_whole_simulation(bar_simu):
    _check_gathered(bar_simu, "export")


@pytest.mark.mpi
def test_check_gathered_under_mpi_refuses_a_partitioned_simulation_until_gathered():
    simu = _ranks.elastic()

    # rank 0 turns serial on `_gather`, the others keep their partition
    with pytest.raises(ValueError, match="needs the gathered simulation"):
        _check_gathered(simu, "export")

    simu._gather()
    if mpi.RANK == 0:
        _check_gathered(simu, "export")
    else:
        with pytest.raises(ValueError, match="export"):
            _check_gathered(simu, "export")
