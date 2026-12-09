# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Tests of the helpers shared by the IO and Viz front-ends."""

import numpy as np
import pytest

from easyfea.io._utils import (
    _check_gathered,
    _get_space_coord,
    _get_values,
    _init_obj,
    _sampled_iterations,
)
from tests._builders import grid_mesh


def test_sampled_iterations_spreads_evenly_with_both_ends():
    assert np.array_equal(_sampled_iterations(10, 4), [0, 3, 6, 9])


def test_sampled_iterations_keeps_every_iteration_when_few():
    assert np.array_equal(_sampled_iterations(3, 10), [0, 1, 2])
    assert np.array_equal(_sampled_iterations(1, 5), [0])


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
