# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest
import pyvista as pv

from easyfea import ElemType, Mesh, io

from tests._numerics import rel_error

from ._meshes import check_mesh, get_tags, main_group_only

# pyvista has no Lagrange triangle: TRI10 and TRI15 go out as their TRI3 sub-triangles
SUBDIVIDED = (ElemType.TRI10, ElemType.TRI15)


def boundary_area(mesh: Mesh) -> float:
    return sum(group_elem.area for group_elem in mesh.get_list_group_elem(2))


def test_surface_reconstruction_rebuilds_the_boundary_faces(mesh_of, subtests):
    for elem_type in ElemType.get_list_elem_type(3):
        with subtests.test(elem_type=str(elem_type)):
            mesh = mesh_of(elem_type)

            new_mesh = io.pyvista.surface_reconstruction(mesh)

            check_mesh(mesh, new_mesh)
            for group_elem1, group_elem2 in zip(
                mesh.get_list_group_elem(2), new_mesh.get_list_group_elem(2)
            ):
                assert group_elem1.num_elements == group_elem2.num_elements
            assert rel_error(boundary_area(new_mesh), boundary_area(mesh)) < 1e-12


def test_surface_reconstruction_returns_a_2d_mesh_unchanged(make_mesh_2d):
    mesh = make_mesh_2d()

    assert io.pyvista.surface_reconstruction(mesh) is mesh


def test_surface_reconstruction_rebuilds_the_skin_of_a_volume_only_mesh(make_mesh_3d):
    """Faces shared by two elements are inside, so they must not come back."""
    mesh = make_mesh_3d(elem_type=ElemType.TETRA4)

    new_mesh = io.pyvista.surface_reconstruction(main_group_only(mesh))

    assert rel_error(boundary_area(new_mesh), boundary_area(mesh)) < 1e-12


def test_get_pyvista_cell_gives_one_cell_per_element(mesh_of, subtests):
    for elem_type in (
        ElemType.get_list_elem_type(1)
        + ElemType.get_list_elem_type(2)
        + ElemType.get_list_elem_type(3)
    ):
        with subtests.test(elem_type=str(elem_type)):
            group_elem = mesh_of(elem_type).group_elem

            cell_type, connect = io.pyvista._get_pyvista_cell(group_elem)

            if elem_type in SUBDIVIDED:
                num_triangles = (
                    group_elem.num_elements * np.size(group_elem.triangles) // 3
                )
                assert cell_type == pv.CellType.TRIANGLE
                assert connect.shape == (num_triangles, 3)
            else:
                pv_mesh = io.pyvista.easyfea_to_pyvista(Mesh({elem_type: group_elem}))
                assert cell_type == pv.CellType(pv_mesh.celltypes[0])
                assert connect.shape == group_elem.connect.shape
                assert np.array_equal(
                    np.sort(connect, 1), np.sort(group_elem.connect, 1)
                )


def test_easyfea_to_pyvista_round_trips_through_pyvista_to_easyfea(mesh_of, subtests):
    for elem_type in (
        ElemType.get_list_elem_type(1)
        + ElemType.get_list_elem_type(2)
        + ElemType.get_list_elem_type(3)
    ):
        with subtests.test(elem_type=str(elem_type)):
            mesh = mesh_of(elem_type)

            pv_mesh = io.pyvista.easyfea_to_pyvista(mesh)
            new_mesh = io.pyvista.pyvista_to_easyfea(pv_mesh)

            assert isinstance(pv_mesh, pv.UnstructuredGrid)
            if elem_type in SUBDIVIDED:
                assert rel_error(new_mesh.area, mesh.area) < 1e-12
            else:
                check_mesh(mesh, new_mesh)


def test_easyfea_to_pyvista_main_group_only_aligns_cells_with_elements(make_mesh_2d):
    mesh = make_mesh_2d()

    pv_mesh = io.pyvista.easyfea_to_pyvista(mesh, use_all_elements=False)

    assert pv_mesh.n_cells == mesh.num_elements
    assert np.array_equal(pv_mesh.cells_dict[pv.CellType.TRIANGLE], mesh.connect)


def test_easyfea_to_pyvista_uses_the_given_coordinates(make_mesh_2d):
    mesh = make_mesh_2d()
    coord = mesh.coord * 2

    pv_mesh = io.pyvista.easyfea_to_pyvista(mesh, coord)

    np.testing.assert_array_equal(pv_mesh.points, coord)


def test_easyfea_to_pyvista_rejects_coordinates_of_the_wrong_shape(make_mesh_2d):
    mesh = make_mesh_2d()

    with pytest.raises(AssertionError, match="coord must be"):
        io.pyvista.easyfea_to_pyvista(mesh, mesh.coord[:, :2])


def test_group_elem_to_pyvista_numbers_the_group_nodes_locally(make_mesh_2d):
    mesh = make_mesh_2d()
    group_elem = mesh.get_list_group_elem(1)[0]
    elements = group_elem.get_elements_tag("L1")

    pv_mesh = io.pyvista._group_elem_to_pyvista(group_elem, elements)

    assert pv_mesh.n_cells == elements.size
    np.testing.assert_array_equal(
        pv_mesh.points[pv_mesh.cells_dict[pv.CellType.LINE]],
        mesh.coord[group_elem.connect[elements]],
    )


def test_pyvista_to_easyfea_merges_blocks_and_tags_the_nodes_of_each(make_mesh_2d):
    mesh = make_mesh_2d()
    pv_mesh = io.pyvista.easyfea_to_pyvista(mesh, use_all_elements=False)

    new_mesh = io.pyvista.pyvista_to_easyfea(pv.MultiBlock([pv_mesh, pv_mesh]))

    assert new_mesh.num_elements == 2 * mesh.num_elements
    assert get_tags(new_mesh) == ["0", "1"]


def test_pyvista_to_easyfea_rejects_anything_else():
    with pytest.raises(TypeError):
        io.pyvista.pyvista_to_easyfea(pv.PolyData())  # type: ignore [arg-type]
