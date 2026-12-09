# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import os

import numpy as np
import pytest
import pyvista as pv

from easyfea import ElemType, io

from ._meshes import check_mesh, get_tags, main_group_only


def test_save_mesh_round_trips_through_load_mesh(mesh_of, tmp_path, subtests):
    for elem_type in (
        ElemType.get_list_elem_type(1)
        + ElemType.get_list_elem_type(2)
        + ElemType.get_list_elem_type(3)
    ):
        if elem_type not in io.ensight.DICT_ELEMTYPE_TO_ENSIGHT:
            continue
        with subtests.test(elem_type=str(elem_type)):
            mesh = mesh_of(elem_type)

            path = io.ensight.save_mesh(mesh, str(tmp_path), "mesh")

            assert path.endswith(".geo")
            check_mesh(mesh, io.ensight.load_mesh(path))


def test_save_mesh_is_text_only(make_mesh_2d, tmp_path):
    mesh = make_mesh_2d()

    with pytest.raises(ValueError):
        io.ensight.save_mesh(mesh, str(tmp_path), "mesh", use_binary=True)


def test_load_mesh_names_each_tag_after_its_part_number(make_mesh_2d, tmp_path):
    mesh = make_mesh_2d()
    path = io.ensight.save_mesh(mesh, str(tmp_path), "mesh")

    new_mesh = io.ensight.load_mesh(path)

    # the part number is all load_mesh reads of a part description: S0, L0, P0 all give 0
    assert get_tags(new_mesh) == ["0", "1", "2", "3"]
    assert np.array_equal(
        np.sort(new_mesh.get_elements_tags("0")), np.arange(mesh.num_elements)
    )


def test_ensight_to_pyvista_reads_the_mesh_and_removes_its_case_file(
    make_mesh_2d, tmp_path
):
    mesh = main_group_only(make_mesh_2d())
    path = io.ensight.save_mesh(mesh, str(tmp_path), "mesh")

    multi_block = io.ensight._ensight_to_pyvista(path)

    assert isinstance(multi_block, pv.MultiBlock)
    assert multi_block.n_blocks == 1
    assert multi_block.get_block(0).n_cells == mesh.num_elements
    assert sorted(os.listdir(tmp_path)) == ["mesh.geo"]


@pytest.mark.xfail(
    strict=True,
    reason="save_mesh repeats a part header per element type; VTK keeps the last block",
)
def test_ensight_to_pyvista_reads_every_element_of_a_tagged_mesh(
    make_mesh_2d, tmp_path
):
    mesh = make_mesh_2d()
    path = io.ensight.save_mesh(mesh, str(tmp_path), "mesh")

    multi_block = io.ensight._ensight_to_pyvista(path)

    num_cells = sum(
        multi_block.get_block(i).n_cells for i in range(multi_block.n_blocks)
    )
    assert num_cells == sum(
        group_elem.num_elements for group_elem in mesh.dict_group_elem.values()
    )


def test_ensight_to_meshio_keeps_the_points_and_cells(make_mesh_2d, tmp_path):
    mesh = main_group_only(make_mesh_2d())
    path = io.ensight.save_mesh(mesh, str(tmp_path), "mesh")

    meshio_mesh = io.ensight._ensight_to_meshio(path)

    # .geo coordinates carry 6 significant digits
    np.testing.assert_allclose(meshio_mesh.points, mesh.coord, atol=1e-5)
    assert np.array_equal(meshio_mesh.cells_dict["triangle"], mesh.connect)
