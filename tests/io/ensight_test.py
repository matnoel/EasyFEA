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
    for elemType in ElemType.get_1d() + ElemType.get_2d() + ElemType.get_3d():
        if elemType not in io.ensight.DICT_ELEMTYPE_TO_ENSIGHT:
            continue
        with subtests.test(elemType=str(elemType)):
            mesh = mesh_of(elemType)

            path = io.ensight.save_mesh(mesh, str(tmp_path), "mesh")

            assert path.endswith(".geo")
            check_mesh(mesh, io.ensight.load_mesh(path))


def test_save_mesh_is_text_only(make_mesh_2D, tmp_path):
    mesh = make_mesh_2D()

    with pytest.raises(ValueError):
        io.ensight.save_mesh(mesh, str(tmp_path), "mesh", use_binary=True)


def test_load_mesh_names_each_tag_after_its_part_number(make_mesh_2D, tmp_path):
    mesh = make_mesh_2D()
    path = io.ensight.save_mesh(mesh, str(tmp_path), "mesh")

    newMesh = io.ensight.load_mesh(path)

    # the part number is all load_mesh reads of a part description: S0, L0, P0 all give 0
    assert get_tags(newMesh) == ["0", "1", "2", "3"]
    assert np.array_equal(
        np.sort(newMesh.elements_tags("0")), np.arange(mesh.num_elements)
    )


def test_Ensight_to_PyVista_reads_the_mesh_and_removes_its_case_file(
    make_mesh_2D, tmp_path
):
    mesh = main_group_only(make_mesh_2D())
    path = io.ensight.save_mesh(mesh, str(tmp_path), "mesh")

    multiBlock = io.ensight._ensight_to_pyvista(path)

    assert isinstance(multiBlock, pv.MultiBlock)
    assert multiBlock.n_blocks == 1
    assert multiBlock.get_block(0).n_cells == mesh.num_elements
    assert sorted(os.listdir(tmp_path)) == ["mesh.geo"]


@pytest.mark.xfail(
    strict=True,
    reason="save_mesh repeats a part header per element type; VTK keeps the last block",
)
def test_Ensight_to_PyVista_reads_every_element_of_a_tagged_mesh(
    make_mesh_2D, tmp_path
):
    mesh = make_mesh_2D()
    path = io.ensight.save_mesh(mesh, str(tmp_path), "mesh")

    multiBlock = io.ensight._ensight_to_pyvista(path)

    nCells = sum(multiBlock.get_block(i).n_cells for i in range(multiBlock.n_blocks))
    assert nCells == sum(
        groupElem.num_elements for groupElem in mesh.dict_group_elem.values()
    )


def test_Ensight_to_Meshio_keeps_the_points_and_cells(make_mesh_2D, tmp_path):
    mesh = main_group_only(make_mesh_2D())
    path = io.ensight.save_mesh(mesh, str(tmp_path), "mesh")

    meshioMesh = io.ensight._ensight_to_meshio(path)

    # .geo coordinates carry 6 significant digits
    np.testing.assert_allclose(meshioMesh.points, mesh.coord, atol=1e-5)
    assert np.array_equal(meshioMesh.cells_dict["triangle"], mesh.connect)
