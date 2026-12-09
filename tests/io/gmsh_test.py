# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import gmsh
import numpy as np

from easyfea import ElemType, simulations, io

from tests.simulations._simus import LOADS, pulled_bar
from ._meshes import L, H, check_mesh, check_tags, get_tags


def test_save_mesh_round_trips_through_load_mesh_with_its_tags(
    mesh_of, tmp_path, subtests
):
    for elem_type in (
        ElemType.get_list_elem_type(1)
        + ElemType.get_list_elem_type(2)
        + ElemType.get_list_elem_type(3)
    ):
        with subtests.test(elem_type=str(elem_type)):
            mesh = mesh_of(elem_type)

            path = io.gmsh.save_mesh(mesh, str(tmp_path), "mesh")
            new_mesh = io.gmsh.load_mesh(path)

            assert path.endswith(".msh")
            check_mesh(mesh, new_mesh)
            # Mesher's tags claim disjoint elements, so each fits in the one reference gmsh stores
            check_tags(mesh, new_mesh)


def test_save_mesh_keeps_a_named_tag(mesh_of, tmp_path, subtests):
    for elem_type in (
        ElemType.get_list_elem_type(1)
        + ElemType.get_list_elem_type(2)
        + ElemType.get_list_elem_type(3)
    ):
        with subtests.test(elem_type=str(elem_type)):
            mesh = mesh_of(elem_type).copy()  # session-scoped mesh
            nodes = mesh.get_nodes_where(lambda x, y, z: x == 0)
            for group_elem in mesh.get_list_group_elem(max(mesh.dim - 1, 0)):
                group_elem.set_tag(nodes, "endocardium")

            path = io.gmsh.save_mesh(mesh, str(tmp_path), "mesh")

            new_mesh = io.gmsh.load_mesh(path)
            assert "endocardium" in get_tags(new_mesh)
            tagged = np.sort(new_mesh.get_nodes_tags("endocardium"))
            assert np.array_equal(tagged, np.sort(nodes))


def test_save_mesh_binary_round_trips(make_mesh_2d, tmp_path):
    mesh = make_mesh_2d()

    path = io.gmsh.save_mesh(mesh, str(tmp_path), "mesh", use_binary=True)

    check_mesh(mesh, io.gmsh.load_mesh(path))


def test_load_mesh_returns_none_for_a_file_without_elements(tmp_path):
    path = tmp_path / "empty.msh"
    path.write_text(
        "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n1\n1 0 0 0\n$EndNodes\n"
        "$Elements\n0\n$EndElements\n",
        encoding="utf-8",
    )

    assert io.gmsh.load_mesh(str(path)) is None


def read_views(path: str) -> tuple[list[int], dict[str, np.ndarray]]:
    """(gmsh element types of the mesh, {view name: nodal values (steps, nn)})."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 0)
    gmsh.open(path)
    element_types = list(gmsh.model.mesh.getElementTypes())
    views = {}
    for tag in gmsh.view.getTags():
        index = gmsh.view.getIndex(tag)
        name = gmsh.option.getString(f"View[{index}].Name")
        num_steps = int(gmsh.option.getNumber(f"View[{index}].NbTimeStep"))
        steps = []
        for step in range(num_steps):
            _, node_tags, data, _, _ = gmsh.view.getHomogeneousModelData(tag, step)
            values = np.empty(len(node_tags))
            values[np.asarray(node_tags) - 1] = data
            steps.append(values)
        views[name] = np.asarray(steps)
    gmsh.finalize()
    return element_types, views


def test_save_simu_writes_one_view_per_component_and_default_field(
    bar_simu: simulations.Elastic, tmp_path
):
    path = io.gmsh.save_simu(bar_simu, str(tmp_path), results=["ux"])

    assert path == str(tmp_path / "simu.msh")
    _, views = read_views(path)
    assert set(views) == {
        "ux",
        "displacement_0",
        "displacement_1",
        "Svm",
        "stress_0",
        "stress_1",
        "stress_2",
        "stress_3",
        "stress_4",
        "stress_5",
    }
    assert {len(values) for values in views.values()} == {len(LOADS)}


def test_save_simu_stores_the_nodal_values_of_every_iteration(
    bar_simu: simulations.Elastic, tmp_path
):
    path = io.gmsh.save_simu(bar_simu, str(tmp_path), results=["ux"])

    _, views = read_views(path)
    for i in range(len(LOADS)):
        bar_simu.set_iter(i)
        np.testing.assert_allclose(views["ux"][i], bar_simu.get_result("ux"))


def test_save_simu_keeps_every_node_of_a_high_order_mesh(make_mesh_2d, tmp_path):
    mesh = make_mesh_2d(L=L, H=H, elem_type=ElemType.QUAD9, is_organised=True)
    simu = pulled_bar(mesh)

    path = io.gmsh.save_simu(simu, str(tmp_path), results=["ux"])

    element_types, views = read_views(path)
    assert element_types == [mesh.group_elem.gmsh_id]
    simu.set_iter(len(LOADS) - 1)
    np.testing.assert_allclose(views["ux"][-1], simu.get_result("ux"))


def test_save_simu_reopens_with_curved_edges_and_high_order_views(
    make_mesh_2d, tmp_path
):
    mesh = make_mesh_2d(L=L, H=H, elem_type=ElemType.QUAD9, is_organised=True)

    path = io.gmsh.save_simu(pulled_bar(mesh), str(tmp_path), results=["ux"])

    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 0)
    gmsh.open(path)
    assert gmsh.option.getNumber("Mesh.SurfaceEdges") == 1
    assert gmsh.option.getNumber("View[0].ShowElement") == 0
    assert gmsh.option.getNumber("View[0].AdaptVisualizationGrid") == 1
    assert gmsh.option.getNumber("View[0].MaxRecursionLevel") == 2
    gmsh.finalize()


def test_save_simu_samples_at_most_n_iterations(
    bar_simu: simulations.Elastic, tmp_path
):
    path = io.gmsh.save_simu(bar_simu, str(tmp_path), num_samples=2, results=["ux"])

    _, views = read_views(path)
    assert len(views["ux"]) == 2
