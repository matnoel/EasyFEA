# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import os

import numpy as np
import pytest
from pxr import Usd, UsdGeom

from easyfea import ElemType, simulations, io

from tests.simulations._simus import LOADS
from ._meshes import frames_of


def points_at(stage: Usd.Stage, prim_path: str, time) -> np.ndarray:
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(prim_path))
    return np.asarray(mesh.GetPointsAttr().Get(time))


def test_get_triangles_splits_every_face_into_its_triangles(make_mesh_3d):
    mesh = make_mesh_3d(elem_type=ElemType.HEXA8)

    triangles = io.usd._get_triangles(mesh)

    num_triangles = sum(
        group_elem.num_elements * np.size(group_elem.triangles) // 3
        for group_elem in mesh.get_list_group_elem(2)
    )
    assert triangles.shape == (num_triangles, 3)
    area = 0.5 * np.linalg.norm(
        np.cross(
            mesh.coord[triangles[:, 1]] - mesh.coord[triangles[:, 0]],
            mesh.coord[triangles[:, 2]] - mesh.coord[triangles[:, 0]],
        ),
        axis=1,
    )
    np.testing.assert_allclose(
        area.sum(), sum(group_elem.area for group_elem in mesh.get_list_group_elem(2))
    )


def test_get_lines_gives_the_element_edges_as_segments(make_mesh_2d, subtests):
    for elem_type in (ElemType.TRI3, ElemType.TRI6):
        with subtests.test(elem_type=str(elem_type)):
            mesh = make_mesh_2d(elem_type=elem_type)

            lines = io.usd._get_lines(mesh)

            length = np.linalg.norm(
                mesh.coord[lines[:, 1]] - mesh.coord[lines[:, 0]], axis=1
            ).sum()
            # each element walks its own edges
            corners = mesh.coord[mesh.connect[:, :3]][:, [0, 1, 2, 0]]
            perimeter = np.linalg.norm(np.diff(corners, axis=1), axis=2).sum()
            np.testing.assert_allclose(length, perimeter)


def test_save_mesh_writes_the_mesh_nodes(mesh_of, tmp_path, subtests):
    for elem_type in ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(3):
        mesh = mesh_of(elem_type)
        for plot_mesh in (False, True):
            with subtests.test(elem_type=str(elem_type), plotMesh=plot_mesh):
                folder = tmp_path / f"{elem_type}_{plot_mesh}"

                path = io.usd.save_mesh(mesh, str(folder), "mesh", plot_mesh=plot_mesh)

                assert path == str(folder / "mesh.usdz")
                stage = Usd.Stage.Open(path)
                points = points_at(stage, "/Mesh", Usd.TimeCode.Default())
                np.testing.assert_allclose(points, mesh.coord, rtol=1e-6)
                assert stage.GetPrimAtPath("/Lines").IsValid() == plot_mesh


def test_save_mesh_animates_the_displaced_nodes(make_mesh_2d, tmp_path, subtests):
    mesh = make_mesh_2d()
    frames = frames_of(mesh)

    for plot_mesh in (False, True):
        with subtests.test(plotMesh=plot_mesh):
            folder = tmp_path / str(plot_mesh)

            path = io.usd.save_mesh(
                mesh,
                str(folder),
                "mesh",
                list_displacement_matrix=frames,
                list_nodes_values_n=frames,
                plot_mesh=plot_mesh,
            )

            stage = Usd.Stage.Open(path)
            assert stage.GetEndTimeCode() == len(frames) - 1
            for i, frame in enumerate(frames):
                np.testing.assert_allclose(
                    points_at(stage, "/Mesh", i), mesh.coord + frame, rtol=1e-6
                )
            assert (folder / "colorbar_mesh.png").exists()


def test_save_mesh_without_smooth_animation_writes_one_frame_prim_per_step(
    make_mesh_2d, tmp_path, subtests
):
    mesh = make_mesh_2d()
    frames = frames_of(mesh)

    for plot_mesh in (False, True):
        with subtests.test(plotMesh=plot_mesh):
            path = io.usd.save_mesh(
                mesh,
                str(tmp_path / str(plot_mesh)),
                "mesh",
                list_displacement_matrix=frames,
                smooth_animation=False,
                plot_mesh=plot_mesh,
            )

            stage = Usd.Stage.Open(path)
            for i, frame in enumerate(frames):
                np.testing.assert_allclose(
                    points_at(stage, f"/Frame_{i:03d}/Mesh", Usd.TimeCode.Default()),
                    mesh.coord + frame,
                    rtol=1e-6,
                )


def test_save_mesh_takes_one_mesh_per_frame(make_mesh_2d, tmp_path, subtests):
    meshes = [make_mesh_2d(mesh_size=mesh_size) for mesh_size in (1 / 2, 1 / 3)]
    values = [mesh.coord[:, 0] for mesh in meshes]

    for smooth_animation in (True, False):
        with subtests.test(smoothAnimation=smooth_animation):
            path = io.usd.save_mesh(
                meshes,
                str(tmp_path / str(smooth_animation)),
                "mesh",
                list_displacement_matrix=[
                    np.zeros((mesh.num_nodes, 3)) for mesh in meshes
                ],
                list_nodes_values_n=values,
                plot_mesh=True,
                smooth_animation=smooth_animation,
            )

            stage = Usd.Stage.Open(path)
            for i, mesh in enumerate(meshes):
                if smooth_animation:
                    points = points_at(stage, "/Mesh", i)
                else:
                    time = Usd.TimeCode.Default()
                    points = points_at(stage, f"/Frame_{i:03d}/Mesh", time)
                np.testing.assert_allclose(points, mesh.coord, rtol=1e-6)


def test_save_mesh_is_binary_only(make_mesh_2d, tmp_path):
    mesh = make_mesh_2d()

    with pytest.raises(ValueError):
        io.usd.save_mesh(mesh, str(tmp_path), "text", use_binary=False)


def test_save_simu_writes_one_usdz_per_component_and_the_norm(
    bar_simus: list[simulations.Elastic], tmp_path, subtests
):
    for simu in bar_simus:
        with subtests.test(dim=simu.mesh.dim):
            folder = tmp_path / str(simu.mesh.dim)

            saved = io.usd.save_simu(simu, str(folder), results=["uy", "displacement"])

            assert saved == str(folder)
            components = [f"displacement_{d}" for d in range(simu.mesh.dim)]
            usdz_files = sorted(f for f in os.listdir(folder) if f.endswith(".usdz"))
            assert usdz_files == sorted(
                f"{name}.usdz" for name in ["uy", *components, "displacement_norm"]
            )
            stage = Usd.Stage.Open(str(folder / "uy.usdz"))
            assert stage.GetEndTimeCode() == len(LOADS) - 1
            for i in range(len(LOADS)):
                simu.set_iter(i)
                expected = simu.mesh.coord + simu.get_results_displacement_matrix()
                np.testing.assert_allclose(
                    points_at(stage, "/Mesh", i), expected, rtol=1e-6, atol=1e-9
                )


def test_save_simu_needs_a_simulation(make_mesh_2d, tmp_path):
    mesh = make_mesh_2d()

    assert io.usd.save_simu(mesh, str(tmp_path), results=["uy"]) is None  # type: ignore [arg-type]
