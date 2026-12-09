# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from pathlib import Path

import numpy as np
import pytest

from easyfea import ElemType, simulations, io

from tests.simulations._simus import LOADS


def test_get_barycentric_coordinates_rebuild_the_local_coordinates(mesh_of, subtests):
    for elem_type in (
        ElemType.get_list_elem_type(1)
        + ElemType.get_list_elem_type(2)
        + ElemType.get_list_elem_type(3)
    ):
        if elem_type.topology not in ("SEG", "TRI", "TETRA"):
            continue
        with subtests.test(elem_type=str(elem_type)):
            group_elem = mesh_of(elem_type).group_elem
            local_coords = group_elem.get_local_coords()
            vertices = local_coords[: group_elem.num_vertices]

            barycentric = io.vizir._get_barycentric_coordinates(group_elem)

            np.testing.assert_allclose(barycentric.sum(1), 1)
            np.testing.assert_allclose(barycentric @ vertices, local_coords, atol=1e-12)


def test_get_barycentric_coordinates_rejects_a_quadrangle(make_mesh_2d):
    group_elem = make_mesh_2d(elem_type=ElemType.QUAD4).group_elem

    with pytest.raises(TypeError):
        io.vizir._get_barycentric_coordinates(group_elem)


def test_get_empty_group_elem_gives_the_element_of_the_requested_order(
    mesh_of, subtests
):
    cases = [
        (ElemType.TRI3, 1, ElemType.TRI3),
        (ElemType.TRI3, 2, ElemType.TRI6),
        (ElemType.TRI6, 1, ElemType.TRI3),
        (ElemType.TRI15, 3, ElemType.TRI10),
        (ElemType.QUAD4, 2, ElemType.QUAD9),
        (ElemType.QUAD8, 2, ElemType.QUAD8),
    ]
    for elem_type, order, expected in cases:
        with subtests.test(elem_type=str(elem_type), order=order):
            group_elem = mesh_of(elem_type).group_elem

            empty_group_elem = io.vizir._get_empty_group_elem(group_elem, order)

            assert empty_group_elem.elem_type == expected
            assert empty_group_elem.num_elements == 0


def read_solution(
    path: str, keyword: str, num_rows: int, num_header: int = 3
) -> np.ndarray:
    """The `num_rows` value rows after `keyword` and its `num_header` lines (count, type, order)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    start = lines.index(keyword) + 1 + num_header
    return np.loadtxt(lines[start : start + num_rows], ndmin=2)


def test_write_solution_file_writes_each_element_corner_values(make_mesh_2d, tmp_path):
    mesh = make_mesh_2d()
    ux = mesh.coord[:, 0]

    path = io.vizir._write_solution_file(
        mesh,
        ux,
        mesh.get_assembly(1),
        1,
        1,
        str(tmp_path),
        "ux",
    )

    assert path == str(tmp_path / "ux.sol")
    values = read_solution(path, "HOSolAtTrianglesP1", mesh.num_elements)
    np.testing.assert_allclose(values, ux[mesh.connect])


def test_write_solution_file_pads_a_2d_vector_to_3_components(make_mesh_2d, tmp_path):
    mesh = make_mesh_2d()
    u = mesh.coord[:, :2].ravel()

    path = io.vizir._write_solution_file(
        mesh,
        u,
        mesh.get_assembly(2),
        2,
        1,
        str(tmp_path),
        "u",
    )

    values = read_solution(path, "HOSolAtTrianglesP1", mesh.num_elements).reshape(
        mesh.num_elements, -1, 3
    )
    np.testing.assert_allclose(values[..., :2], mesh.coord[mesh.connect, :2])
    np.testing.assert_allclose(values[..., 2], 0)


def test_write_solution_file_writes_the_warp_vector_and_its_factor(
    make_mesh_2d, tmp_path
):
    mesh = make_mesh_2d()
    folder = tmp_path / "sols"
    warp = mesh.coord[:, :2]

    path = io.vizir._write_solution_file(
        mesh,
        mesh.coord[:, 0],
        mesh.get_assembly(1),
        1,
        1,
        str(folder),
        "ux",
        warp,
        5.0,
    )

    values = read_solution(path, "SolAtVertices", mesh.num_nodes, 2)
    np.testing.assert_allclose(values, warp)
    assert (tmp_path / "default.vizir").read_text(encoding="utf-8").split() == [
        "WarpVec",
        "1",
        "5.0",
    ]


def test_write_solution_file_rejects_an_unknown_solution_type(make_mesh_2d, tmp_path):
    mesh = make_mesh_2d()

    with pytest.raises(TypeError):
        io.vizir._write_solution_file(
            mesh,
            mesh.coord[:, 0],
            mesh.get_assembly(1),
            3,
            1,
            str(tmp_path),
            "ux",
        )


def test_save_simu_lists_one_solution_file_per_iteration(
    bar_simu: simulations.Elastic, tmp_path
):
    command = io.vizir.save_simu(
        bar_simu, str(tmp_path), results=["ux", "displacement"], types=[1, 2]
    )

    mesh_file = tmp_path / "mesh.mesh"
    sols = [tmp_path / "ux.sols", tmp_path / "displacement.sols"]
    assert command == f"vizir4 -in {mesh_file} -sols {sols[0]} {sols[1]}"
    assert mesh_file.exists()
    for result, sols_file in zip(["ux", "displacement"], sols):
        assert sols_file.read_text(encoding="utf-8").split() == [
            str(tmp_path / f"{result}.{i}.sol") for i in range(len(LOADS))
        ]


def test_save_simu_samples_at_most_n_iterations(
    bar_simu: simulations.Elastic, tmp_path
):
    io.vizir.save_simu(
        bar_simu, str(tmp_path), num_samples=2, results=["ux"], types=[1]
    )

    assert (tmp_path / "ux.sols").read_text(encoding="utf-8").split() == [
        str(tmp_path / f"ux.{i}.sol") for i in (0, len(LOADS) - 1)
    ]


def test_save_simu_needs_a_type_per_result(bar_simu: simulations.Elastic, tmp_path):
    with pytest.raises(ValueError, match="types"):
        io.vizir.save_simu(bar_simu, str(tmp_path), results=["ux"])
