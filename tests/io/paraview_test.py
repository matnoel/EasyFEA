# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

from easyfea import ElemType, simulations, io

from tests._numerics import rel_error
from tests.simulations import _ranks
from tests.simulations._simus import LOADS, incompressible_square


def read_steps(pvd_file: str) -> list[pv.UnstructuredGrid]:
    """Every .vtu of the .pvd in timestep order, via VTK (meshio misreads raw appended data)."""
    folder = Path(pvd_file).parent
    data_sets = ET.parse(pvd_file).getroot().iter("DataSet")
    return [pv.read(folder / data_set.attrib["file"]) for data_set in data_sets]


def test_save_simu_round_trips_node_and_element_fields_every_iteration(
    bar_simu: simulations.Elastic, tmp_path
):
    pvd_file = io.paraview.save_simu(
        bar_simu, str(tmp_path), results=["ux"], element_fields=["Exx"]
    )

    steps = read_steps(pvd_file)

    assert pvd_file == str(tmp_path / "Paraview" / "simulation.pvd")
    assert len(steps) == len(LOADS)
    for i, vtu in enumerate(steps):
        bar_simu.set_iter(i)
        np.testing.assert_allclose(vtu.point_data["ux"], bar_simu.get_result("ux"))
        np.testing.assert_allclose(
            vtu.cell_data["Exx"], bar_simu.get_result("Exx", at_nodes=False)
        )


def test_save_simu_keeps_the_default_fields_alongside_requested_ones(
    bar_simu: simulations.Elastic, tmp_path
):
    pvd_file = io.paraview.save_simu(
        bar_simu, str(tmp_path), results=["ux"], element_fields=["Exx"]
    )

    vtu = read_steps(pvd_file)[-1]

    assert set(vtu.point_data.keys()) == {"displacement", "ux"}
    assert set(vtu.cell_data.keys()) == {"Svm", "stress", "Exx"}


def test_save_simu_writes_a_2d_tensor_with_its_6_components_in_vtk_order(
    bar_simu: simulations.Elastic, tmp_path
):
    pvd_file = io.paraview.save_simu(bar_simu, str(tmp_path), element_fields=["strain"])

    strain = read_steps(pvd_file)[-1].cell_data["strain"]

    assert strain.shape == (bar_simu.mesh.num_elements, 6)
    for i, name in enumerate(("Exx", "Eyy", "Ezz", "Exy", "Eyz", "Exz")):
        expected = 0.0 if name in ("Eyz", "Exz") else bar_simu.get_result(name, False)
        np.testing.assert_allclose(strain[:, i], expected, atol=1e-15)
    assert np.abs(strain[:, 2]).min() > 0


def test_save_simu_samples_at_most_n_iterations_first_and_last_included(
    bar_simu: simulations.Elastic, tmp_path
):
    pvd_file = io.paraview.save_simu(
        bar_simu, str(tmp_path), num_samples=2, results=["ux"]
    )

    steps = read_steps(pvd_file)

    assert len(steps) == 2
    for vtu, i in zip(steps, [0, len(LOADS) - 1]):
        bar_simu.set_iter(i)
        np.testing.assert_allclose(vtu.point_data["ux"], bar_simu.get_result("ux"))


def test_save_simu_timesteps_are_the_iteration_indices(
    bar_simu: simulations.Elastic, tmp_path
):
    pvd_file = io.paraview.save_simu(bar_simu, str(tmp_path), num_samples=2)

    data_sets = ET.parse(pvd_file).getroot().iter("DataSet")

    assert [int(d.attrib["timestep"]) for d in data_sets] == [0, len(LOADS) - 1]


def test_save_simu_raises_naming_an_unavailable_field(
    bar_simu: simulations.Elastic, tmp_path
):
    with pytest.raises(ValueError, match="notAField"):
        io.paraview.save_simu(bar_simu, str(tmp_path), results=["notAField"])
    with pytest.raises(ValueError, match="notAField"):
        io.paraview.save_simu(bar_simu, str(tmp_path), element_fields=["notAField"])


def test_save_mesh_writes_one_step_per_given_field_value(make_mesh_2d, tmp_path):
    mesh = make_mesh_2d()
    node_values = [mesh.coord[:, 0] * i for i in range(3)]
    element_values = [np.arange(mesh.num_elements) * float(i) for i in range(3)]

    io.paraview._save_mesh(
        mesh,
        str(tmp_path),
        3,
        {"x": node_values},
        {"e": element_values},
    )

    steps = read_steps(str(tmp_path / "Paraview" / "simulation.pvd"))
    assert len(steps) == 3
    for vtu, values_n, values_e in zip(steps, node_values, element_values):
        np.testing.assert_allclose(vtu.points, mesh.coord)
        np.testing.assert_allclose(vtu.point_data["x"], values_n)
        np.testing.assert_allclose(vtu.cell_data["e"], values_e)


def test_compute_offset_adds_the_header_and_the_data_bytes():
    assert io.paraview.compute_offset(0, 3, 4) == 16
    assert io.paraview.compute_offset(10, 3, 8) == 38


def test_save_simu_exports_the_pressure_on_the_cells_of_a_compact_space(tmp_path):
    simu = incompressible_square(ElemType.TRI6)
    simu._set_dofs_values(simu.U, 0.1 * simu.mesh.coord[:, :2].ravel())
    simu._set_dofs_values(simu.P, np.linspace(0.0, 1.0, simu.pressure.size))
    simu.save_iter()

    pvd_file = io.paraview.save_simu(simu, str(tmp_path))

    vtu = read_steps(pvd_file)[0]
    assert vtu.point_data["pressure"].shape == (simu.mesh.num_nodes,)
    np.testing.assert_allclose(vtu.point_data["pressure"], simu.get_result("pressure"))
    assert np.isfinite(vtu.cell_data["piola_kirchhoff"]).all()


@pytest.mark.mpi
def test_save_simu_pieces_over_the_ranks_give_back_the_serial_fields(folder):
    """The owned cells, their points by GlobalPointIds, hold the serial fields once; a point in several pieces carries one value."""
    simu = _ranks.elastic()
    simu.save_iter()
    comm = simu.mesh.comm
    pvd_file = io.paraview.save_simu(simu, folder, results=["Svm"])
    serial = _ranks.serial_run("solve", "elastic")
    comm.Barrier()
    if comm.Get_rank() != 0:
        return

    u = serial["displacement"].reshape(-1, 2)
    svm_n = serial["Svm"]
    cells_serial = {tuple(sorted(c)): e for e, c in enumerate(serial["connect"])}
    pieces = sorted(Path(pvd_file).parent.glob("Rank*/solution_0.vtu"))
    assert len(pieces) == comm.Get_size()
    svm = np.full(len(cells_serial), np.nan)
    for piece in pieces:
        grid = pv.read(piece)
        gids = grid.point_data["GlobalPointIds"].astype(int)
        np.testing.assert_allclose(grid.points[:, :2], serial["nodes"][gids, :2])
        displacement = grid.point_data["displacement"][:, :2]
        assert rel_error(displacement, u[gids], np.abs(u).max()) < 1e-6
        assert rel_error(grid.point_data["Svm"], svm_n[gids], svm_n.max()) < 1e-6
        owned = grid.cell_data["vtkGhostType"] == 0
        for c in np.flatnonzero(owned):
            e = cells_serial[tuple(sorted(gids[grid.get_cell(c).point_ids]))]
            assert np.isnan(svm[e]), "an owned cell in two pieces"
            svm[e] = grid.cell_data["Svm"][c]
    assert rel_error(svm, serial["Svm_e"]) < 1e-6
