# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Under `make test-mpi`, a simulation solved over the ranks matches the same one solved serially by a child process run with `EASYFEA_MPI=off`."""

import pickle
from pathlib import Path

import numpy as np
import pytest

from EasyFEA import Simulations
from EasyFEA.Utilities import Allgather, Reduce_max, Reduce_sum

from _numerics import rel_error
from _owned import held_nodes, owned_nodes
from Simulations import _ranks

pytestmark = pytest.mark.mpi


_memory_or_folder = pytest.mark.parametrize(
    "inFolder", [False, True], ids=["memory", "folder"]
)


@pytest.mark.parametrize("order", [2, 3])
def test_added_nodes_over_the_ranks_have_the_serial_ids(order):
    mesh = _ranks.order_mesh(order)
    space = mesh._Get_FunctionSpace(Simulations.Elastic.problemType)
    held = held_nodes(space)
    globalNodes = space.globalNodes

    serial = _ranks.serial_run("space", str(order))["coord"]

    assert Reduce_max(int(globalNodes.max()), mesh.comm) + 1 == serial.shape[0]
    np.testing.assert_allclose(
        space.coord[held], serial[globalNodes[held]], rtol=0, atol=1e-12
    )
    owned = np.concatenate(Allgather(globalNodes[owned_nodes(space)], mesh.comm))
    assert np.array_equal(np.sort(owned), np.arange(serial.shape[0]))


@pytest.mark.usefixtures("petsc")
@pytest.mark.parametrize("case", _ranks.CASES)
def test_Solve_over_the_ranks_matches_the_serial_solve(case):
    simu = _ranks.solved(case)
    mesh = simu.mesh
    nodes = owned_nodes(mesh._Get_FunctionSpace())
    assert mesh.Nn < Reduce_sum(nodes.size, mesh.comm)
    assert mesh.coord.shape == (mesh.Nn, 3)
    fields = _ranks.fields_of(simu)
    assert fields.shape[0] == mesh.Nn
    assert simu.Result(_ranks.CASES[case].results[-1]).shape[0] == mesh.Nn
    scalars = _ranks.scalars_of(simu)

    serial = _ranks.serial_run("solve", case)

    rows = serial["nodes"][mesh.globalNodes[nodes]]
    np.testing.assert_array_equal(rows[:, :2], mesh.coord[nodes, :2])
    scale = np.abs(serial["nodes"][:, 2:]).max()
    assert np.abs(fields[nodes] - rows[:, 2:]).max(initial=0.0) < 1e-6 * scale
    for scalarsRank in Allgather(scalars, mesh.comm):
        np.testing.assert_array_equal(scalarsRank, scalars)
    # a vanishing resultant is round-off of the largest scalar
    atol = 1e-12 * np.abs(serial["scalars"]).max(initial=1.0)
    np.testing.assert_allclose(scalars, serial["scalars"], rtol=1e-6, atol=atol)


@pytest.mark.usefixtures("petsc")
@pytest.mark.parametrize("case", _ranks.CASES)
def test_Gather_gives_rank_0_the_serial_results(case):
    simu = _ranks.CASES[case].solve()
    comm = simu.mesh.comm
    serial = _ranks.serial_run("solve", case)

    simu._Gather()

    if comm.Get_rank() != 0:
        assert simu.mesh.isPartitioned
        return
    assert not simu.mesh.isPartitioned
    for name, values in _ranks.results_of(simu, case).items():
        _ranks.assert_close(values, serial[name], name)


@pytest.mark.usefixtures("petsc")
def test_Gather_twice_leaves_every_rank_as_the_first_did():
    simu = _ranks.elastic()
    simu._Gather()
    displacement = simu.displacement.copy()

    simu._Gather()

    assert simu.mesh.isPartitioned == (simu.mesh.comm is not None)
    np.testing.assert_array_equal(simu.displacement, displacement)


@pytest.mark.usefixtures("petsc")
def test_Gather_refuses_a_parameter_per_node():
    simu = _ranks.elastic()
    simu.rho = np.ones(simu.mesh.Nn)

    with pytest.raises(NotImplementedError, match="rho"):
        simu._Gather()


@pytest.mark.usefixtures("petsc")
@pytest.mark.parametrize("case", _ranks.CASES)
def test_Result_over_the_ranks_gives_the_serial_rows_the_rank_holds(case):
    """Ghosts included: a ghost row is its owner's, nodal averages across the partition interfaces too."""
    simu = _ranks.solved(case)
    serial = _ranks.serial_run("solve", case)

    _ranks.assert_rank_rows(simu, _ranks.results_of(simu, case), serial)


@pytest.mark.parametrize("case", _ranks.SAVED)
@_memory_or_folder
def test_Set_Iter_over_the_ranks_gives_the_serial_rows_of_every_iteration(
    case, inFolder, folder
):
    simu = _ranks.RUNS[case](folder if inFolder else "")
    serial = _ranks.serial_run("iterations", case)

    for i in reversed(range(simu.Niter)):
        simu.Set_Iter(i)
        _ranks.assert_rank_rows(simu, _ranks.results_of(simu, case), serial, f"@{i}")


def test_Paraview_pieces_over_the_ranks_give_back_the_serial_fields(folder):
    """The owned cells, their points by GlobalPointIds, hold the serial fields once; a point in several pieces carries one value."""
    pv = pytest.importorskip("pyvista")
    from EasyFEA import IO

    simu = _ranks.elastic()
    simu.Save_Iter()
    comm = simu.mesh.comm
    pvdFile = IO.Paraview.Save_simu(simu, folder, results=["Svm"])
    serial = _ranks.serial_run("solve", "elastic")
    comm.Barrier()
    if comm.Get_rank() != 0:
        return

    u = serial["displacement"].reshape(-1, 2)
    svm_n = serial["Svm"]
    cellsSerial = {tuple(sorted(c)): e for e, c in enumerate(serial["connect"])}
    pieces = sorted(Path(pvdFile).parent.glob("Rank*/solution_0.vtu"))
    assert len(pieces) == comm.Get_size()
    svm = np.full(len(cellsSerial), np.nan)
    for piece in pieces:
        grid = pv.read(piece)
        gids = grid.point_data["GlobalPointIds"].astype(int)
        np.testing.assert_allclose(grid.points[:, :2], serial["nodes"][gids, :2])
        displacement = grid.point_data["displacement"][:, :2]
        assert rel_error(displacement, u[gids], np.abs(u).max()) < 1e-6
        assert rel_error(grid.point_data["Svm"], svm_n[gids], svm_n.max()) < 1e-6
        owned = grid.cell_data["vtkGhostType"] == 0
        for c in np.flatnonzero(owned):
            e = cellsSerial[tuple(sorted(gids[grid.get_cell(c).point_ids]))]
            assert np.isnan(svm[e]), "an owned cell in two pieces"
            svm[e] = grid.cell_data["Svm"][c]
    assert rel_error(svm, serial["Svm_e"]) < 1e-6


@pytest.mark.parametrize("case", _ranks.HISTORIES)
@_memory_or_folder
def test_Set_Iter_over_the_ranks_gives_back_the_rank_rows_ghosts_included(
    case, inFolder, folder
):
    saveFolder = folder if inFolder else ""
    # an earlier run's files in the folder: a read right after Save_Iter sees this run's
    _ranks.history(case, saveFolder, steps=[0.5, 1.25])
    lives = []
    simu = _ranks.history(case, saveFolder, steps=[])
    for step in (1, 2):
        _ranks.load_steps(simu, case, [step])
        lives.append(_ranks.held_rows(simu))

    for i, live in enumerate(lives):
        simu.Set_Iter(i)
        _ranks.assert_held_equal(simu, live, f"iteration {i}")
        assert simu.Get_results(i).keys() == simu.Set_Iter(i).keys()


@pytest.mark.parametrize("case", _ranks.HISTORIES)
def test_Set_Iter_over_the_ranks_gives_the_serial_iterations(case, folder):
    simu = _ranks.history(case, folder)
    mesh = simu.mesh
    serial = _ranks.serial_run("history", case)

    for i in range(simu.Niter):
        simu.Set_Iter(i)
        u = simu.displacement.reshape(-1, 2)
        assert rel_error(u, serial[f"u{i}"][mesh.globalNodes]) < 1e-6
        svm = simu.Result("Svm", nodeValues=False)
        assert rel_error(svm, serial[f"Svm_e{i}"][_ranks.global_elements(mesh)]) < 1e-6


def test_Set_Iter_over_the_ranks_reads_an_earlier_mesh_of_an_order_2_space(folder):
    lives: list = []
    simu = _ranks.two_meshes(folder, lives)

    for i, live in enumerate(lives):
        simu.Set_Iter(i)
        np.testing.assert_array_equal(simu.displacement, live)


def test_Set_Iter_over_the_ranks_raises_on_every_rank_when_a_file_is_missing(folder):
    simu = _ranks.history("plastic", folder, steps=[1])
    comm = simu.mesh.comm
    if comm.Get_rank() == 0:
        Path(
            folder, f"Rank{comm.Get_size() - 1}", "Results", "results0.pickle"
        ).unlink()
    comm.Barrier()

    with pytest.raises(ValueError, match="No such file"):
        simu.Set_Iter(0)


def test_Save_Iter_over_the_ranks_stores_each_row_once(folder):
    simu = _ranks.history("plastic", folder)
    comm = simu.mesh.comm
    rank = comm.Get_rank()

    files = sorted(Path(folder, f"Rank{rank}", "Results").glob("*.pickle"))
    size = Reduce_sum(sum(f.stat().st_size for f in files), comm)
    assert len(files) == 2
    assert not Path(folder, "Results").exists()
    serial = _ranks.serial_run("bytes", "plastic")["bytes"]
    assert serial < size < serial * 1.05 + 1024 * comm.Get_size() * len(files)


def test_Set_Iter_over_the_ranks_refuses_a_file_of_another_partition(folder):
    simu = _ranks.history("plastic", folder, steps=[1])
    comm = simu.mesh.comm
    if comm.Get_rank() == 0:
        path = Path(folder, "Rank0", "Results", "results0.pickle")
        iteration = pickle.loads(path.read_bytes())
        for fields in iteration["quadrature"].values():
            for name in fields:
                fields[name] = fields[name][1:]
        path.write_bytes(pickle.dumps(iteration))
    comm.Barrier()

    with pytest.raises(ValueError, match="Rank0.*saved over another partition"):
        simu.Set_Iter(0)


@pytest.mark.parametrize("case", _ranks.HISTORIES)
@_memory_or_folder
def test_Load_Simu_over_the_ranks_resumes_the_run_where_it_was_saved(
    case, inFolder, folder
):
    whole = _ranks.history(case)
    expected = _ranks.held_rows(whole)
    whole.Set_Iter(0)
    first = _ranks.held_rows(whole)

    stopped = _ranks.history(case, folder if inFolder else "", steps=(1,))
    stopped.Save(folder)
    simu = Simulations.Load_Simu(folder)
    assert simu.mesh.isPartitioned
    _ranks.load_steps(simu, case, [2])

    # the solver is rebuilt: round-off
    _ranks.assert_held_equal(simu, expected, "resumed", rtol=1e-10)
    assert simu.Niter == 2
    simu.Set_Iter(0)
    _ranks.assert_held_equal(simu, first, "iteration 0")
    assert not Path(folder, "Results").exists()


def test_Load_Simu_over_another_rank_count_raises(folder):
    simu = _ranks.history("plastic", folder, steps=[1])
    simu.Save(folder)
    comm = simu.mesh.comm
    if comm.Get_rank() == 0:
        last = Path(folder, f"Rank{comm.Get_size() - 1}")
        last.rename(Path(folder, "moved"))
    comm.Barrier()

    with pytest.raises(ValueError, match="saved over .* rank"):
        Simulations.Load_Simu(folder)


def test_Save_over_the_ranks_removes_an_earlier_serial_save(folder):
    simu = _ranks.history("plastic", folder, steps=[1])
    comm = simu.mesh.comm
    if comm.Get_rank() == 0:
        Path(folder, "simulation.pickle").write_bytes(b"serial")
    comm.Barrier()

    simu.Save(folder)
    comm.Barrier()

    assert not Path(folder, "simulation.pickle").exists()


def test_Load_Simu_over_the_ranks_raises_on_every_rank_when_one_file_is_empty(folder):
    simu = _ranks.history("plastic", folder, steps=[1])
    simu.Save(folder)
    comm = simu.mesh.comm
    if comm.Get_rank() == comm.Get_size() - 1:
        Path(folder, f"Rank{comm.Get_rank()}", "simulation.pickle").write_bytes(b"")
    comm.Barrier()

    with pytest.raises(ValueError, match="empty"):
        Simulations.Load_Simu(folder)


@pytest.mark.parametrize("case", _ranks.RUNS)
def test_Load_Simu_serially_reads_a_run_over_the_ranks_as_the_serial_run(case, folder):
    simu = _ranks.RUNS[case](folder)
    simu.Save(folder)
    if simu.mesh.comm.Get_rank() != 0:
        return

    read = _ranks.serial_run("load", case, folder)

    _ranks.assert_iterations_equal(read, _ranks.serial_run("iterations", case))


@pytest.mark.parametrize("case", _ranks.RUNS)
def test_Set_Iter_after_Gather_gives_the_serial_iterations(case, folder):
    from EasyFEA import Matplotlib

    simu = _ranks.RUNS[case](folder)
    comm = simu.mesh.comm
    serial = _ranks.serial_run("iterations", case) if comm.Get_rank() == 0 else {}

    simu._Gather()

    if comm.Get_rank() != 0:
        return
    _ranks.assert_iterations_equal(_ranks.iterations_of(simu, case), serial)
    if "Svm" not in simu.Results_Available():
        return
    Matplotlib.Movie_simu(simu, "Svm", folder, "movie.gif")
    assert Path(folder, "movie.gif").stat().st_size > 0
