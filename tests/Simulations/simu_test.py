# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""`_Simu`, its members tested once here, over every simulation where they apply."""

import importlib.util
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pytest

from EasyFEA import (
    ElemType,
    Mesh,
    Mesher,
    Models,
    Simulations,
    SolverType,
    TimeSchemes,
)
from EasyFEA.FEM import Field, LagrangeCondition, Load_Mesh
from EasyFEA.Geoms import Domain, Line
from EasyFEA.Simulations import Integrate_terms
from EasyFEA.Simulations.Problem import Problem
from EasyFEA.Solvers import Backend, Newton
from EasyFEA.Utilities import MPI_SIZE, Allgather, Reduce_sum
from EasyFEA.Utilities._cache import CACH_NAME, cached_computed_values

from _builders import element_mesh
from _numerics import rel_error, scatter
from _owned import owned_nodes
from . import _ranks, _reference
from ._fields import bar_mesh
from ._simus import (
    PRESSURE,
    assert_same_state,
    dofs_of_iso,
    every_result,
    incompressible_square,
    stretch_square,
    coupled_phasefield,
    coupling,
    laplacian,
    laplacian_form,
)

L, H, B = 2.0, 0.5, 1.0
E, v = 210e3, 0.3
UD = 1e-3


# ----------------------------------------------
# One simulation of each kind
# ----------------------------------------------


def _bar() -> Mesh:
    """4 QUAD4 in a row."""
    domain = Domain((0, 0), (L, H), H)
    return domain.Mesh_2D([], ElemType.QUAD4, isOrganised=True)


def _box() -> Mesh:
    domain = Domain((0, 0), (L, H), H)
    return domain.Mesh_Extrude(
        [],
        [0, 0, B],
        [1],
        ElemType.HEXA8,
        isOrganised=True,
    )


def _elastic_bar(
    dynamic: bool = False, mesh: Mesh | None = None
) -> Simulations.Elastic:
    mesh = _bar() if mesh is None else mesh
    material = Models.Elastic.Isotropic(mesh.dim, E, v, planeStress=True)
    simu = Simulations.Elastic(mesh, material)
    simu.solver = SolverType.scipy
    if dynamic:
        simu.Solver_Set_Hyperbolic_Algorithm(0.1)
    _reference.pull_bar(simu, UD)
    return simu


def _hyperelastic(dynamic: bool) -> Simulations.HyperElastic:
    material = Models.HyperElastic.NeoHookean(2, K=5e4)
    simu = Simulations.HyperElastic(_bar(), material)
    if dynamic:
        simu.Solver_Set_Hyperbolic_Algorithm(0.1)
    _reference.pull_bar(simu, UD)
    return simu


def test_Simu_Solve_with_a_silent_Newton_prints_no_iteration(capsys):
    simu = _hyperelastic(False)
    simu.Solver_Set_Nonlinear_Strategy(Newton(verbosity=False))

    simu.Solve()

    assert "Newton iteration" not in capsys.readouterr().out


def _inelastic() -> Simulations.InElastic:
    elastic = Models.Elastic.Isotropic(2, E, v)
    behavior = Models.InElastic.Maxwell(elastic, [0.3], [1.0])
    simu = Simulations.InElastic(_bar(), behavior)
    simu.dt = 0.5
    _reference.pull_bar(simu, UD)
    return simu


def _heat(simu: Simulations._Simu, unknowns: list[str]) -> None:
    mesh = simu.mesh
    nodesCold = mesh.Nodes_Conditions(lambda x, y, z: x == 0)
    nodesHot = mesh.Nodes_Conditions(lambda x, y, z: x == L)
    simu.add_dirichlet(nodesCold, [0], unknowns)
    simu.add_dirichlet(nodesHot, [1], unknowns)


def _thermal(transient: bool = False) -> Simulations.Thermal:
    simu = Simulations.Thermal(_bar(), Models.Thermal(1, 1))
    simu.solver = SolverType.scipy
    if transient:
        simu.Solver_Set_Parabolic_Algorithm(0.1)
    _heat(simu, ["t"])
    return simu


def _phasefield(split: str = "He") -> Simulations.PhaseField:
    material = Models.Elastic.Isotropic(2, E, v)
    pfm = Models.PhaseField(
        material,
        split,
        "AT2",
        Gc=1.0,
        l0=0.5,
    )
    simu = Simulations.PhaseField(_bar(), pfm)
    _reference.pull_bar(simu, 1e-2)
    return simu


def _beam(
    dim: int, formulation=Models.Beam.Formulations.EulerBernoulli
) -> Simulations.Beam:
    line = Line((0, 0), (10, 0), 1)
    domain = Domain((-0.5, -0.5), (0.5, 0.5))
    section = domain.Mesh_2D()
    beam = Models.Beam.Isotropic(
        dim,
        line,
        section,
        210e3,
        0.3,
        formulation=formulation,
    )
    list_beam = [beam]
    mesh = Mesher().Mesh_Beams(list_beam, elemType=ElemType.SEG2)
    simu = Simulations.Beam(mesh, list_beam)
    nodesClamped = mesh.Nodes_Point((0, 0))
    nodesTip = mesh.Nodes_Point((10, 0))
    simu.add_dirichlet(nodesClamped, [0] * simu.Get_dof_n(), simu.Get_unknowns())
    loaded = [u for u in ("x", "y", "z") if u in simu.Get_unknowns()]
    simu.add_neumann(nodesTip, [-1] * len(loaded), loaded)
    return simu


def _weakforms(hyperbolic: bool = False) -> Simulations.WeakForms:
    mesh = _bar()
    simu = Simulations.WeakForms(mesh, laplacian(mesh))
    if hyperbolic:
        simu.Solver_Set_Hyperbolic_Algorithm(0.1)
    _heat(simu, simu.Get_unknowns())
    return simu


HAS_JAX = importlib.util.find_spec("jax") is not None

SIMULATIONS: dict[str, Callable[[], Simulations._Simu]] = {
    "Elastic": _elastic_bar,
    "Elastic hyperbolic": lambda: _elastic_bar(True),
    "HyperElastic": lambda: _hyperelastic(False),
    "HyperElastic hyperbolic": lambda: _hyperelastic(True),
    "Thermal": _thermal,
    "Thermal parabolic": lambda: _thermal(True),
    "PhaseField": _phasefield,
    "Beam 1D": lambda: _beam(1),
    "Beam 2D": lambda: _beam(2),
    "Beam 3D": lambda: _beam(3),
    "Beam 2D Timoshenko": lambda: _beam(2, Models.Beam.Formulations.Timoshenko),
    "Beam 3D Timoshenko": lambda: _beam(3, Models.Beam.Formulations.Timoshenko),
    "WeakForms": _weakforms,
}
if HAS_JAX:
    SIMULATIONS["InElastic"] = _inelastic


def _smooth(simu: Simulations._Simu, problemType: str, scale: float) -> np.ndarray:
    """`scale·(1 + x/L)` times the dof index, on every node."""
    x = simu.mesh.coord[:, 0] / L
    dof_n = simu.Get_dof_n(problemType)
    return scale * np.outer(1 + x, np.arange(1, dof_n + 1)).ravel()


def _inject(simu: Simulations._Simu, scale: float = 1.0) -> Simulations._Simu:
    """`scale` times a smooth u, 2u, 3u on every problem, damage in [0.1, 0.2]: a state no solve gave."""
    for problemType in simu.problemTypes:
        u = scale * _smooth(simu, problemType, 0.1 if problemType == "damage" else 1e-3)
        simu._Set_dofsValues(problemType, u, 2 * u, 3 * u)
    return simu


def _injected(name: str) -> Simulations._Simu:
    return _inject(SIMULATIONS[name]())


def _bar_displacement(simu: Simulations._Simu) -> np.ndarray:
    """The pulled bar's exact displacement, as a dof vector."""
    u = _reference.bar_displacement(
        simu.mesh.coord,
        L,
        UD,
        v,
        simu.mesh.dim,
    )
    return u.ravel()


# ----------------------------------------------
# _Simu
# ----------------------------------------------


def test_Simu_describes_its_mesh_model_solver_and_conditions():
    simu = _elastic_bar()

    text = str(simu)

    for section in ("Mesh", "Model", "solver", "Boundary Conditions", "Results"):
        assert section in text


def test_Simu_describes_its_petsc_options():
    simu = _phasefield()
    simu.solver = SolverType.petsc

    text = str(simu)

    for problemType in simu.problemTypes:
        kspType, pcType, solverType = simu._Solver_Get_PETSc4Py_Options(problemType)
        assert f"({problemType}) {kspType}, {pcType}, {solverType}" in text


PROBLEM_TYPES = {
    "Elastic": ["displacement"],
    "HyperElastic": ["displacement"],
    "InElastic": ["displacement"],
    "Thermal": ["thermal"],
    "PhaseField": ["displacement", "damage"],
    "Beam": ["displacement"],
    "WeakForms": ["weakForm"],
}


def _kind(name: str) -> str:
    return name.split()[0]


def test_Simu_problemTypes_names_each_problem_solved(subtests):
    for name, make in SIMULATIONS.items():
        with subtests.test(simulation=name):
            assert list(make().problemTypes) == PROBLEM_TYPES[_kind(name)]


UNKNOWNS = {
    "Elastic": ["x", "y"],
    "Elastic hyperbolic": ["x", "y"],
    "HyperElastic": ["x", "y"],
    "HyperElastic hyperbolic": ["x", "y"],
    "InElastic": ["x", "y"],
    "Thermal": ["t"],
    "Thermal parabolic": ["t"],
    "PhaseField": ["x", "y"],
    "Beam 1D": ["x"],
    "Beam 2D": ["x", "y", "rz"],
    "Beam 3D": ["x", "y", "z", "rx", "ry", "rz"],
    "Beam 2D Timoshenko": ["x", "y", "rz"],
    "Beam 3D Timoshenko": ["x", "y", "z", "rx", "ry", "rz"],
    "WeakForms": ["u"],
}


def test_Simu_Get_unknowns_of_the_default_problem(subtests):
    for name, make in SIMULATIONS.items():
        with subtests.test(simulation=name):
            assert make().Get_unknowns() == UNKNOWNS[name]


def test_Simu_Get_unknowns_of_each_problem():
    simu = _phasefield()

    assert simu.Get_unknowns("damage") == ["d"]
    with pytest.raises(ValueError):
        simu.Get_unknowns("thermal")


def test_Simu_Get_unknowns_of_a_vector_weak_form():
    plate, block = _bar(), _box()

    plateSimu = Simulations.WeakForms(plate, laplacian(plate, 2))
    blockSimu = Simulations.WeakForms(block, laplacian(block, 3))

    assert plateSimu.Get_unknowns() == ["x", "y"]
    assert blockSimu.Get_unknowns() == ["x", "y", "z"]


def test_Simu_Get_dof_n_counts_the_unknowns(subtests):
    for name, make in SIMULATIONS.items():
        with subtests.test(simulation=name):
            simu = make()
            for problemType in simu.problemTypes:
                dof_n = simu.Get_dof_n(problemType)
                assert dof_n == len(simu.Get_unknowns(problemType))


def test_Simu_Assembly_of_conduction_conserves_constants_and_heat():
    simu = _thermal()
    simu.rho = 2.0

    K, C, M, F = simu.Assembly()

    assert rel_error(K @ np.ones(simu.mesh.Nn), 0.0, scale=1.0) < 1e-12
    assert rel_error(C.sum(), 2.0 * L * H) < 1e-12
    assert not M.data.any() and not F.any()


def test_Simu_Calc_Energy_of_the_stiffness_is_the_strain_energy():
    """Half E·eps² over the bar, for its exact displacement."""
    simu = _elastic_bar()
    u = _bar_displacement(simu)

    energy = simu.Calc_Energy("K", u)

    assert rel_error(energy, E * (UD / L) ** 2 / 2 * L * H) < 1e-12
    assert energy == simu.Calc_Energy("K", u, dofs=simu.Get_dofs())


def _reaction_at_x_L(simu: Simulations._Simu, unknown: str) -> float:
    nodes = simu.mesh.Nodes_Conditions(lambda x, y, z: x == L)
    dofs = simu.Bc_dofs_nodes(nodes, [unknown])
    return simu.Calc_Resultant(dofs)


def test_Simu_Calc_Reaction_balances_the_pulled_end():
    simu = _elastic_bar()
    simu.Solve()

    assert rel_error(_reaction_at_x_L(simu, "x"), E * UD / L * H) < 1e-10


def test_Simu_Calc_Reaction_adds_the_inertia_of_a_dynamic_scheme():
    """An equilibrated bar stays at rest, so its reaction is the static one."""
    simu = _elastic_bar()
    simu.Solve()
    simu.Solver_Set_Hyperbolic_Algorithm(0.1)

    simu.Solve()

    assert rel_error(_reaction_at_x_L(simu, "x"), E * UD / L * H) < 1e-10


def test_Simu_Calc_Reaction_adds_the_capacity_of_a_parabolic_scheme():
    """A steady slab conducts k·ΔT/L·H through its hot end."""
    simu = _thermal(transient=True)
    simu.Solver_Set_Elliptic_Algorithm()
    simu.Solve()
    simu.Solver_Set_Parabolic_Algorithm(0.1)

    simu.Solve()

    assert rel_error(_reaction_at_x_L(simu, "t"), 1.0 / L * H) < 1e-10


def test_Simu_Calc_Reaction_of_all_dofs_sums_to_zero_without_loads():
    simu = _elastic_bar()
    simu.Solve()

    reaction = simu.Calc_Reaction()

    assert reaction.shape == (simu.mesh.Nn * 2,)
    assert abs(reaction.sum()) < 1e-10 * np.abs(reaction).max()


def test_Simu_Calc_Resultant_is_the_sum_of_Calc_Reaction():
    simu = _elastic_bar()
    simu.Solve()
    nodes = simu.mesh.Nodes_Conditions(lambda x, y, z: x == L)
    dofs = simu.Bc_dofs_nodes(nodes, ["x"])

    assert simu.Calc_Resultant(dofs) == np.sum(simu.Calc_Reaction(dofs))


def test_Simu_Calc_Reaction_is_not_implemented_when_nonlinear():
    simu = _hyperelastic(False)
    simu.Solve()

    with pytest.raises(NotImplementedError):
        simu.Calc_Reaction()


def test_Simu_Get_terms_of_Elastic_are_its_stiffness_mass_and_damping():
    simu = _elastic_bar()
    x = {simu.problemType: simu.displacement}
    assert [term.slots for term in simu.Get_terms(x)] == [("K",), ("M",)]

    simu.Set_Rayleigh_Damping_Coefs(coefM=0.1, coefK=0.2)

    slots = [term.slots for term in simu.Get_terms(x)]
    assert slots == [("K",), ("M",), ("C",), ("C",)]
    assert [term.scale for term in simu.Get_terms(x)[2:]] == [0.2, 0.1]


def test_Simu_Get_terms_integrates_to_one_contribution_per_group():
    mesh = bar_mesh("QUAD4+TRI3")
    simu = Simulations.Elastic(mesh, Models.Elastic.Isotropic(2))

    pt = simu.problemType
    x = {pt: simu.displacement}
    list_contribution = Integrate_terms(simu, simu.Get_terms(x, pt), pt)
    Ks, Ms = (
        [
            contribution
            for contribution in list_contribution
            if contribution.slot == slot
        ]
        for slot in "KM"
    )

    assert (
        [contribution.group for contribution in Ks]
        == [contribution.group for contribution in Ms]
        == mesh.Get_list_groupElem(2)
    )
    for contribution in Ks + Ms:
        n = contribution.group.nPe * 2
        assert contribution.block == (pt, pt)
        assert contribution.array.shape == (contribution.group.Ne, n, n)
    assert {contribution.slot for contribution in list_contribution} == {"K", "M"}


def test_Simu_Save_Iter_pins_memory_or_disk_per_entry(tmp_path):
    simu = _elastic_bar()
    simu.Save_Iter()
    simu.Save_Iter()
    simu.folder = str(tmp_path / "run")
    simu.Save_Iter()
    simu.Save_Iter()

    assert simu.Niter == 4
    assert all("indexMesh" in simu.Get_results(i) for i in range(simu.Niter))
    resultsDir = os.path.join(simu.folder, "Results")
    assert sorted(os.listdir(resultsDir)) == ["results2.pickle", "results3.pickle"]


def test_Simu_Save_Iter_writes_to_the_folder_given_at_construction(tmp_path):
    mesh = _bar()
    folder = str(tmp_path / "run")
    simu = Simulations.Elastic(mesh, Models.Elastic.Isotropic(2), folder=folder)

    simu.Save_Iter()

    assert os.path.isfile(os.path.join(folder, "Results", "results0.pickle"))


def _mesh_files(folder: str) -> dict[str, int]:
    """Every mesh file in `folder`, by path relative to it, with its modification time."""
    return {
        str(path.relative_to(folder)): path.stat().st_mtime_ns
        for path in Path(folder).rglob("Meshes/*.pickle")
    }


def test_Simu_mesh_set_under_a_folder_is_on_disk_before_any_Save_Iter(tmp_path):
    folder = str(tmp_path)
    simu = Simulations.Elastic(_bar(), Models.Elastic.Isotropic(2), folder=folder)
    simu.mesh = _bar()

    assert _mesh_files(folder).keys() == {
        os.path.join("Meshes", "mesh0.pickle"),
        os.path.join("Meshes", "mesh1.pickle"),
    }


def test_Simu_folder_set_writes_the_current_mesh(tmp_path):
    simu = Simulations.Elastic(_bar(), Models.Elastic.Isotropic(2))
    simu.mesh = _bar()

    simu.folder = str(tmp_path)

    assert _mesh_files(simu.folder).keys() == {os.path.join("Meshes", "mesh1.pickle")}


def test_Simu_mesh_edited_after_Save_Iter_in_a_folder_is_a_new_mesh_index(tmp_path):
    simu = _injected("Elastic")
    simu.folder = str(tmp_path)
    coord = simu.mesh.coord.copy()
    simu.Save_Iter()

    simu.mesh.Translate(dy=1)
    simu.Save_Iter()

    assert simu.Nmesh == 2
    for i, dy in enumerate((0, 1)):
        assert simu.Set_Iter(i)["indexMesh"] == i
        np.testing.assert_array_equal(simu.mesh.coord, coord + [0, dy, 0])


def test_Simu_mesh_edited_with_no_iteration_saved_on_it_rewrites_its_file(tmp_path):
    simu = Simulations.Elastic(_bar(), Models.Elastic.Isotropic(2), str(tmp_path))

    simu.mesh.Translate(dy=1)

    assert simu.Nmesh == 1
    written = Load_Mesh(os.path.join(simu.folder, "Meshes", "mesh0.pickle"))
    np.testing.assert_array_equal(written.coord, simu.mesh.coord)


def test_Simu_mesh_edited_without_a_folder_is_seen_by_the_saved_iterations():
    simu = _injected("Elastic")
    simu.Save_Iter()

    simu.mesh.Translate(dy=1)
    simu.Save_Iter()

    assert simu.Nmesh == 1
    assert {simu.Get_results(i)["indexMesh"] for i in range(2)} == {0}


def test_Simu_Save_Iter_never_creates_or_rewrites_a_mesh_file(tmp_path):
    folder = str(tmp_path)
    simu = Simulations.Elastic(_bar(), Models.Elastic.Isotropic(2), folder=folder)
    written = _mesh_files(folder)

    simu.Save_Iter()
    simu.Save_Iter()

    assert _mesh_files(folder) == written


def _saved_iterations(simu: Simulations._Simu) -> list[dict]:
    return [simu.Get_results(i) for i in range(simu.Niter)]


def _assert_same_iterations(actual: list[dict], expected: list[dict]) -> None:
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert a.keys() == e.keys()
        for key in e:
            assert np.array_equal(a[key], e[key])


def test_Simu_Load_Simu_reads_a_moved_run(tmp_path):
    simu = _hyperelastic(True)
    simu.folder = str(tmp_path / "cluster")
    for _ in range(3):
        simu.Solve()
        simu.Save_Iter()
    saved = _saved_iterations(simu)
    simu.Save(simu.folder)
    folder = str(tmp_path / "laptop")
    shutil.move(simu.folder, folder)

    simu = Simulations.Load_Simu(folder)

    assert simu.folder == folder
    _assert_same_iterations(_saved_iterations(simu), saved)
    simu.Solve()
    simu.Save_Iter()
    assert os.path.isfile(os.path.join(folder, "Results", "results3.pickle"))


def test_Simu_Load_Simu_reads_a_moved_run_saved_under_another_spelling(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """Written in the relative folder `cluster`, saved in the absolute one."""
    monkeypatch.chdir(tmp_path)
    simu = _injected("Elastic")
    simu.folder = "cluster"
    simu.Save_Iter()
    saved = _saved_iterations(simu)
    simu.Save(str(tmp_path / "cluster"))
    folder = str(tmp_path / "laptop")
    shutil.move("cluster", folder)

    simu = Simulations.Load_Simu(folder)

    _assert_same_iterations(_saved_iterations(simu), saved)


def test_Simu_Get_results_of_a_folder_run_is_a_copy_of_its_scalars(tmp_path):
    simu = _injected("Elastic")
    simu.folder = str(tmp_path)
    simu.Save_Iter({"loads": [1.0]})

    simu.Get_results(0)["loads"].append(2.0)

    assert simu.Get_results(0)["loads"] == [1.0]


def test_Simu_folder_changed_mid_run_keeps_earlier_iterations_readable(tmp_path):
    simu = _injected("Elastic hyperbolic")
    simu.folder = str(tmp_path / "first")
    simu.Save_Iter({"load": 1.0})
    simu.folder = ""
    simu.Save_Iter({"load": 2.0})
    simu.folder = str(tmp_path / "second")
    simu.Save_Iter({"load": 3.0})
    saved = _saved_iterations(simu)

    simu.folder = ""

    _assert_same_iterations(_saved_iterations(simu), saved)
    assert [results["load"] for results in saved] == [1.0, 2.0, 3.0]


def test_Simu_Save_Iter_records_the_newton_convergence():
    simu = _hyperelastic(False)
    simu.Solve()

    simu.Save_Iter()

    results = simu.Get_results()
    assert results["newtonIter"] == len(results["list_norm_r"]) > 0


def test_Simu_Set_Iter_restores_what_its_iteration_recorded():
    simu = _hyperelastic(False)
    for _ in range(2):
        simu.Solve()
        simu.Save_Iter()

    simu.Set_Iter(0)
    simu.Save_Iter()

    first, second, restored = (simu.Get_results(i) for i in range(3))
    assert second["newtonIter"] != first["newtonIter"]
    assert restored["newtonIter"] == first["newtonIter"]
    assert restored["list_norm_r"] == first["list_norm_r"]


def test_Simu_Get_results_is_a_copy_of_a_saved_iteration():
    simu = _elastic_bar()
    simu.Save_Iter()

    simu.Get_results(0)["displacement"] = None

    assert simu.Get_results(-1)["displacement"] is not None
    with pytest.raises(AssertionError, match="iter"):
        simu.Get_results(1)


def test_Simu_Set_Iter_restores_the_saved_solution():
    simu = _injected("Elastic")
    saved = simu.displacement.copy()
    simu.Save_Iter()
    simu._Set_dofsValues(simu.problemType, np.zeros_like(saved))

    results = simu.Set_Iter(0)

    assert np.array_equal(simu.displacement, saved)
    assert results["indexMesh"] == 0


def test_Simu_Set_Iter_restores_the_mesh_of_the_iteration():
    simu = _thermal()
    first = simu.mesh
    simu.Save_Iter()
    simu.mesh = _box()
    simu.Save_Iter()

    simu.Set_Iter(0)

    assert simu.mesh is first


def test_Simu_Set_Iter_restores_speed_and_accel_of_a_dynamic_step():
    simu = _injected("Elastic hyperbolic")
    simu.Save_Iter()
    speed, accel = simu.speed.copy(), simu.accel.copy()
    _states(simu)

    simu.Set_Iter(0)

    assert np.array_equal(simu.speed, speed) and np.array_equal(simu.accel, accel)


LOAD_SHARES = {
    "newmark": (TimeSchemes.Hyperbolic.Newmark, {}, 1),
    "hht": (TimeSchemes.Hyperbolic.HHT, {"alpha": 1 / 6}, 5 / 6),
    "midpoint": (TimeSchemes.Hyperbolic.Midpoint, {}, 0.5),
    "euler_explicit": (TimeSchemes.Hyperbolic.EulerExplicit, {}, 0),
}
"""Each scheme and the share of the end-of-step load its evaluation point takes."""


def _tip_loaded_step(simu: Simulations.Elastic, load: float) -> np.ndarray:
    """One step of the bar on its supports under a tip load `load` in x; the state (u, v, a) it reaches."""
    simu.Bc_Init()
    _reference.add_bar_supports(simu)
    nodesTip = simu.mesh.Nodes_Conditions(lambda x, y, z: x == L)
    simu.add_neumann(nodesTip, [load], ["x"])
    simu.Solve()
    return np.concatenate([simu.displacement, simu.speed, simu.accel])


def test_Simu_Solve_reads_the_external_load_at_the_evaluation_point(subtests):
    """A tip load stepping from P0 to P1 acts as the scheme's blend of the two; after Set_Iter the previous load is forgotten, so the step reads its own load whole."""
    P0, P1 = 1.0, 3.0
    for name, (scheme, params, share) in LOAD_SHARES.items():
        with subtests.test(scheme=name):
            simu = _elastic_bar()
            simu.Solver_Set_Hyperbolic_Algorithm(0.1, scheme, **params)
            _tip_loaded_step(simu, P0)
            simu.Save_Iter()

            jumped = _tip_loaded_step(simu, P1)
            simu.Set_Iter(0)
            blended = _tip_loaded_step(simu, share * P1 + (1 - share) * P0)

            assert rel_error(jumped, blended) < 1e-10


NEWTON_KEYS = {"newtonIter", "timeIter", "list_norm_r"}

SAVED_KEYS = {
    "Elastic": {"displacement"},
    "Elastic hyperbolic": {"displacement", "speed", "accel"},
    "HyperElastic": {"displacement"} | NEWTON_KEYS,
    "HyperElastic hyperbolic": {"displacement", "speed", "accel"} | NEWTON_KEYS,
    "Thermal": {"thermal"},
    "Thermal parabolic": {"thermal", "thermalDot"},
    "PhaseField": {
        "displacement",
        "damage",
        "Niter",
        "timeIter",
        "convIter",
        "damageMax",
    },
    "Beam 1D": {"displacement"},
    "Beam 2D": {"displacement"},
    "Beam 3D": {"displacement"},
    "Beam 2D Timoshenko": {"displacement"},
    "Beam 3D Timoshenko": {"displacement"},
    "WeakForms": {"u"},
    "WeakForms hyperbolic": {"u", "v", "a"},
    "InElastic": {"displacement"} | NEWTON_KEYS,
    "IncompressibleHyperElastic": {"displacement", "pressure"} | NEWTON_KEYS,
}
"""`Get_results` keys of each simulation, saved before any solve, internal and external variables aside."""


EVERY_SIMULATION = {
    **SIMULATIONS,
    "WeakForms hyperbolic": lambda: _weakforms(hyperbolic=True),
    "IncompressibleHyperElastic": lambda: incompressible_square(),
}


def test_Simu_Get_results_keeps_the_key_names_of_each_simulation(subtests):
    for name, make in EVERY_SIMULATION.items():
        with subtests.test(simulation=name):
            simu = make()
            simu.Save_Iter()

            keys = {
                key
                for key in simu.Get_results()
                if not key.startswith(("internal/", "external/"))
            }
            assert keys == SAVED_KEYS[name] | {"indexMesh"}


ALGORITHMS: dict[str, tuple[int, Callable[[Simulations._Simu], None]]] = {
    "elliptic": (1, lambda simu: simu.Solver_Set_Elliptic_Algorithm()),
    "parabolic": (2, lambda simu: simu.Solver_Set_Parabolic_Algorithm(0.1)),
    "hyperbolic": (3, lambda simu: simu.Solver_Set_Hyperbolic_Algorithm(0.1)),
}
"""Number of roles (u, v, a) each algorithm integrates, and how to set it."""


def _u_v_a(simu: Simulations._Simu) -> dict[str, tuple[np.ndarray, ...]]:
    return {
        problemType: (
            simu._Get_u_n(problemType),
            simu._Get_v_n(problemType),
            simu._Get_a_n(problemType),
        )
        for problemType in simu.problemTypes
    }


def _set_u_v_a(simu: Simulations._Simu, seed: int) -> dict[str, tuple[np.ndarray, ...]]:
    """Distinct random u, v, a on every problem."""
    rng = np.random.default_rng(seed)
    for problemType in simu.problemTypes:
        n = simu._Get_u_n(problemType).size
        simu._Set_dofsValues(problemType, *rng.standard_normal((3, n)))
    return _u_v_a(simu)


def test_Simu_Set_Iter_restores_the_roles_its_algorithm_saves(subtests):
    """u always, v from parabolic on, a from hyperbolic on, as far as declared; every other role as zero."""
    for name, make in EVERY_SIMULATION.items():
        for algo, (nRoles, setAlgo) in ALGORITHMS.items():
            with subtests.test(simulation=name, algo=algo):
                simu = make()
                setAlgo(simu)
                saved = _set_u_v_a(simu, 0)
                simu.Save_Iter()
                _set_u_v_a(simu, 1)

                simu.Set_Iter(0)

                restored = _u_v_a(simu)
                for problemType, names in simu.dofFields.items():
                    kept = min(nRoles, len(names))
                    for role, (value, live) in enumerate(
                        zip(saved[problemType], restored[problemType])
                    ):
                        expected = value if role < kept else np.zeros_like(value)
                        assert np.array_equal(live, expected), (problemType, role)


def test_Simu_Set_Iter_shares_no_array_with_the_saved_iteration():
    """In memory, `Set_Iter` copies the saved arrays: a write into either leaves the other as it was."""
    simu = _elastic_bar(dynamic=True)
    _set_u_v_a(simu, 0)
    simu.Save_Iter()
    simu.Set_Iter(0)
    live = _u_v_a(simu)

    for value in simu.Get_results(0).values():
        if isinstance(value, np.ndarray):
            value[:] = np.nan

    for before, after in zip(live[simu.problemType], _u_v_a(simu)[simu.problemType]):
        assert np.array_equal(before, after)


def test_Simu_Results_Available_include_the_displacement_matrix(subtests):
    for name, make in SIMULATIONS.items():
        with subtests.test(simulation=name):
            assert "displacement_matrix" in make().Results_Available()


def test_Simu_Result_computes_every_available_result(subtests):
    """Per node or per element (dof vectors flattened), or a scalar."""
    for name in SIMULATIONS:
        simu = _injected(name)
        for result in simu.Results_Available():
            with subtests.test(simulation=name, result=result):
                for nodeValues, N in ((True, simu.mesh.Nn), (False, simu.mesh.Ne)):
                    values = simu.Result(result, nodeValues=nodeValues)
                    assert values is not None
                    assert np.isfinite(values).all()
                    assert np.ndim(values) == 0 or np.shape(values)[0] % N == 0


def test_Simu_Result_of_an_unknown_name_raises():
    with pytest.raises(ValueError, match="unknown"):
        _elastic_bar().Result("unknown")


def test_Simu_Result_at_an_iteration_reads_that_iteration():
    simu = _thermal()
    simu.Save_Iter()
    _inject(simu)
    simu.Save_Iter()

    assert np.all(simu.Result("thermal", iter=0) == 0)
    assert np.array_equal(simu.Result("thermal", iter=1), simu.thermal)


def _saved_twice(name: str) -> Simulations._Simu:
    """Iterations 0 and 1 saved with the injected state times 1 and 2, then times 3 live, unsaved."""
    simu = SIMULATIONS[name]()
    for scale in (1, 2):
        _inject(simu, scale).Save_Iter()
    return _inject(simu, 3)


def test_Simu_Result_at_an_iteration_leaves_the_simulation_where_it_is(subtests):
    for name in SIMULATIONS:
        with subtests.test(simulation=name):
            simu = _saved_twice(name)
            live, liveResults = _u_v_a(simu), every_result(simu)

            read = [
                {key: np.asarray(simu.Result(*key, iter=i)) for key in liveResults}
                for i in range(simu.Niter)
            ]

            for problemType, roles in live.items():
                for before, after in zip(roles, _u_v_a(simu)[problemType]):
                    assert np.array_equal(before, after)
            assert_same_state(every_result(simu), liveResults)
            for i, values in enumerate(read):
                simu.Set_Iter(i)
                assert_same_state(values, every_result(simu))


def test_Simu_Result_at_two_iterations_subtract():
    simu = _saved_twice("Elastic")

    difference = simu.Result("ux", iter=1) - simu.Result("ux", iter=0)

    assert np.array_equal(difference, simu.Result("ux", iter=0))


def test_Simu_Results_Iter_Summary_is_empty_by_default():
    assert _injected("Elastic").Results_Iter_Summary() == ([], [])


def _solved_phasefield() -> Simulations.PhaseField:
    """Solved and saved: a phase-field iteration records what only its staggered solve knows."""
    simu = _phasefield()
    simu.Solve()
    simu.Save_Iter()
    return simu


def test_Simu_Results_Iter_Summary_of_PhaseField_follows_each_iteration():
    simu = _solved_phasefield()
    simu.Solve()
    simu.Save_Iter()

    iterations, labelValues = simu.Results_Iter_Summary()

    assert iterations == [0, 1]
    assert all(values.shape == (2,) for _, values in labelValues)
    damage = dict(labelValues)[r"$\phi$"]
    assert damage[1] == simu.damage.max()


def test_Simu_Save_Iter_of_PhaseField_stores_the_max_of_the_damage_it_saves():
    simu = _phasefield()
    for _ in range(2):
        simu.Solve()
        simu.Save_Iter()
    simu.Set_Iter(0)
    simu.Save_Iter()

    damage = [simu.Get_results(i)["damage"] for i in range(simu.Niter)]
    assert damage[1].max() != damage[0].max()
    for i, d in enumerate(damage):
        assert simu.Get_results(i)["damageMax"] == d.max()


def test_Simu_Results_Iter_Summary_of_a_folder_run_reads_no_result_file(tmp_path):
    simu = _phasefield()
    simu.folder = str(tmp_path)
    for _ in range(2):
        simu.Solve()
        simu.Save_Iter()
    iterations, labelValues = simu.Results_Iter_Summary()

    shutil.rmtree(os.path.join(simu.folder, "Results"))

    assert simu.Results_Iter_Summary()[0] == iterations
    for (label, values), (_, expected) in zip(
        simu.Results_Iter_Summary()[1], labelValues
    ):
        assert np.array_equal(values, expected), label


def test_Simu_Results_dict_Energy_per_simulation():
    elastic = _injected("Elastic")
    phasefield = _injected("PhaseField")

    assert elastic.Results_dict_Energy() == {r"$\Psi_{elas}$": elastic.Result("Wdef")}
    energies = list(phasefield.Results_dict_Energy().values())
    assert energies[2] == energies[0] + energies[1]
    assert _injected("Thermal").Results_dict_Energy() == {}


def test_Simu_Results_displacement_matrix_pads_the_translations_to_three_columns():
    simu = _injected("Elastic")
    Nn = simu.mesh.Nn

    matrix = simu.Results_displacement_matrix()

    assert matrix.shape == (Nn, 3)
    assert np.array_equal(matrix[:, :2], simu.displacement.reshape(Nn, 2))
    assert np.all(matrix[:, 2] == 0)


def test_Simu_Results_nodeFields_elementFields_are_available_results(subtests):
    for name, make in SIMULATIONS.items():
        simu = make()
        for details in (False, True):
            with subtests.test(simulation=name, details=details):
                nodesField, elementsField = simu.Results_nodeFields_elementFields(
                    details
                )
                assert set(nodesField + elementsField) <= set(simu.Results_Available())


def test_Simu__Check_dofs_rejects_an_unknown_direction():
    simu = _elastic_bar()

    simu._Check_dofs(simu.problemType, ["x", "y"])
    with pytest.raises(AssertionError, match="z"):
        simu._Check_dofs(simu.problemType, ["z"])


def test_Simu__Check_dim_mesh_material_rejects_a_model_of_another_dimension():
    with pytest.raises(AssertionError, match="same dimensions"):
        Simulations.Elastic(_bar(), Models.Elastic.Isotropic(3))


def test_Simu_model_is_the_given_model():
    material = Models.Elastic.Isotropic(2)

    assert Simulations.Elastic(_bar(), material).model is material


def test_Simu_mass_is_rho_times_the_volume():
    rho, thickness = 7.8, 3.0
    plate = Simulations.Elastic(
        _bar(), Models.Elastic.Isotropic(2, thickness=thickness)
    )
    block = Simulations.Elastic(_box(), Models.Elastic.Isotropic(3))
    beam = _beam(2)
    for simu in (plate, block, beam):
        simu.rho = rho

    assert rel_error(plate.mass, rho * L * H * thickness) < 1e-12
    assert rel_error(block.mass, rho * L * H * B) < 1e-12
    assert rel_error(beam.mass, rho * 10 * 1) < 1e-12
    assert _beam(1).mass is not None and _thermal().mass is None


def test_Simu_center_is_the_centroid():
    plate = Simulations.Elastic(_bar(), Models.Elastic.Isotropic(2))
    block = Simulations.Elastic(_box(), Models.Elastic.Isotropic(3))

    assert rel_error(plate.center, [L / 2, H / 2, 0]) < 1e-12
    assert rel_error(block.center, [L / 2, H / 2, B / 2]) < 1e-12
    assert rel_error(_beam(2).center, [5, 0, 0]) < 1e-12
    assert _thermal().center is None


def test_Simu_folder_is_created_and_can_be_unset(tmp_path):
    simu = _elastic_bar()
    folder = str(tmp_path / "run")

    simu.folder = folder
    simu.Save_Iter()
    simu.folder = ""
    simu.Save_Iter()

    assert os.path.isdir(folder)
    assert all("indexMesh" in simu.Get_results(i) for i in range(2))
    with pytest.raises(AssertionError):
        simu.folder = None


def test_Simu_Niter_counts_the_saved_iterations():
    simu = _thermal()
    assert simu.Niter == 0

    for _ in range(3):
        simu.Save_Iter()

    assert simu.Niter == 3


def test_Simu_Get_lb_ub_bounds_only_a_bound_constrained_damage():
    simu = _phasefield()
    assert [b.size for b in simu.Get_lb_ub(simu.D)] == [0, 0]
    simu.phaseFieldModel.solver = simu.phaseFieldModel.SolverType.BoundConstrain
    solver = simu.solver

    lb, ub = simu.Get_lb_ub(simu.D)

    assert lb.size == ub.size == simu.mesh.Nn and np.all(ub == 1)
    assert simu.solver == solver
    assert [b.size for b in _thermal().Get_lb_ub("thermal")] == [0, 0]


def test_Simu_problemType_is_the_first_problem_type():
    assert _elastic_bar().problemType == "displacement"


def test_Simu_timeScheme_follows_the_solver_setters():
    simu = _thermal()
    assert simu.timeScheme == TimeSchemes.Elliptic()

    simu.Solver_Set_Parabolic_Algorithm(0.1)
    assert simu.timeScheme == TimeSchemes.Parabolic(0.1)
    simu.Solver_Set_Hyperbolic_Algorithm(0.1, Hyperbolic.HHT, alpha=0.2)
    assert simu.timeScheme == Hyperbolic.HHT(0.1, alpha=0.2)
    simu.Solver_Set_Elliptic_Algorithm()
    assert simu.timeScheme == TimeSchemes.Elliptic()


def test_Simu_inDim_is_the_space_the_unknowns_live_in():
    assert _thermal().inDim == 2
    assert Simulations.Thermal(_box(), Models.Thermal(1)).inDim == 3
    assert _beam(1).inDim == 2 and _beam(3).inDim == 3


TRANSFORMS = {
    "rotate": lambda mesh: mesh.Rotate(45, mesh.center),
    "translate": lambda mesh: mesh.Translate(dy=-10),
    "symmetry": lambda mesh: mesh.Symmetry(mesh.center, (1, 0)),
}


def test_Simu_mesh_transform_flags_reassembly(subtests):
    for name, transform in TRANSFORMS.items():
        with subtests.test(transform=name):
            simu = _thermal()
            simu.Assembly()

            transform(simu.mesh)

            assert simu.needUpdate


def test_Simu_mesh_change_resets_the_conditions_and_the_solution():
    simu = _injected("Thermal")
    simu.Assembly()

    simu.mesh = _box()

    assert simu.needUpdate
    assert simu.Bc_Dirichlet == []
    assert np.all(simu.thermal == 0) and simu.thermal.size == simu.mesh.Nn


def test_Simu_Nmesh_counts_the_meshes_set():
    simu = _thermal()

    simu.mesh = _box()
    simu.mesh = simu.mesh

    assert simu.Nmesh == 3


def test_Simu_isGathered_in_serial():
    assert _thermal().isGathered


def test_Simu__Gather_keeps_the_mesh_in_serial():
    simu = _thermal()
    mesh = simu.mesh

    simu._Gather()

    assert simu.mesh is mesh


def test_Simu_dim_is_the_model_dimension():
    assert _elastic_bar().dim == 2
    assert _thermal().dim == 1
    assert _beam(3).dim == 3


def test_Simu_thickness_scales_only_plane_problems():
    plate = Simulations.Elastic(_bar(), Models.Elastic.Isotropic(2, thickness=3.0))
    thermal = Simulations.Thermal(_bar(), Models.Thermal(1, thickness=3.0))
    mesh = _bar()
    weakForms = Models.WeakForms(
        Field(mesh.groupElem, 1), laplacian_form(), thickness=3.0
    )

    assert plate.thickness == thermal.thickness == 3.0
    assert Simulations.WeakForms(mesh, weakForms).thickness == 3.0
    assert Simulations.Elastic(_box(), Models.Elastic.Isotropic(3)).thickness == 1.0
    assert _beam(2).thickness == 1.0


def test_Simu__Solver_Get_A_b_subtracts_an_internal_force_Assembly_leaves_out(
    monkeypatch,
):
    domain = Domain((0, 0), (1, 1))
    mesh = domain.Mesh_2D()
    simu = Simulations.Thermal(mesh, Models.Thermal(1, 1))

    def Ones(groupElem):
        K_e = np.zeros((groupElem.Ne, groupElem.nPe, groupElem.nPe))
        return K_e, np.ones((groupElem.Ne, groupElem.nPe))

    def F_b(slots: str) -> tuple[np.ndarray, np.ndarray]:
        terms = [Simulations.Term(slots, Ones)]
        monkeypatch.setattr(simu, "Get_terms", lambda x, problemType=None: terms)
        simu.Need_Update()
        return simu.Assembly()[3], simu._Solver_Get_A_b()[1]

    simu.Solver_Set_Nonlinear_Strategy(Newton())
    (load, b_load), (F, b_force) = F_b("KF"), F_b("KR")

    assert np.abs(load).max() > 0
    assert np.array_equal(b_load, load)
    assert not F.any()
    assert np.array_equal(b_force, -load)


def test_Simu_Assembly_over_two_fields_places_each_block_at_its_offsets():
    U = Simulations.PhaseField.U
    D = Simulations.PhaseField.D
    simu = coupled_phasefield(Simulations.Term("K", coupling, problemTypes=((D, U),)))
    mesh = simu.mesh
    groupElem = mesh.groupElem
    Nu, Nd = 2 * mesh.Nn, mesh.Nn
    K_u, _, _, F_u = simu.Assembly(U)
    K_d, _, _, F_d = coupled_phasefield(mesh=mesh).Assembly(D)

    K, C, M, F = simu.Assembly((U, D))

    K_du = scatter(
        coupling(groupElem),
        groupElem.Get_assembly_e(1),
        groupElem.Get_assembly_e(2),
        (Nd, Nu),
    )
    dense = K.toarray()
    assert K.shape == C.shape == M.shape == (Nu + Nd, Nu + Nd)
    assert np.allclose(dense[:Nu, :Nu], K_u.toarray())
    assert np.allclose(dense[Nu:, Nu:], K_d.toarray())
    assert np.allclose(dense[Nu:, :Nu], K_du.toarray())
    assert not dense[:Nu, Nu:].any()
    assert np.allclose(F, np.concatenate([F_u, F_d]))


def test_Simu_Assembly_raises_on_a_block_outside_its_fields():
    U = Simulations.PhaseField.U
    D = Simulations.PhaseField.D
    simu = coupled_phasefield(Simulations.Term("K", coupling, problemTypes=((D, U),)))

    with pytest.raises(ValueError, match="couples to"):
        simu.Assembly(D)


def test_Simu_Assembly_rejects_a_field_given_twice():
    simu = _elastic_bar()
    pt = simu.problemType

    with pytest.raises(ValueError, match="twice"):
        simu.Assembly((pt, pt))


def test_Simu__Solver_Get_A_b_takes_the_matrices_of_a_term_declaring_no_R_at_the_newton_iterate():
    domain = Domain((0, 0), (1, 1))
    mesh = domain.Mesh_2D()
    simu = Simulations.WeakForms(mesh, laplacian(mesh), isNonLinear=True)
    u = np.arange(mesh.Nn, dtype=float)

    K = simu.Assembly()[0]
    _, b = simu._Solver_Get_A_b(x={simu.problemType: u})

    assert np.abs(b).max() > 0
    assert np.allclose(b, -K @ u)


def test_Simu__Solver_Get_A_b_reads_the_newton_iterate_on_the_field_space():
    domain = Domain((0, 0), (1, 1))
    mesh = domain.Mesh_2D([], ElemType.TRI6)
    meshP1 = mesh._With_FunctionSpace(Simulations.WeakForms.problemType, 1)
    simu = Simulations.WeakForms(meshP1, laplacian(meshP1), isNonLinear=True)
    # the vertices only: fewer DOFs than nodes
    u = np.arange(meshP1._Get_FunctionSpace(simu.problemType).Nn, dtype=float)

    K = simu.Assembly()[0]
    _, b = simu._Solver_Get_A_b(x={simu.problemType: u})

    assert u.size < meshP1.Nn
    assert np.abs(b).max() > 0
    assert np.allclose(b, -K @ u)


def test_Simu__Solver_Get_A_b_reads_a_block_term_on_its_column_field(monkeypatch):
    U = Simulations.PhaseField.U
    D = Simulations.PhaseField.D
    simu = coupled_phasefield(Simulations.Term("K", coupling, problemTypes=((D, U),)))
    mesh = simu.mesh
    x = {U: np.arange(2 * mesh.Nn) / 7.0, D: np.ones(mesh.Nn)}
    monkeypatch.setattr(simu, "_Get_monolithic_problems", lambda: [(U, D)])
    simu.Solver_Set_Nonlinear_Strategy(Newton())

    K, _, _, F = simu.Assembly((U, D))
    _, b = simu._Solver_Get_A_b((U, D), x)

    x_ud = np.concatenate([x[U], x[D]])
    assert np.abs(K[2 * mesh.Nn :, : 2 * mesh.Nn] @ x[U]).max() > 0
    assert np.allclose(b, F - K @ x_ud)


def test_Simu_in_parallel_requires_petsc4py(monkeypatch: pytest.MonkeyPatch):
    _simu = importlib.import_module("EasyFEA.Simulations._simu")
    monkeypatch.setattr(_simu, "MPI_SIZE", 2)
    monkeypatch.setattr(_simu, "_Get_PETSc", lambda: None)

    with pytest.raises(ModuleNotFoundError, match="petsc4py"):
        _thermal()


_SWEEP = """
import sys
import numpy as np
from mpi4py import MPI
from EasyFEA import ElemType, Models, Simulations, SolverType
from EasyFEA.Geoms import Domain

rank = MPI.COMM_WORLD.Get_rank()
domain = Domain((0, 0), (4, 1), 1)
mesh = domain.Mesh_2D([], ElemType.QUAD4, isOrganised=True)
simu = Simulations.Thermal(mesh, Models.Thermal(1, 1))
simu.solver = SolverType.petsc
nodesCold = mesh.Nodes_Conditions(lambda x, y, z: x == 0)
nodesHot = mesh.Nodes_Conditions(lambda x, y, z: x == 4)
simu.add_dirichlet(nodesCold, [0], ["t"])
simu.add_dirichlet(nodesHot, [rank + 1], ["t"])
simu.Solve()
np.save(f"{sys.argv[1]}/rank{rank}.npy", simu.thermal - (rank + 1) * mesh.coord[:, 0] / 4)
"""


def test_Simu_Solve_with_petsc_runs_one_simulation_per_process_under_EASYFEA_MPI_off(
    tmp_path,
):
    pytest.importorskip("petsc4py")
    pytest.importorskip("mpi4py")
    mpirun = shutil.which("mpirun")
    if mpirun is None or MPI_SIZE > 1:
        pytest.skip("needs mpirun, outside of it")
    script = tmp_path / "sweep.py"
    script.write_text(_SWEEP)
    env = {**os.environ, "EASYFEA_MPI": "off"}

    subprocess.run(
        [mpirun, "-n", "2", sys.executable, str(script), str(tmp_path)],
        env=env,
        check=True,
        timeout=120,
    )

    for rank in range(2):
        # its own case, linear along x
        assert np.abs(np.load(tmp_path / f"rank{rank}.npy")).max() < 1e-6


def test_Simu_solver_keeps_its_value_on_an_unknown_one():
    simu = _thermal()

    simu.solver = "unknown"

    assert simu.solver == SolverType.scipy


def test_Simu_Solver_Set_Elliptic_Algorithm_solves_K_u_F():
    simu = _thermal(transient=True)
    simu.Solver_Set_Elliptic_Algorithm()

    simu.Solve()

    expected = _reference.slab_temperature(simu.mesh.coord[:, 0], L, 0, 1)
    assert rel_error(simu.thermal, expected) < 1e-12


def _insulated_heating(alpha: float) -> Simulations.Thermal:
    simu = Simulations.Thermal(_bar(), Models.Thermal(1.0, 3.0))
    simu.rho = 2.0
    simu.solver = SolverType.scipy
    simu.Solver_Set_Parabolic_Algorithm(0.1, alpha)
    simu.add_volumeLoad(simu.mesh.nodes, [12.0], ["t"])
    return simu


def test_Simu_Solver_Set_Parabolic_Algorithm_heats_an_insulated_body_exactly(
    subtests,
):
    """From rest, c·ṫ = r gives t_n = (n - 1 + alpha)·dt·r / (rho c) under the alpha scheme."""
    rate = 12.0 / (2.0 * 3.0)
    for alpha in (0.5, 1.0):
        simu = _insulated_heating(alpha)
        for n in range(1, 4):
            with subtests.test(alpha=alpha, step=n):
                simu.Solve()

                assert rel_error(simu.thermal, (n - 1 + alpha) * 0.1 * rate) < 1e-10
                assert rel_error(simu.thermalDot, rate) < 1e-10


def test_Simu_Solver_Set_Parabolic_Algorithm_rejects_a_non_positive_step():
    with pytest.raises(AssertionError, match="> 0"):
        _thermal().Solver_Set_Parabolic_Algorithm(0.0)


Hyperbolic = TimeSchemes.Hyperbolic
HYPERBOLIC: dict[type[Hyperbolic._Hyperbolic], dict[str, float]] = {
    Hyperbolic.Newmark: {},
    Hyperbolic.Midpoint: {},
    Hyperbolic.HHT: {"alpha": 0.1},
    Hyperbolic.EulerImplicit: {},
    Hyperbolic.EulerExplicit: {},
}
"""Every hyperbolic scheme, with the parameters the tests set it with."""


def test_Simu_Solver_Set_Hyperbolic_Algorithm_keeps_an_equilibrium_at_rest(subtests):
    for scheme, params in HYPERBOLIC.items():
        with subtests.test(scheme=scheme.__name__):
            simu = _elastic_bar()
            static = simu.Solve().copy()

            simu.Solver_Set_Hyperbolic_Algorithm(0.1, scheme, **params)
            simu.Solve()

            assert rel_error(simu.displacement, static) < 1e-10
            assert rel_error(simu.speed, 0.0, scale=UD / 0.1) < 1e-10


DT, G = 0.1, -3.0
EXACT = lambda n: (G * (n * DT) ** 2 / 2, G * n * DT, G)  # noqa: E731
FREE_FALLS = {
    Hyperbolic.Newmark: EXACT,
    Hyperbolic.Midpoint: EXACT,
    Hyperbolic.HHT: EXACT,
    Hyperbolic.EulerImplicit: lambda n: (G * DT**2 * n * (n + 1) / 2, G * n * DT, G),
    Hyperbolic.EulerExplicit: lambda n: (G * DT**2 * n * (n - 1) / 2, G * n * DT, G),
}


def test_Simu_Solver_Set_Hyperbolic_Algorithm_free_fall_follows_the_scheme(subtests):
    """An unsupported body under a uniform body force, from rest with its acceleration: second-order schemes are exact on a quadratic motion, the Euler ones follow their own recurrence."""
    mesh = _bar()
    zeros = np.zeros(mesh.Nn * 2)
    for scheme, exact in FREE_FALLS.items():
        with subtests.test(scheme=scheme.__name__):
            simu = Simulations.Elastic(mesh, Models.Elastic.Isotropic(2, E, v))
            simu.rho = 2.0
            simu.solver = SolverType.scipy
            simu.Solver_Set_Hyperbolic_Algorithm(DT, scheme, **HYPERBOLIC[scheme])
            simu.add_volumeLoad(mesh.nodes, [2.0 * G], ["y"])
            accel0 = np.tile([0, G], mesh.Nn)
            simu._Set_dofsValues(simu.problemType, zeros, zeros, accel0)

            for n in range(1, 4):
                simu.Solve()

                u, speed, accel = exact(n)
                assert rel_error(simu.Result("uy"), u, scale=abs(G) * DT**2) < 1e-10
                assert rel_error(simu.Result("vy"), speed, scale=abs(G) * DT) < 1e-10
                assert rel_error(simu.Result("ay"), accel) < 1e-10


def test_Simu_Solver_Set_Hyperbolic_Algorithm_rejects_what_its_schemes_cannot_do():
    simu = _elastic_bar()
    with pytest.raises(TypeError, match="Hyperbolic"):
        simu.Solver_Set_Hyperbolic_Algorithm(0.1, TimeSchemes.Parabolic)  # type: ignore [arg-type]
    with pytest.raises(AssertionError, match="> 0"):
        simu.Solver_Set_Hyperbolic_Algorithm(0.0)
    with pytest.raises(AssertionError, match="0.333"):
        simu.Solver_Set_Hyperbolic_Algorithm(0.1, Hyperbolic.HHT, alpha=0.5)
    with pytest.raises(AssertionError, match="linear"):
        _hyperelastic(False).Solver_Set_Hyperbolic_Algorithm(
            0.1, Hyperbolic.EulerExplicit
        )


def _states(simu: Simulations._Simu) -> tuple[np.ndarray, ...]:
    """Distinct u_n, v_n, a_n set on `simu`, and a next iterate u_np1."""
    n = simu.mesh.Nn * simu.Get_dof_n()
    u_n, v_n, a_n, u_np1 = np.random.default_rng(0).standard_normal((4, n))
    simu._Set_dofsValues(simu.problemType, u_n, v_n, a_n)
    return u_n, v_n, a_n, u_np1


def test_Simu_Get_u_v_a_is_the_solution_alone_when_static():
    simu = _injected("Thermal")

    u, speed, accel = simu.Get_u_v_a()

    assert np.array_equal(u, simu.thermal) and speed is None and accel is None


def test_Simu_Get_u_v_a_evaluates_the_trial_solution_at_the_scheme_point():
    simu = _hyperelastic(False)
    simu.Solver_Set_Hyperbolic_Algorithm(0.1, Hyperbolic.Midpoint)
    u_n, v_n, a_n, u_np1 = _states(simu)

    u_t, _, _ = simu.Get_u_v_a(x={simu.problemType: u_np1})

    assert rel_error(u_t, (u_n + u_np1) / 2) < 1e-15


def test_Simu_Solver_Set_Nonlinear_Strategy_solves_a_linear_problem():
    linear = _elastic_bar()
    newton = _elastic_bar()

    newton.Solver_Set_Nonlinear_Strategy(Newton())

    assert newton.isNonLinear
    assert rel_error(newton.Solve(), linear.Solve()) < 1e-10


def test_Simu_isNonLinear_per_simulation():
    assert not _elastic_bar().isNonLinear
    assert _hyperelastic(False).isNonLinear


class _RecordingNewton:
    """Newton recording the fields of each problem it solves, and its last x and norms."""

    def __init__(self) -> None:
        self.newton = Newton()
        self.fields: list[tuple[str, ...]] = []
        self.x = np.empty(0)
        self.norms: list[float] = []

    def __call__(
        self, problem: Problem, backend: Backend, x0: np.ndarray
    ) -> tuple[np.ndarray, list[float]]:
        self.fields.append(problem.problemTypes)
        self.x, self.norms = self.newton(problem, backend, x0)
        return self.x, self.norms


def _phasefield_bounded() -> Simulations.PhaseField:
    """Unsplit (u linear given d), solved directly, the damage bounded by `lsq_linear`."""
    simu = _phasefield("Bourdin")
    simu.phaseFieldModel.solver = simu.phaseFieldModel.SolverType.BoundConstrain
    simu.solver = SolverType.scipy
    return simu


def _second_solve(
    simu: Simulations.PhaseField,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """The damage grows from the history the first solve leaves."""
    simu.Solve()
    return simu.Solve()


def test_Simu_Solver_Set_Nonlinear_Strategy_calls_a_custom_strategy():
    simu = _hyperelastic(False)
    strategy = _RecordingNewton()

    simu.Solver_Set_Nonlinear_Strategy(strategy)
    u = simu.Solve()

    record = simu._state.dict_record
    assert strategy.fields == [(simu.problemType,)]
    assert record["newtonIter"] == len(strategy.norms) > 1
    assert record["list_norm_r"] == strategy.norms
    assert np.array_equal(u, strategy.x)


def test_Simu_Solver_Set_Nonlinear_Strategy_on_one_key_leaves_the_other_linear():
    U, D = Simulations.PhaseField.U, Simulations.PhaseField.D
    simu = _phasefield_bounded()
    strategy = _RecordingNewton()

    simu.Solver_Set_Nonlinear_Strategy(strategy, U)
    u, d, _ = _second_solve(simu)

    expected_u, expected_d, _ = _second_solve(_phasefield_bounded())
    assert strategy.fields and set(strategy.fields) == {(U,)}
    assert simu._Solver_Get_Nonlinear_Strategy(D) is None
    assert simu._Solver_Get(D) == SolverType.lsq_linear
    assert d.any()
    assert rel_error(u, expected_u) < 1e-10
    assert rel_error(d, expected_d) < 1e-10


def test_Simu_Solver_Set_Nonlinear_Strategy_None_reverts_to_linear():
    simu = _hyperelastic(False)

    simu.Solver_Set_Nonlinear_Strategy(None)

    assert not simu.isNonLinear
    assert simu._Solver_Get_Nonlinear_Strategy() is None
    with pytest.raises(ValueError, match="needs a nonlinear strategy"):
        simu.Solve()


def test_Simu_Solver_Set_Nonlinear_Strategy_None_on_one_key_keeps_the_other():
    U, D = Simulations.PhaseField.U, Simulations.PhaseField.D
    simu = _phasefield()
    newton = Newton()
    simu.Solver_Set_Nonlinear_Strategy(newton)

    simu.Solver_Set_Nonlinear_Strategy(None, D)

    assert simu._Solver_Get_Nonlinear_Strategy(U) is newton
    assert simu._Solver_Get_Nonlinear_Strategy(D) is None


def test_Simu_Solver_Set_Nonlinear_Strategy_is_unused_once_the_problems_regroup(
    monkeypatch: pytest.MonkeyPatch,
):
    U, D = Simulations.PhaseField.U, Simulations.PhaseField.D
    simu = _phasefield()
    strategy = _RecordingNewton()
    monkeypatch.setattr(simu, "_Get_monolithic_problems", lambda: [(U, D)])

    simu.Solver_Set_Nonlinear_Strategy(strategy)
    monkeypatch.undo()
    simu._Solver_Solve_problemType(U)

    assert not simu.isNonLinear
    assert simu._Solver_Get_Nonlinear_Strategy(U) is None
    assert strategy.fields == []


def test_Simu_Solve_from_a_converged_x0_takes_one_newton_iteration():
    converged = _hyperelastic(False)
    u = converged.Solve()
    simu = _hyperelastic(False)

    simu.Solve(x0={simu.problemType: u})

    assert converged._state.dict_record["newtonIter"] > 1
    assert simu._state.dict_record["newtonIter"] == 1
    assert rel_error(simu.displacement, u) < 1e-12


def test_Simu_Solve_refuses_x0_on_a_linear_problem_before_any_solve():
    U, D = Simulations.PhaseField.U, Simulations.PhaseField.D
    simu = _phasefield()
    strategy = _RecordingNewton()
    simu.Solver_Set_Nonlinear_Strategy(strategy, U)

    # PhaseField.Solve takes no x0: the base Solve, U solved before D
    with pytest.raises(ValueError, match="is linear"):
        Simulations._Simu.Solve(simu, x0={D: np.zeros(simu.mesh.Nn)})

    assert strategy.fields == []
    assert not simu.displacement.any()


def test_Simu_Solve_returns_the_solution(subtests):
    """On `_Simu` and on the subclasses overriding it."""
    for name in ("Elastic", "InElastic"):
        if name not in SIMULATIONS:
            continue
        with subtests.test(simulation=name):
            simu = SIMULATIONS[name]()

            u = simu.Solve()

            assert u.any() and np.array_equal(u, simu.displacement)
    with subtests.test(simulation="PhaseField"):
        simu = _phasefield()

        u, d, converged = simu.Solve()

        assert np.array_equal(u, simu.displacement)
        assert np.array_equal(d, simu.damage)
        assert u.any()
        assert converged


def test_Simu__Set_dofsValues_sets_the_given_fields_only():
    simu = _elastic_bar(dynamic=True)
    u_n, v_n, a_n, _ = _states(simu)

    simu._Set_dofsValues(simu.problemType, 2 * u_n)

    assert np.array_equal(simu.displacement, 2 * u_n)
    assert np.array_equal(simu.speed, v_n) and np.array_equal(simu.accel, a_n)
    with pytest.raises(AssertionError, match="size"):
        simu._Set_dofsValues(simu.problemType, u_n[1:])


def test_Simu__Solver_Solve_problemType_solves_one_problem():
    simu = _phasefield()

    u = simu._Solver_Solve_problemType(simu.U)

    assert np.abs(u).max() > 0 and np.array_equal(u, simu.displacement)
    assert np.all(simu.damage == 0)


def test_Simu_Solve_newton_accepts_a_zero_first_residual(recwarn):
    """An unloaded solve starts at equilibrium: the relative norm must not divide by zero."""
    mesh = _bar()
    simu = Simulations.HyperElastic(mesh, Models.HyperElastic.NeoHookean(2, K=1e3))
    nodes0 = mesh.Nodes_Conditions(lambda x, y, z: x == 0)
    simu.add_dirichlet(nodes0, [0, 0], simu.Get_unknowns())

    u = simu.Solve()
    record = simu._state.dict_record

    assert np.all(u == 0) and record["newtonIter"] == 1
    assert record["list_norm_r"] == [0.0]
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_Simu_Solve_newton_raises_when_it_does_not_converge():
    simu = _hyperelastic(False)
    simu.Solver_Set_Nonlinear_Strategy(
        Newton(absTol=1e-14, relTol=1e-14, incTol=1e-14, maxIter=2)
    )
    simu.Bc_Init()
    _reference.pull_bar(simu, 0.5)

    with pytest.raises(AssertionError, match="Newton did not converge"):
        simu.Solve()


def test_Simu__Solver_Get_A_b_is_the_load_when_static():
    simu = _elastic_bar()
    nodes = simu.mesh.Nodes_Conditions(lambda x, y, z: x == L)
    simu.add_neumann(nodes, [5.0], ["y"])

    _, b = simu._Solver_Get_A_b()

    assert b.shape == (simu.mesh.Nn * 2,)
    assert np.array_equal(b, simu.Bc_vector_Neumann())


INVALID_PETSC = {
    "unknown ksp": (("unknown", "gamg", "petsc"), "kspType"),
    "unknown pc": (("cg", "unknown", "petsc"), "pcType"),
    "unknown solver": (("cg", "gamg", "unknown"), "solverType"),
    "lu iterated": (("cg", "lu", "petsc"), "preonly"),
    "backend without factorization": (("cg", "gamg", "mumps"), "requires"),
}


def test_Simu__Solver_Set_PETSc4Py_Options_rejects_an_invalid_combination(subtests):
    simu = _thermal()
    for name, (options, match) in INVALID_PETSC.items():
        with subtests.test(options=name):
            with pytest.raises(ValueError, match=match):
                simu._Solver_Set_PETSc4Py_Options(*options)


def test_Simu__Solver_Set_PETSc4Py_Options_sets_one_or_every_problem():
    simu = _phasefield()

    simu._Solver_Set_PETSc4Py_Options("gmres", "bjacobi")
    simu._Solver_Set_PETSc4Py_Options("preonly", "lu", problemType="damage")

    assert simu._Solver_Get_PETSc4Py_Options("displacement") == (
        "gmres",
        "bjacobi",
        "petsc",
    )
    assert simu._Solver_Get_PETSc4Py_Options("damage") == ("preonly", "lu", "petsc")


def test_Simu__Solver_Get_PETSc4Py_Options_defaults_per_problem_size():
    assert _thermal()._Solver_Get_PETSc4Py_Options() == ("cg", "gamg", "petsc")
    assert _elastic_bar()._Solver_Get_PETSc4Py_Options()[:2] == ("preonly", "lu")


def test_Simu_Get_dofs_are_every_dof_in_serial():
    simu = _phasefield()

    assert np.array_equal(simu.Get_dofs("displacement"), np.arange(simu.mesh.Nn * 2))
    assert np.array_equal(simu.Get_dofs("damage"), np.arange(simu.mesh.Nn))


# ----------------------------------------------
# Monolithic problems
# ----------------------------------------------


def _direct_solvers() -> list[SolverType]:
    """The solvers a saddle point accepts that this environment has."""
    solvers = [SolverType.scipy]
    if importlib.util.find_spec("pypardiso"):
        solvers.append(SolverType.pypardiso)
    if importlib.util.find_spec("petsc4py"):
        try:
            incompressible_square()._Solver_Set_PETSc4Py_Options(
                "preonly", "lu", "mumps"
            )
            solvers.append(SolverType.petsc)
        except ValueError:  # this PETSc build has no mumps
            pass
    return solvers


def test_Simu__Get_FunctionSpace_is_the_space_of_the_problem_type():
    simu = incompressible_square()
    mesh = simu.mesh

    assert simu._Get_FunctionSpace(PRESSURE) is mesh._Get_FunctionSpace(PRESSURE)
    assert simu._Get_FunctionSpace(PRESSURE).Nn == 9
    assert simu._Get_FunctionSpace().Nn == mesh.Nn == 25


def test_Simu__Solver_Get_lb_ub_puts_the_fields_end_to_end():
    simu = _phasefield()
    simu.phaseFieldModel.solver = Models.PhaseField.SolverType.BoundConstrain

    lb_D, ub_D = simu._Solver_Get_lb_ub(simu.D)
    lb, ub = simu._Solver_Get_lb_ub((simu.U, simu.D))

    assert simu._Solver_Get_lb_ub(simu.U)[0].size == 0
    assert np.array_equal(lb_D, simu.damage)
    assert np.array_equal(ub_D, np.ones(simu.mesh.Nn))
    assert np.array_equal(lb, lb_D) and np.array_equal(ub, ub_D)


def test_Simu_dofFields_are_the_saved_dof_vectors(subtests):
    for name, simu in (
        ("Elastic", _elastic_bar()),
        ("Thermal", _thermal()),
        ("PhaseField", _phasefield()),
        ("u/p", incompressible_square()),
    ):
        with subtests.test(name):
            simu.Save_Iter()
            results = simu.Get_results()

            for problemType, names in simu.dofFields.items():
                saved = [key for key in names if key in results]
                assert saved
                Ndof = simu.mesh._Get_FunctionSpace(problemType).Nn
                Ndof *= simu.Get_dof_n(problemType)
                for key in saved:
                    assert results[key].size == Ndof


def test_Simu__Get_monolithic_problems_is_one_per_problem_type(subtests):
    for name, simu in (("Elastic", _elastic_bar()), ("PhaseField", _phasefield())):
        with subtests.test(name):
            expected = [(problemType,) for problemType in simu.problemTypes]
            assert simu._Get_monolithic_problems() == expected


def test_Simu__Get_monolithic_problemTypes_holds_the_problem_type():
    simu = incompressible_square()
    U = simu.problemType

    assert simu._Get_monolithic_problemTypes() == (U, PRESSURE)
    assert simu._Get_monolithic_problemTypes(PRESSURE) == (U, PRESSURE)
    assert _phasefield()._Get_monolithic_problemTypes("damage") == ("damage",)
    with pytest.raises(ValueError, match="not a problem"):
        simu._Get_monolithic_problemTypes((PRESSURE, U))


def test_Simu_loads_settings_saved_keyed_by_a_problem_type():
    simu = _phasefield()
    simu._Solver_Set(SolverType.scipy, simu.D)
    simu.Solver_Set_Nonlinear_Strategy(Newton(), simu.U)
    simu._Solver_Set_PETSc4Py_Options("preonly", "lu", problemType=simu.D)
    state = simu.__getstate__()
    # the shape of a file saved before the problem keys were tuples
    for name in (
        "_Simu__dict_solver",
        "_Simu__dict_strategy",
        "_Simu__dict_solver_petsc4py_options",
    ):
        state[name] = {key[0]: value for key, value in state[name].items()}

    loaded = type(simu).__new__(type(simu))
    loaded.__setstate__(state)

    assert loaded._Solver_Get(simu.D) == SolverType.scipy
    assert loaded._Solver_Get_Nonlinear_Strategy(simu.U) is not None
    assert loaded._Solver_Get_Nonlinear_Strategy(simu.D) is None
    assert loaded._Solver_Get_PETSc4Py_Options(simu.D)[:2] == ("preonly", "lu")


def test_Simu_pickles_without_its_computed_values():
    simu = _elastic_bar()
    K = simu.Assembly()[0].toarray()
    assert cached_computed_values(simu)

    loaded = pickle.loads(pickle.dumps(simu))

    assert CACH_NAME not in loaded.__dict__
    assert cached_computed_values(simu)
    np.testing.assert_allclose(loaded.Assembly()[0].toarray(), K)


def test_Simu_Solve_runs_one_newton_over_coupled_fields(subtests):
    # plane-strain incompressible stretch λ: u = ((λ−1)x, (1/λ−1)y); S = 2K(I − I1/3 C⁻¹) − pC⁻¹, S_yy = 0 at the free top
    stretch = 1.1
    I1 = stretch**2 + stretch**-2 + 1
    for solver in _direct_solvers():
        with subtests.test(str(solver)):
            simu = incompressible_square()
            simu.solver = solver
            stretch_square(simu, stretch)

            u = simu.Solve()

            coord = simu.mesh.coord
            p = simu._Get_u_n(PRESSURE)
            expected = np.column_stack(
                [(stretch - 1) * coord[:, 0], (1 / stretch - 1) * coord[:, 1]]
            )
            assert np.array_equal(u, simu.displacement)
            assert np.abs(u - expected.ravel()).max() < 1e-12
            assert np.abs(p - 2 * (stretch**-2 - I1 / 3)).max() < 1e-12
            assert simu.Assembly()[0].shape == (u.size + p.size,) * 2


def test_Simu_Solve_pins_a_field_left_free_up_to_a_constant(subtests):
    # clamped boundary under the weight −g: u = 0, ∇p = f ⇒ p = g(1/2 − y) at zero mean
    g = 2.0
    for solver in _direct_solvers():
        with subtests.test(str(solver)):
            simu = incompressible_square()
            simu.solver = solver
            mesh = simu.mesh
            nodesBoundary = mesh.Nodes_Conditions(
                lambda x, y, z: (x == 0) | (x == 1) | (y == 0) | (y == 1)
            )
            nodesAll = mesh.Nodes_Conditions(lambda x, y, z: x >= 0)
            simu.add_dirichlet(nodesBoundary, [0, 0], ["x", "y"])
            simu.add_volumeLoad(nodesAll, [-g], ["y"])

            u = simu.Solve()

            space = mesh._Get_FunctionSpace(PRESSURE)
            y = space.coord[owned_nodes(space), 1]
            assert np.abs(u).max() < 1e-12
            assert np.abs(simu._Get_u_n(PRESSURE) - g * (0.5 - y)).max() < 1e-12


def test_Simu_Solve_of_a_saddle_point_rejects_an_iterative_solver(subtests):
    iterative = [SolverType.cg, SolverType.bicg, SolverType.gmres, SolverType.lgmres]
    for solver in iterative:
        with subtests.test(str(solver)):
            simu = incompressible_square()
            simu.solver = solver
            stretch_square(simu, 1.1)
            with pytest.raises(ValueError, match="saddle point"):
                simu.Solve()

    if importlib.util.find_spec("petsc4py"):
        with subtests.test("petsc cg"):
            simu = incompressible_square()
            simu.solver = SolverType.petsc
            simu._Solver_Set_PETSc4Py_Options("cg", "gamg")
            stretch_square(simu, 1.1)
            with pytest.raises(ValueError, match="saddle point"):
                simu.Solve()


def test_Simu_Solve_of_coupled_fields_requires_the_elliptic_algorithm():
    simu = incompressible_square()
    stretch_square(simu, 1.1)
    simu.Solver_Set_Hyperbolic_Algorithm(0.1)

    with pytest.raises(NotImplementedError, match="elliptic"):
        simu.Solve()


def test_Simu_Solve_of_coupled_fields_rejects_lagrange_conditions():
    simu = incompressible_square()
    stretch_square(simu, 1.1)
    nodesTied = simu.mesh.Nodes_Conditions(lambda x, y, z: (y == 1) & (x != 0.5))
    simu._Bc_Add_Lagrange(_tie(simu, nodesTied[:2], "y"))

    with pytest.raises(NotImplementedError, match="Lagrange"):
        simu.Solve()


# ----------------------------------------------
# Boundary conditions
# ----------------------------------------------


ELASTIC = Simulations.Elastic.problemType


def _elastic_box(elemType: ElemType, order: int | None = None) -> Simulations.Elastic:
    """Elastic unit box of 2 × 2 × 2 cells, P`order` u if given."""
    mesh = element_mesh(3, elemType, layers=2)
    if order is not None:
        mesh = mesh._With_FunctionSpace(ELASTIC, order)
    return Simulations.Elastic(mesh, Models.Elastic.Isotropic(3))


def _load_vector(simu: Simulations._Simu) -> np.ndarray:
    """The Neumann conditions as one vector over the DOFs."""
    return np.bincount(
        simu.Bc_dofs_Neumann(simu.problemType),
        simu.Bc_values_Neumann(simu.problemType),
        minlength=simu.displacement.size,
    )


def test_Simu_loads_integrate_with_the_space_of_the_field(subtests):
    # P2 on TETRA4 is the straight TETRA10: same load vector, whatever the load
    def isRight(x, y, z):
        return x == 1

    def isAll(x, y, z):
        return x >= 0

    def isEdge(x, y, z):
        return (x == 1) & (y == 1)

    cases = {
        "volume": (
            isAll,
            lambda s, n: s.add_volumeLoad(n, [lambda x, y, z: 1 + x * y], ["z"]),
        ),
        "surface": (isRight, lambda s, n: s.add_surfLoad(n, [2.0], ["y"])),
        "surface function": (
            isRight,
            lambda s, n: s.add_surfLoad(n, [lambda x, y, z: y * z], ["y"]),
        ),
        "line": (isEdge, lambda s, n: s.add_lineLoad(n, [3.0], ["x"])),
        "pressure": (isRight, lambda s, n: s.add_pressureLoad(n, 0.5)),
    }
    for name, (select, load) in cases.items():
        with subtests.test(name):
            simu = _elastic_box(ElemType.TETRA4, 2)
            iso = _elastic_box(ElemType.TETRA10)
            load(simu, simu.mesh.Nodes_Conditions(select))
            load(iso, iso.mesh.Nodes_Conditions(select))

            F, F_iso = _load_vector(simu), _load_vector(iso)[dofs_of_iso(simu, iso)]

            assert np.abs(F_iso).max() > 0
            assert rel_error(F, F_iso) < 1e-12


def test_Simu_a_node_wise_load_is_interpolated_onto_the_points_of_the_space():
    def isRight(x, y, z):
        return x == 1

    simu = _elastic_box(ElemType.TETRA4, 2)
    iso = _elastic_box(ElemType.TETRA10)
    nodes = simu.mesh.Nodes_Conditions(isRight)
    nodesIso = iso.mesh.Nodes_Conditions(isRight)

    # linear in y: the mid-edge values on TETRA10's nodes are the means of its vertices'
    simu.add_surfLoad(nodes, [1 + simu.mesh.coord[nodes, 1]], ["y"])
    iso.add_surfLoad(nodesIso, [1 + iso.mesh.coord[nodesIso, 1]], ["y"])

    F, F_iso = _load_vector(simu), _load_vector(iso)[dofs_of_iso(simu, iso)]
    assert rel_error(F, F_iso) < 1e-12


def test_Simu_a_uniform_load_on_P2_triangles_sits_on_the_mid_edge_points():
    simu = _elastic_box(ElemType.TETRA4, 2)
    nodesRight = simu.mesh.Nodes_Conditions(lambda x, y, z: x == 1)

    simu.add_surfLoad(nodesRight, [2.0], ["y"])

    F = _load_vector(simu).reshape(-1, 3)
    Nn = simu.mesh.Nn
    assert np.abs(F[nodesRight, 1]).max() < 1e-14
    assert F[Nn:, 1].sum() == pytest.approx(2.0)


def test_Simu_load_on_a_rank_holding_no_element_of_the_selection_adds_nothing(
    monkeypatch,
):
    simu = _elastic_box(ElemType.TETRA4, 2)
    groupElem = simu.mesh.Get_list_groupElem(2)[0]
    # one vertex: selected on this rank, no complete face over it
    nodes = groupElem.connect[0, :1]
    _simu = importlib.import_module("EasyFEA.Simulations._simu")
    monkeypatch.setattr(_simu, "MPI_SIZE", 2)

    simu.add_surfLoad(nodes, [2.0], ["y"])

    assert simu.Bc_dofs_Neumann(simu.problemType).size == 0


def test_Simu_loads_of_P1_on_a_straight_TETRA10_are_the_TETRA4():
    def isRight(x, y, z):
        return x == 1

    simu = _elastic_box(ElemType.TETRA10, 1)
    iso = _elastic_box(ElemType.TETRA4)
    nodesRight = simu.mesh.Nodes_Conditions(isRight)
    nodesRightIso = iso.mesh.Nodes_Conditions(isRight)
    simu.add_surfLoad(nodesRight, [2.0], ["y"])
    iso.add_surfLoad(nodesRightIso, [2.0], ["y"])

    F, F_iso = _load_vector(simu), _load_vector(iso)[dofs_of_iso(simu, iso)]
    assert rel_error(F, F_iso) < 1e-12


def _tie(simu: Simulations._Simu, nodes: np.ndarray, unknown: str) -> LagrangeCondition:
    """u(nodes[0]) - u(nodes[1]) = 0."""
    dofs = simu.Bc_dofs_nodes(nodes, [unknown])
    return LagrangeCondition(
        simu.problemType,
        nodes,
        dofs,
        [unknown],
        np.array([0.0]),
        np.array([1.0, -1.0]),
        "tied",
    )


def _slab_corners(simu: Simulations._Simu) -> np.ndarray:
    """A bottom node at x = L/4 and a top one at x = 3L/4."""
    mesh = simu.mesh
    nodeA = mesh.Nodes_Point((L / 4, 0))
    nodeB = mesh.Nodes_Point((3 * L / 4, H))
    return np.concatenate([nodeA, nodeB])


def test_Simu__Bc_Add_Lagrange_ties_two_temperatures():
    simu = _thermal()
    nodes = _slab_corners(simu)
    simu.Assembly()

    simu._Bc_Add_Lagrange(_tie(simu, nodes, "t"))
    simu.Solve()

    assert simu.needUpdate is False
    assert rel_error(simu.thermal[nodes[0]], simu.thermal[nodes[1]]) < 1e-12
    assert 0.25 < simu.thermal[nodes[0]] < 0.75


def test_Simu__Bc_Add_Lagrange_takes_coefs_as_a_row():
    simu = _thermal()
    nodes = _slab_corners(simu)
    dofs = simu.Bc_dofs_nodes(nodes, ["t"])
    simu._Bc_Add_Lagrange(
        LagrangeCondition(simu.problemType, nodes, dofs, ["t"], [0.0], [[1.0, -1.0]])
    )

    simu.Solve()

    assert rel_error(simu.thermal[nodes[0]], simu.thermal[nodes[1]]) < 1e-12


def test_Simu__Bc_Lagrange_dim_counts_the_multipliers():
    simu = _thermal()
    assert simu._Bc_Lagrange_dim() == 0

    simu._Bc_Add_Lagrange(_tie(simu, _slab_corners(simu), "t"))

    assert simu._Bc_Lagrange_dim() == 1


def test_Simu_Solve_with_petsc_follows_a_changed_set_of_known_dofs():
    pytest.importorskip("petsc4py")

    def hot_corner(simu: Simulations.Thermal) -> None:
        mesh = simu.mesh
        nodesCold = mesh.Nodes_Conditions(lambda x, y, z: x == 0)
        nodesHot = mesh.Nodes_Conditions(lambda x, y, z: (x == L) & (y == 0))
        simu.add_dirichlet(nodesCold, [0], ["t"])
        simu.add_dirichlet(nodesHot, [1], ["t"])

    simu = _thermal()
    simu.solver = SolverType.petsc
    simu.Solve()
    fresh = Simulations.Thermal(_bar(), Models.Thermal(1, 1))
    fresh.solver = SolverType.petsc
    hot_corner(fresh)
    fresh.Solve()

    simu.Bc_Init()
    hot_corner(simu)
    simu.Solve()

    np.testing.assert_array_equal(simu.thermal, fresh.thermal)


def test_Simu_Solve_with_petsc_follows_a_changed_stiffness():
    pytest.importorskip("petsc4py")

    def heated(k: float) -> Simulations.Thermal:
        mesh = _bar()
        simu = Simulations.Thermal(mesh, Models.Thermal(k, 1))
        simu.solver = SolverType.petsc
        simu._Solver_Set_PETSc4Py_Options("preonly", "lu", "petsc")
        nodesCold = mesh.Nodes_Conditions(lambda x, y, z: x == 0)
        nodesHeated = mesh.Nodes_Conditions(lambda x, y, z: x == L)
        simu.add_dirichlet(nodesCold, [0], ["t"])
        simu.add_neumann(nodesHeated, [1], ["t"])
        return simu

    simu = heated(1.0)
    simu.Solve()
    fresh = heated(2.0)
    fresh.Solve()

    simu.thermalModel.k = 2.0
    simu.Solve()

    np.testing.assert_array_equal(simu.thermal, fresh.thermal)


def test_Simu_Bc_Init_clears_every_condition():
    simu = _beam(2)
    nodesTip = simu.mesh.Nodes_Point((10, 0))
    simu.add_connection(nodesTip, ["x"], "held")

    simu.Bc_Init()

    assert simu.Bc_Dirichlet == simu.Bc_Neuman == simu.Bc_Lagrange == []
    assert simu.Bc_Display == []


def test_Simu_Bc_Dirichlet_is_a_copy_of_the_conditions():
    simu = _thermal()

    simu.Bc_Dirichlet.clear()

    assert [bc.description for bc in simu.Bc_Dirichlet] == ["Dirichlet "] * 2


def test_Simu_Bc_Neuman_is_a_copy_of_the_conditions():
    simu = _beam(2)

    simu.Bc_Neuman.clear()

    assert len(simu.Bc_Neuman) == 1


def test_Simu_Bc_Lagrange_is_a_copy_of_the_conditions():
    simu = _thermal()
    simu._Bc_Add_Lagrange(_tie(simu, _slab_corners(simu), "t"))

    simu.Bc_Lagrange.clear()

    assert [bc.description for bc in simu.Bc_Lagrange] == ["tied"]


def test_Simu_Bc_Display_is_a_copy_of_the_conditions():
    simu = _thermal()
    simu._Bc_Add_Display(simu.mesh.nodes[:2], ["t"], "shown")

    simu.Bc_Display.clear()

    assert [bc.description for bc in simu.Bc_Display] == ["shown"]


def test_Simu__Bc_Add_Display_marks_the_nodes():
    simu = _elastic_bar()
    nodes = simu.mesh.nodes[:2]

    simu._Bc_Add_Display(nodes, ["y"], "shown")

    bc = simu.Bc_Display[0]
    assert np.array_equal(bc.dofs, simu.Bc_dofs_nodes(nodes, ["y"]))


def test_Simu_Bc_vector_Dirichlet_spreads_the_values_over_the_dofs():
    simu = _thermal()

    vector = simu.Bc_vector_Dirichlet()

    nodesHot = simu.mesh.Nodes_Conditions(lambda x, y, z: x == L)
    assert vector.shape == (simu.mesh.Nn,)
    assert vector.sum() == nodesHot.size and np.all(vector[nodesHot] == 1)


def test_Simu_Bc_vector_Neumann_spreads_the_loads_over_the_dofs():
    simu = _beam(2)

    vector = simu.Bc_vector_Neumann()

    assert vector.shape == (simu.mesh.Nn * 3,) and vector.sum() == -2


def test_Simu_Bc_dofs_Dirichlet_are_the_constrained_dofs():
    simu = _thermal()

    dofs = simu.Bc_dofs_Dirichlet()

    nodes = simu.mesh.Nodes_Conditions(lambda x, y, z: (x == 0) | (x == L))
    assert np.array_equal(np.sort(dofs), np.sort(nodes))


def test_Simu_Bc_values_Dirichlet_follow_their_dofs():
    simu = _thermal()

    values = simu.Bc_values_Dirichlet()

    x = simu.mesh.coord[simu.Bc_dofs_Dirichlet(), 0]
    assert np.array_equal(values, x / L)


def test_Simu_Bc_dofs_Neumann_are_the_loaded_dofs():
    simu = _beam(2)

    dofs = simu.Bc_dofs_Neumann()

    nodesTip = simu.mesh.Nodes_Point((10, 0))
    assert np.array_equal(dofs, simu.Bc_dofs_nodes(nodesTip, ["x", "y"]))


def test_Simu_Bc_values_Neumann_follow_their_dofs():
    assert np.array_equal(_beam(2).Bc_values_Neumann(), [-1.0, -1.0])


def test_Simu_Bc_dofs_known_unknown_partition_the_dofs():
    simu = _elastic_bar()

    known, unknown = simu.Bc_dofs_known_unknown(simu.problemType)

    assert np.array_equal(known, np.unique(simu.Bc_dofs_Dirichlet()))
    assert np.array_equal(np.sort(np.concatenate([known, unknown])), simu.Get_dofs())


def test_Simu_Bc_dofs_nodes_numbers_node_by_node():
    simu = _beam(2)

    dofs = simu.Bc_dofs_nodes(np.array([2, 5]), ["y", "rz"])

    assert np.array_equal(dofs, [2 * 3 + 1, 2 * 3 + 2, 5 * 3 + 1, 5 * 3 + 2])
    assert simu.Bc_dofs_nodes(np.array([], dtype=int), ["y"]).size == 0


THICKNESS = 3.0
"""of the plane `_box_simu`"""


def _depth(simu: Simulations._Simu) -> float:
    """Out-of-plane length of a `_box_simu`."""
    return THICKNESS if simu.dim == 2 else B


def _box_simu(elemType: ElemType) -> Simulations.Elastic:
    domain = Domain((0, 0), (L, H), H)
    if elemType in ElemType.Get_2D():
        mesh = domain.Mesh_2D([], elemType)
    else:
        mesh = domain.Mesh_Extrude([], [0, 0, B], [2], elemType)
    material = Models.Elastic.Isotropic(mesh.dim, E, v, thickness=THICKNESS)
    simu = Simulations.Elastic(mesh, material)
    simu.solver = SolverType.scipy
    return simu


def _end_face(simu: Simulations._Simu) -> np.ndarray:
    return simu.mesh.Nodes_Conditions(lambda x, y, z: x == L)


def _total(simu: Simulations._Simu, unknown: str) -> float:
    """Sum of the Neumann loads on `unknown`."""
    index = simu.Get_unknowns().index(unknown)
    return float(simu.Bc_vector_Neumann()[index :: simu.Get_dof_n()].sum())


DIRICHLET_VALUES = {
    "constant": 2.0,
    "function": lambda x, y, z: 1 + x + 2 * y,
}


def test_Simu_add_dirichlet_imposes_the_value_exactly(subtests):
    for elemType in ElemType.Get_2D() + ElemType.Get_3D():
        simu = _box_simu(elemType)
        nodes = _end_face(simu)
        dofs = simu.Bc_dofs_nodes(nodes, ["x"])
        coord = simu.mesh.coord[nodes]
        for name, value in DIRICHLET_VALUES.items():
            with subtests.test(elemType=str(elemType), value=name):
                simu.Bc_Init()

                simu.add_dirichlet(
                    nodes, [value, 0, 0][: simu.dim], simu.Get_unknowns()
                )

                expected = value(*coord.T) if callable(value) else value
                imposed = simu.Bc_vector_Dirichlet()[dofs]
                assert np.array_equal(imposed, np.broadcast_to(expected, nodes.shape))


def test_Simu_add_dirichlet_takes_one_value_per_node():
    simu = _thermal()
    nodes = _end_face(simu)
    values = np.linspace(1, 2, nodes.size)

    simu.Bc_Init()
    simu.add_dirichlet(nodes, [values], ["t"])

    assert np.array_equal(simu.Bc_values_Dirichlet(), values)


def test_Simu_add_dirichlet_ignores_empty_nodes_and_rejects_mismatched_values():
    simu = _elastic_bar()
    simu.Bc_Init()

    simu.add_dirichlet(np.array([], dtype=int), [0], ["x"])
    assert simu.Bc_Dirichlet == []
    with pytest.raises(AssertionError, match="len"):
        simu.add_dirichlet(_end_face(simu), [0, 0], ["x"])
    with pytest.raises(AssertionError, match="problem"):
        simu.add_dirichlet(_end_face(simu), [0], ["x"], problemType="thermal")


def test_Simu_add_neumann_shares_the_force_between_the_nodes(subtests):
    for elemType in ElemType.Get_2D() + ElemType.Get_3D():
        with subtests.test(elemType=str(elemType)):
            simu = _box_simu(elemType)
            nodes = _end_face(simu)

            simu.add_neumann(nodes, [-7.0], ["y"])

            assert rel_error(_total(simu, "y"), -7.0) < 1e-12
            assert rel_error(simu.Bc_values_Neumann(), -7.0 / nodes.size) < 1e-12


LINE_LOADS = {
    "constant": (5.0, 5.0 * H),
    "function": (lambda x, y, z: 3 * y, 3 * H**2 / 2),
}


def test_Simu_add_lineLoad_sums_to_the_load_times_the_length(subtests):
    """On the edges of a 2D mesh."""
    for elemType in ElemType.Get_2D():
        simu = _box_simu(elemType)
        nodes = _end_face(simu)
        for name, (value, total) in LINE_LOADS.items():
            with subtests.test(elemType=str(elemType), value=name):
                simu.Bc_Init()

                simu.add_lineLoad(nodes, [value], ["y"])

                assert rel_error(_total(simu, "y"), total) < 1e-12


def test_Simu_add_lineLoad_interpolates_nodal_values():
    """y at the nodes, integrated along the edge: H²/2."""
    simu = _box_simu(ElemType.QUAD8)
    nodes = _end_face(simu)

    simu.add_lineLoad(nodes, [simu.mesh.coord[nodes, 1]], ["y"])

    assert rel_error(_total(simu, "y"), H**2 / 2) < 1e-12


def test_Simu_add_surfLoad_sums_to_the_pressure_times_the_area(subtests):
    for elemType in ElemType.Get_2D() + ElemType.Get_3D():
        with subtests.test(elemType=str(elemType)):
            simu = _box_simu(elemType)
            nodes = _end_face(simu)
            area = H * _depth(simu)

            simu.add_surfLoad(nodes, [4.0], ["x"])

            assert rel_error(_total(simu, "x"), 4.0 * area) < 1e-12


def test_Simu_add_pressureLoad_sums_to_the_pressure_times_the_area_along_the_normal(
    subtests,
):
    for elemType in ElemType.Get_2D() + ElemType.Get_3D():
        with subtests.test(elemType=str(elemType)):
            simu = _box_simu(elemType)
            nodes = _end_face(simu)
            area = H * _depth(simu)

            simu.add_pressureLoad(nodes, 4.0)

            assert rel_error(abs(_total(simu, "x")), 4.0 * area) < 1e-12
            assert abs(_total(simu, "y")) < 1e-12 * area


@pytest.mark.xfail(
    strict=True,
    reason="pressure follows the boundary elements' own normals: inward on a counterclockwise 2D contour, outward on 3D faces",
)
def test_Simu_add_pressureLoad_pushes_the_same_way_in_2d_and_3d():
    plate = _box_simu(ElemType.QUAD4)
    block = _box_simu(ElemType.HEXA8)

    for simu in (plate, block):
        simu.add_pressureLoad(_end_face(simu), 1.0)

    assert np.sign(_total(plate, "x")) == np.sign(_total(block, "x"))


def test_Simu_add_pressureLoad_ignores_a_zero_pressure_and_a_1d_simulation():
    simu = _elastic_bar()
    simu.add_pressureLoad(_end_face(simu), 0.0)
    beam = _beam(1)
    beam.Bc_Init()
    beam.add_pressureLoad(beam.mesh.nodes, 1.0)

    assert simu.Bc_Neuman == beam.Bc_Neuman == []


def test_Simu_add_volumeLoad_sums_to_the_force_times_the_volume(subtests):
    for elemType in ElemType.Get_2D() + ElemType.Get_3D():
        with subtests.test(elemType=str(elemType)):
            simu = _box_simu(elemType)
            volume = L * H * _depth(simu)

            simu.add_volumeLoad(simu.mesh.nodes, [-2.0], ["y"])

            assert rel_error(_total(simu, "y"), -2.0 * volume) < 1e-12


def test_Simu__Bc_Add_Neumann_adds_the_given_dofs_and_values():
    simu = _elastic_bar()
    nodes = np.array([3, 4])
    dofs = simu.Bc_dofs_nodes(nodes, ["y"])

    simu._Bc_Add_Neumann(simu.problemType, nodes, np.array([1.0, 2.0]), dofs, ["y"])

    assert np.array_equal(simu.Bc_dofs_Neumann(), dofs)
    assert np.array_equal(simu.Bc_values_Neumann(), [1.0, 2.0])


def test_Simu__Bc_Add_Dirichlet_adds_the_given_dofs_and_values():
    simu = _thermal()
    simu.Bc_Init()
    nodes = np.array([3, 4])

    simu._Bc_Add_Dirichlet(simu.problemType, nodes, np.array([1.0, 2.0]), nodes, ["t"])

    assert np.array_equal(simu.Bc_dofs_Dirichlet(), nodes)
    assert np.array_equal(simu.Bc_values_Dirichlet(), [1.0, 2.0])


# ----------------------------------------------
# Results
# ----------------------------------------------


def test_Simu__Results_Check_Available():
    simu = _thermal()

    assert simu._Results_Check_Available("thermal")
    assert not simu._Results_Check_Available("Svm")


def test_Simu_Results_Set_Iteration_Summary_prints_it(capsys):
    _thermal().Results_Set_Iteration_Summary("step 1")

    assert "step 1" in capsys.readouterr().out


def test_Simu_Results_Get_Iteration_Summary_is_empty_by_default():
    assert _thermal().Results_Get_Iteration_Summary() == ""


def test_Simu_Results_Get_Iteration_Summary_of_PhaseField_reports_the_step(capsys):
    simu = _solved_phasefield()

    simu.Results_Set_Iteration_Summary(0, 1.0, "mm", percentage=0.5)

    summary = simu.Results_Get_Iteration_Summary()
    assert "convOption = 2" in summary and "1: 1.000mm" in summary
    assert "1: 1.000mm" in capsys.readouterr().out


def test_Simu_Results_Set_Bc_Summary_is_kept_by_PhaseField():
    simu = _phasefield()

    simu.Results_Set_Bc_Summary("pulled")

    assert simu.Results_Get_Bc_Summary() == "pulled"


def test_Simu_Results_Get_Bc_Summary_is_empty_by_default():
    simu = _thermal()
    simu.Results_Set_Bc_Summary()

    assert simu.Results_Get_Bc_Summary() == ""


def _bar_quad4() -> Simulations.Elastic:
    domain = Domain((0, 0), (L, H), H / 2)
    mesh = domain.Mesh_2D([], ElemType.QUAD4, isOrganised=True)
    return _elastic_bar(mesh=mesh)


def _hexa27() -> Simulations.Elastic:
    """One HEXA27: 27 nodes, one element, so that every node size is an element one."""
    domain = Domain((0, 0), (1, 1), 1)
    mesh = domain.Mesh_Extrude(
        [],
        [0, 0, 1],
        [1],
        ElemType.HEXA27,
        isOrganised=True,
    )
    return Simulations.Elastic(mesh, Models.Elastic.Isotropic(3, E, v))


def test_Simu_Results_Reshape_values_n_averages_node_values_over_each_element():
    simu = _bar_quad4()
    mesh = simu.mesh

    x_e = simu.Results_Reshape_values_n(mesh.coord[:, 0], False)
    assert rel_error(x_e, mesh.coord[mesh.connect, 0].mean(1)) < 1e-15
    assert simu.Results_Reshape_values_n(np.ones(mesh.Nn * 2), False).shape == (
        mesh.Ne * 2,
    )
    assert simu.Results_Reshape_values_n(np.ones((mesh.Nn, 2)), True).shape == (
        mesh.Nn,
        2,
    )
    with pytest.raises(ValueError, match="nodes"):
        simu.Results_Reshape_values_n(np.ones(mesh.Nn + 1), False)


def test_Simu_Results_Reshape_values_n_reads_node_values_when_sizes_coincide():
    simu = _hexa27()

    values_e = simu.Results_Reshape_values_n(simu.mesh.coord[:, 0], False)

    np.testing.assert_allclose(values_e, [0.5])


def test_Simu_Results_Reshape_values_e_averages_element_values_at_nodes():
    simu = _bar_quad4()
    mesh = simu.mesh

    values_n = simu.Results_Reshape_values_e(np.full(mesh.Ne, 5.0), True)
    assert rel_error(values_n, 5.0) < 1e-15
    assert simu.Results_Reshape_values_e(np.ones((mesh.Ne, 2)), True).shape == (
        mesh.Nn,
        2,
    )
    assert simu.Results_Reshape_values_e(np.ones(mesh.Ne * 2), False).shape == (
        mesh.Ne * 2,
    )
    with pytest.raises(ValueError, match="elements"):
        simu.Results_Reshape_values_e(np.ones(mesh.Ne + 1), True)


def test_Simu_Results_Reshape_values_e_reads_element_values_when_sizes_coincide():
    simu = _hexa27()

    values_n = simu.Results_Reshape_values_e(np.ones((1, 27)), True)

    np.testing.assert_allclose(values_n, np.ones((simu.mesh.Nn, 27)))


# ----------------------------------------------
# Save, Load_Simu
# ----------------------------------------------


def test_Simu_Save_writes_the_simulation_its_meshes_and_a_summary(tmp_path):
    simu = _injected("Elastic")
    simu.Save_Iter()
    folder = str(tmp_path)

    path = simu.Save(folder, additionalInfos="pulled bar")

    assert path == os.path.join(folder, "simulation.pickle")
    assert os.path.isdir(os.path.join(folder, "Meshes"))
    with open(os.path.join(folder, "summary.txt"), encoding="utf8") as file:
        summary = file.read()
    assert "version" in summary and "pulled bar" in summary


def test_Load_Simu_restores_the_saved_results(tmp_path):
    simu = _injected("Elastic")
    simu.Save_Iter()
    simu.mesh = _bar()
    simu.Save_Iter()
    simu.Save(str(tmp_path), "bar")

    loaded = Simulations.Load_Simu(str(tmp_path), "bar")

    assert loaded.Niter == 2 and loaded.Nmesh == 2
    loaded.Set_Iter(0)
    assert rel_error(loaded.displacement, simu.Get_results(0)["displacement"]) < 1e-15


def test_Load_Simu_rejects_a_missing_simulation(tmp_path):
    with pytest.raises(AssertionError, match="cannot be found"):
        Simulations.Load_Simu(str(tmp_path))


def test_Simu_add_pressureLoad_on_a_selection_of_the_space_is_on_the_geometry():
    simu = _elastic_box(ElemType.TETRA4, 2)
    nodes = simu.mesh.Nodes_Conditions(lambda x, y, z: x == 1)
    nodesSpace = simu.mesh.Nodes_Conditions(lambda x, y, z: x == 1, problemType=ELASTIC)
    assert nodesSpace.size > nodes.size

    simu.add_pressureLoad(nodes, 2.0)
    F = _load_vector(simu)
    simu.Bc_Init()
    simu.add_pressureLoad(nodesSpace, 2.0)

    assert np.abs(_load_vector(simu) - F).max() < 1e-14


def test_Simu_add_dirichlet_skips_the_nodes_another_field_s_space_adds():
    domain = Domain((0, 0), (1, 1), 0.5)
    mesh = domain.Mesh_2D([], ElemType.TRI3)
    nodesGeometry = mesh.Nodes_Tags("L0")
    mesh = mesh._With_FunctionSpace(ELASTIC, 2)
    nodes = mesh.Nodes_Tags("L0", problemType=ELASTIC)
    assert nodes.size > nodesGeometry.size

    simu = Simulations.Thermal(mesh, Models.Thermal(k=1.0, c=0.0))
    simu.add_dirichlet(nodes, [1.0], ["t"])

    held = simu.Bc_Dirichlet[0].nodes
    assert np.array_equal(np.sort(held), np.sort(nodesGeometry))


# ----------------------------------------------
# Over the ranks, `make test-mpi`
# ----------------------------------------------

_memory_or_folder = pytest.mark.parametrize(
    "inFolder", [False, True], ids=["memory", "folder"]
)


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
@pytest.mark.parametrize("case", _ranks.CASES)
def test_Simu_Solve_over_the_ranks_matches_the_serial_solve(case):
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


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
@pytest.mark.parametrize("case", _ranks.CASES)
def test_Simu__Gather_gives_rank_0_the_serial_results(case):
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


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
def test_Simu__Gather_twice_leaves_every_rank_as_the_first_did():
    simu = _ranks.elastic()
    simu._Gather()
    displacement = simu.displacement.copy()

    simu._Gather()

    assert simu.mesh.isPartitioned == (simu.mesh.comm is not None)
    np.testing.assert_array_equal(simu.displacement, displacement)


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
def test_Simu__Gather_refuses_a_parameter_per_node():
    simu = _ranks.elastic()
    simu.rho = np.ones(simu.mesh.Nn)

    with pytest.raises(NotImplementedError, match="rho"):
        simu._Gather()


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
@pytest.mark.parametrize("case", _ranks.CASES)
def test_Simu_Result_over_the_ranks_gives_the_serial_rows_the_rank_holds(case):
    """Ghosts included: a ghost row is its owner's, nodal averages across the partition interfaces too."""
    simu = _ranks.solved(case)
    serial = _ranks.serial_run("solve", case)

    _ranks.assert_rank_rows(simu, _ranks.results_of(simu, case), serial)


def _ghost_rows_differ(
    comm, globalIds: np.ndarray, owners: np.ndarray, values: np.ndarray
) -> list[int]:
    """Global ids of the rows this rank holds that differ from their owner's row; rows nobody owns (-1) are skipped."""
    gathered = comm.allgather((comm.Get_rank(), globalIds, owners, values))
    ownerRows = {
        int(i): row
        for rank, ids, rowOwners, rows in gathered
        for i, owner, row in zip(ids, rowOwners, rows)
        if owner == rank
    }
    return [
        int(i)
        for i, owner, row in zip(globalIds, owners, values)
        if owner >= 0 and not np.array_equal(row, ownerRows[int(i)])
    ]


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
@pytest.mark.parametrize("case", ["newmark", "inelastic", "phasefield"])
def test_Simu_Solve_over_the_ranks_leaves_the_ghost_rows_equal_to_their_owners(case):
    simu = _ranks.solved(case)
    mesh = simu.mesh
    comm = mesh.comm
    assert comm is not None
    groupMain = mesh.groupElem
    nodeIds, nodeOwners = mesh.globalNodes, groupMain._nodeOwners
    assert (nodeOwners != comm.Get_rank()).any(), "no ghost node on this rank"

    differ = {}
    for problemType in simu.problemTypes:
        for name, get in (
            ("u", simu._Get_u_n),
            ("v", simu._Get_v_n),
            ("a", simu._Get_a_n),
        ):
            rows = get(problemType).reshape(mesh.Nn, -1)
            differ[f"{name}/{problemType}"] = _ghost_rows_differ(
                comm, nodeIds, nodeOwners, rows
            )
    groups = {
        groupElem.elemType: groupElem
        for groupElem in simu._Get_FunctionSpace().Get_list_groupElem(mesh.dim)
    }
    for elemType, fields in simu._state.dict_internals.items():
        groupElem = groups[elemType]
        for name, array in fields.items():
            rows = np.asarray(array).reshape(groupElem.Ne, -1)
            differ[f"internal/{groupElem.elemType.name}/{name}"] = _ghost_rows_differ(
                comm,
                groupElem._globalElements,
                groupElem._elementOwners,
                rows,
            )
    if case == "inelastic":
        assert any(k.startswith("internal/") for k in differ), "no internal variable"
    differ = {k: v for k, v in differ.items() if v}
    assert not differ, differ


@pytest.mark.mpi
@pytest.mark.parametrize("case", _ranks.SAVED)
@_memory_or_folder
def test_Simu_Set_Iter_over_the_ranks_gives_the_serial_rows_of_every_iteration(
    case, inFolder, folder
):
    simu = _ranks.RUNS[case](folder if inFolder else "")
    serial = _ranks.serial_run("iterations", case)

    for i in reversed(range(simu.Niter)):
        simu.Set_Iter(i)
        _ranks.assert_rank_rows(simu, _ranks.results_of(simu, case), serial, f"@{i}")


@pytest.mark.mpi
@pytest.mark.parametrize("case", _ranks.HISTORIES)
@_memory_or_folder
def test_Simu_Set_Iter_over_the_ranks_gives_back_the_rank_rows_ghosts_included(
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


@pytest.mark.mpi
@pytest.mark.parametrize("case", _ranks.HISTORIES)
def test_Simu_Set_Iter_over_the_ranks_gives_the_serial_iterations(case, folder):
    simu = _ranks.history(case, folder)
    mesh = simu.mesh
    serial = _ranks.serial_run("history", case)

    for i in range(simu.Niter):
        simu.Set_Iter(i)
        u = simu.displacement.reshape(-1, 2)
        assert rel_error(u, serial[f"u{i}"][mesh.globalNodes]) < 1e-6
        svm = simu.Result("Svm", nodeValues=False)
        assert rel_error(svm, serial[f"Svm_e{i}"][_ranks.global_elements(mesh)]) < 1e-6


@pytest.mark.mpi
def test_Simu_Set_Iter_over_the_ranks_reads_an_earlier_mesh_of_an_order_2_space(folder):
    lives: list = []
    simu = _ranks.two_meshes(folder, lives)

    for i, live in enumerate(lives):
        simu.Set_Iter(i)
        np.testing.assert_array_equal(simu.displacement, live)


@pytest.mark.mpi
def test_Simu_Set_Iter_over_the_ranks_raises_on_every_rank_when_a_file_is_missing(
    folder,
):
    simu = _ranks.history("plastic", folder, steps=[1])
    comm = simu.mesh.comm
    if comm.Get_rank() == 0:
        Path(
            folder, f"Rank{comm.Get_size() - 1}", "Results", "results0.pickle"
        ).unlink()
    comm.Barrier()

    with pytest.raises(ValueError, match="No such file"):
        simu.Set_Iter(0)


@pytest.mark.mpi
def test_Simu_Save_Iter_over_the_ranks_stores_each_row_once(folder):
    simu = _ranks.history("plastic", folder)
    comm = simu.mesh.comm
    rank = comm.Get_rank()

    files = sorted(Path(folder, f"Rank{rank}", "Results").glob("*.pickle"))
    size = Reduce_sum(sum(f.stat().st_size for f in files), comm)
    assert len(files) == 2
    assert not Path(folder, "Results").exists()
    serial = _ranks.serial_run("bytes", "plastic")["bytes"]
    assert serial < size < serial * 1.05 + 1024 * comm.Get_size() * len(files)


@pytest.mark.mpi
def test_Simu_Save_Iter_over_the_ranks_never_creates_or_rewrites_a_mesh_file(folder):
    simu = _ranks.history("plastic", folder, steps=[])
    rankFolder = os.path.join(folder, f"Rank{simu.mesh.comm.Get_rank()}")
    written = _mesh_files(rankFolder)

    _ranks.load_steps(simu, "plastic", [1, 2])

    assert written.keys() == {os.path.join("Meshes", "mesh0.pickle")}
    assert _mesh_files(rankFolder) == written
    assert not Path(folder, "Meshes").exists()


@pytest.mark.mpi
def test_Simu_mesh_edited_over_the_ranks_after_Save_Iter_is_a_new_mesh_index(folder):
    simu = _ranks.history("plastic", folder, steps=[1])
    coord = simu.mesh.coord.copy()

    simu.mesh.Translate(dy=1)
    _ranks.load_steps(simu, "plastic", [2])

    assert simu.Nmesh == 2
    for i, dy in enumerate((0, 1)):
        simu.Set_Iter(i)
        np.testing.assert_array_equal(simu.mesh.coord, coord + [0, dy, 0])


@pytest.mark.mpi
def test_Simu_Set_Iter_over_the_ranks_refuses_a_file_of_another_partition(folder):
    simu = _ranks.history("plastic", folder, steps=[1])
    comm = simu.mesh.comm
    if comm.Get_rank() == 0:
        path = Path(folder, "Rank0", "Results", "results0.pickle")
        saved = pickle.loads(path.read_bytes())
        for fields in saved.dict_internals.values():
            for name in fields:
                fields[name] = fields[name][1:]
        path.write_bytes(pickle.dumps(saved))
    comm.Barrier()

    with pytest.raises(ValueError, match="Rank0.*saved over another partition"):
        simu.Set_Iter(0)


@pytest.mark.mpi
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


@pytest.mark.mpi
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


@pytest.mark.mpi
def test_Simu_Save_over_the_ranks_removes_an_earlier_serial_save(folder):
    simu = _ranks.history("plastic", folder, steps=[1])
    comm = simu.mesh.comm
    if comm.Get_rank() == 0:
        Path(folder, "simulation.pickle").write_bytes(b"serial")
    comm.Barrier()

    simu.Save(folder)
    comm.Barrier()

    assert not Path(folder, "simulation.pickle").exists()


@pytest.mark.mpi
def test_Load_Simu_over_the_ranks_raises_on_every_rank_when_one_file_is_empty(folder):
    simu = _ranks.history("plastic", folder, steps=[1])
    simu.Save(folder)
    comm = simu.mesh.comm
    if comm.Get_rank() == comm.Get_size() - 1:
        Path(folder, f"Rank{comm.Get_rank()}", "simulation.pickle").write_bytes(b"")
    comm.Barrier()

    with pytest.raises(ValueError, match="empty"):
        Simulations.Load_Simu(folder)


@pytest.mark.mpi
@pytest.mark.parametrize("case", _ranks.RUNS)
def test_Load_Simu_serially_reads_a_run_over_the_ranks_as_the_serial_run(case, folder):
    simu = _ranks.RUNS[case](folder)
    simu.Save(folder)
    if simu.mesh.comm.Get_rank() != 0:
        return

    read = _ranks.serial_run("load", case, folder)

    _ranks.assert_iterations_equal(read, _ranks.serial_run("iterations", case))


@pytest.mark.mpi
@pytest.mark.parametrize("case", _ranks.RUNS)
def test_Simu_Set_Iter_after_Gather_gives_the_serial_iterations(case, folder):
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
