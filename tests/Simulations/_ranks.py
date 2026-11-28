# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The cases the tests over the ranks solve, also solved serially by a child process running this file with `EASYFEA_MPI=off`."""

import functools
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, NamedTuple, Sequence

import numpy as np

from EasyFEA import ElemType, Mesh, Mesher, Models, Simulations
from EasyFEA.FEM import BiLinearForm, Field, LinearForm
from EasyFEA.Geoms import Domain, Line
from EasyFEA.Models.InElastic import ONE, Plasticity, _Behavior
from EasyFEA.Models.InElastic.IsotropicHardening import Linear as LinearHardening
from EasyFEA.Models.InElastic.Yield import VonMises

from Simulations._simus import incompressible


def _cracked_plate(elemType: ElemType):
    """Plate with an off-centre edge crack, so that no symmetry hides a partition."""
    # coarser, one rank plus its ghosts can hold the whole mesh
    domain = Domain((0, 0), (2, 1), 0.35)
    crack = Line((0.7, 0), (0.7, 0.5), 0.35, isOpen=True)
    return domain.Mesh_2D([], elemType, cracks=[crack])


def order_mesh(order: int) -> Mesh:
    """The cracked TRI3 plate carrying an order `order` displacement."""
    mesh = _cracked_plate(ElemType.TRI3)
    return mesh._With_FunctionSpace(Simulations.Elastic.problemType, order)


def _steel() -> Models.Elastic.Isotropic:
    return Models.Elastic.Isotropic(2, E=210e3, v=0.3)


def _plasticity() -> Plasticity:
    return Plasticity(_steel(), VonMises(250.0), LinearHardening(2000.0))


def _clamped_and_pulled(simu, pull: list[float], unknowns: list[str]):
    """Replaces the BCs: clamped at x = 0, `unknowns` set to `pull` at x = 2."""
    simu.Bc_Init()
    mesh = simu.mesh
    nodesClamped = mesh.Nodes_Conditions(lambda x, y, z: x == 0)
    nodesPulled = mesh.Nodes_Conditions(lambda x, y, z: x == 2)
    simu.add_dirichlet(nodesClamped, [0, 0], ["x", "y"])
    simu.add_dirichlet(nodesPulled, pull, unknowns)


def elastic() -> Simulations.Elastic:
    """E heterogeneous: softer left of the crack."""
    mesh = _cracked_plate(ElemType.TRI6)
    group = mesh.groupElem
    E_e = np.where(mesh.coord[group.connect].mean(1)[:, 0] < 0.7, 70e3, 210e3)
    simu = Simulations.Elastic(mesh, Models.Elastic.Isotropic(2, E=E_e, v=0.3))
    _clamped_and_pulled(simu, [1e-3, -2e-3], ["x", "y"])
    simu.Solve()
    return simu


def _newmark() -> Simulations.Elastic:
    simu = Simulations.Elastic(_cracked_plate(ElemType.TRI3), _steel())
    simu.rho = 7.8e-9
    simu.Solver_Set_Hyperbolic_Algorithm(1e-6)
    for step in range(1, 4):
        _clamped_and_pulled(simu, [1e-3 * step], ["y"])
        simu.Solve()
    return simu


def _newton() -> Simulations.HyperElastic:
    simu = Simulations.HyperElastic(
        _cracked_plate(ElemType.TRI3), Models.HyperElastic.NeoHookean(2, K=5e3)
    )
    _clamped_and_pulled(simu, [0.4, 0.2], ["x", "y"])
    simu.Solve()
    return simu


def _inelastic() -> Simulations.InElastic:
    """Yields around the crack, so that the plastic strain is an internal variable that varies."""
    simu = Simulations.InElastic(_cracked_plate(ElemType.TRI3), _plasticity())
    for step in range(1, 3):
        _clamped_and_pulled(simu, [1e-3 * step], ["x"])
        simu.Solve()
    return simu


def _moving() -> Simulations.Elastic:
    """The known dofs change between the solves: pulled along x, then x and y, then y."""
    simu = Simulations.Elastic(_cracked_plate(ElemType.TRI3), _steel())
    for pull, unknowns in (
        ([1e-3], ["x"]),
        ([1e-3, 1e-3], ["x", "y"]),
        ([2e-3], ["y"]),
    ):
        _clamped_and_pulled(simu, pull, unknowns)
        simu.Solve()
    return simu


def _monolithic() -> Simulations.IncompressibleHyperElastic:
    """u and p side by side, a saddle point."""
    simu = incompressible(_cracked_plate(ElemType.TRI6))
    _clamped_and_pulled(simu, [0.1, 0.05], ["x", "y"])
    simu.Solve()
    return simu


def _pinned() -> Simulations.IncompressibleHyperElastic:
    """u prescribed on the whole boundary, so that p is free up to a constant, pinned at one node."""
    mesh = _cracked_plate(ElemType.TRI6)
    simu = incompressible(mesh)
    nodesBoundary = mesh.Nodes_Conditions(
        lambda x, y, z: (x == 0) | (x == 2) | (y == 0) | (y == 1)
    )
    simu.add_dirichlet(
        nodesBoundary,
        [lambda x, y, z: 0.02 * y**2, lambda x, y, z: 0.02 * x**2],
        ["x", "y"],
    )
    simu.Solve()
    return simu


def _exact(simu) -> None:
    """Every problem solved by a direct LU, so that a gap to the serial solve is not an iterative tolerance."""
    try:
        simu._Solver_Set_PETSc4Py_Options("preonly", "lu", "superlu_dist")
    except ValueError:  # this PETSc build has no superlu_dist
        simu._Solver_Set_PETSc4Py_Options("preonly", "lu", "mumps")


def _phasefield(folder: str = "") -> Simulations.PhaseField:
    """Pulled until the damage grows around the crack, each step saved."""
    pfm = Models.PhaseField(
        _steel(),
        "Miehe",
        "AT2",
        2.7,
        0.1,
    )
    simu = Simulations.PhaseField(_cracked_plate(ElemType.TRI3), pfm, folder)
    _exact(simu)
    for step in range(1, 4):
        _clamped_and_pulled(simu, [4e-3 * step], ["x"])
        simu.Solve(1e-8, 50, convOption=0)
        simu.Save_Iter()
    return simu


def _thermal(folder: str = "") -> Simulations.Thermal:
    """Heated through the crack's side, cooled at x = 2, transient."""
    mesh = _cracked_plate(ElemType.TRI6)
    simu = Simulations.Thermal(mesh, Models.Thermal(1.0, 2.0), folder)
    _exact(simu)
    simu.rho = 1.5
    simu.Solver_Set_Parabolic_Algorithm(0.05)
    nodesCooled = mesh.Nodes_Conditions(lambda x, y, z: x == 2)
    nodesHeated = mesh.Nodes_Conditions(lambda x, y, z: x < 1.1)
    for _ in range(3):
        simu.Bc_Init()
        simu.add_dirichlet(nodesCooled, [0], ["t"])
        simu.add_volumeLoad(nodesHeated, [lambda x, y, z: 10 * y], ["t"])
        simu.Solve()
        simu.Save_Iter()
    return simu


def _beam(folder: str = "") -> Simulations.Beam:
    """Timoshenko cantilever along x under its own line load and a tip force."""
    rectangle = Domain((-0.05, -0.1), (0.05, 0.1))
    section = rectangle.Mesh_2D([], ElemType.TRI3)
    line = Line((0, 0), (2, 0), 0.25)
    beam = Models.Beam.Isotropic(
        2,
        line,
        section,
        210e3,
        0.3,
    )
    mesh = Mesher().Mesh_Beams([beam], elemType=ElemType.SEG3)
    structure = Models.Beam.BeamStructure([beam])
    simu = Simulations.Beam(mesh, structure, useTimoshenko=True, folder=folder)
    _exact(simu)
    nodesClamped = mesh.Nodes_Conditions(lambda x, y, z: x == 0)
    nodesTip = mesh.Nodes_Conditions(lambda x, y, z: x == 2)
    simu.add_dirichlet(nodesClamped, [0, 0, 0], simu.Get_unknowns())
    nodesLine = mesh.nodes
    simu.add_lineLoad(nodesLine, [-1.0], ["y"])
    simu.add_neumann(nodesTip, [0.5, -2.0], ["x", "y"])
    simu.Solve()
    simu.Save_Iter()
    return simu


# forms at module level, so that a saved simulation pickles them
@BiLinearForm
def _laplacian(u: Field, v: Field):
    return u.grad.dot(v.grad)


@LinearForm
def _source(v: Field):
    x, y, _ = v.Get_coords()
    return (1 + x * y) * v


def _weakforms(folder: str = "") -> Simulations.WeakForms:
    """A Poisson problem written as forms, ∫ ∇u·∇v = ∫ f v, u = 0 at x = 0."""
    mesh = _cracked_plate(ElemType.TRI3)
    weakForms = Models.WeakForms(Field(mesh.groupElem, 1), _laplacian, computeF=_source)
    simu = Simulations.WeakForms(mesh, weakForms, folder)
    _exact(simu)
    nodesClamped = mesh.Nodes_Conditions(lambda x, y, z: x == 0)
    simu.add_dirichlet(nodesClamped, [0], ["u"])
    simu.Solve()
    simu.Save_Iter()
    return simu


class _Heated(_Behavior):
    """Elastic, expanding with the temperature change T, an external variable."""

    class Externals(NamedTuple):
        T: float

    def Update(self, eps, z, dt, T):
        return self.Stress(eps, z, T=T), z

    def Stress(self, eps, z, T):
        return self.C @ (eps - 1e-5 * T * ONE)


HISTORIES = ["plastic", "heated"]


def load_steps(simu: Simulations.InElastic, case: str, steps: Sequence[float]) -> None:
    """`simu` loaded step after step as `case` of `HISTORIES`, each step saved."""
    for step in steps:
        pull = 1e-3 * step
        if case == "heated":
            simu.Set_external(T=100.0 * step * simu.mesh.coord[:, 0])
            pull = 0.0
        _clamped_and_pulled(simu, [pull], ["x"])
        simu.Solve()
        simu.Save_Iter()


def history(
    case: str, folder: str = "", steps: Sequence[float] = (1, 2)
) -> Simulations.InElastic:
    """A new simulation of `case` of `HISTORIES`, loaded through `steps`."""
    behavior = _plasticity() if case == "plastic" else _Heated(_steel())
    mesh = _cracked_plate(ElemType.TRI3)
    simu = Simulations.InElastic(mesh, behavior, folder=folder)
    load_steps(simu, case, steps)
    return simu


def two_meshes(folder: str = "", lives: list | None = None) -> Simulations.Elastic:
    """An order 2 displacement on a TRI3 mesh, then on another, each solved and saved; `lives` collects each saved displacement."""
    meshes = [order_mesh(2) for _ in range(2)]
    simu = Simulations.Elastic(meshes[0], _steel(), folder=folder)
    for i, mesh in enumerate(meshes):
        if i > 0:
            simu.mesh = mesh
        _clamped_and_pulled(simu, [1e-3 * (i + 1)], ["x"])
        simu.Solve()
        simu.Save_Iter()
        if lives is not None:
            lives.append(simu.displacement)
    return simu


class _Case(NamedTuple):
    solve: Callable
    results: list[str]
    """The results a gathered simulation gives, at nodes and on elements."""


CASES = {
    "elastic": _Case(elastic, ["displacement", "Svm"]),
    "newmark": _Case(_newmark, ["displacement", "speed", "accel", "Svm"]),
    "newton": _Case(_newton, ["displacement", "Svm"]),
    "inelastic": _Case(_inelastic, ["displacement", "Svm", "p"]),
    "moving": _Case(_moving, ["displacement", "Svm"]),
    "monolithic": _Case(_monolithic, ["displacement", "pressure", "Svm"]),
    "pinned": _Case(_pinned, ["displacement", "pressure"]),
    "phasefield": _Case(_phasefield, ["displacement", "damage", "Svm", "psiP"]),
    "thermal": _Case(_thermal, ["thermal", "thermalDot"]),
    "beam": _Case(_beam, ["displacement", "Mz", "fy"]),
    "weakforms": _Case(_weakforms, ["u"]),
}

# the cases of `CASES` saving their iterations
SAVED = ["phasefield", "thermal", "beam", "weakforms"]

# every run saving its iterations, in the folder given if any
RUNS = {
    **{case: functools.partial(history, case) for case in HISTORIES},
    "two_meshes": two_meshes,
    **{case: CASES[case].solve for case in SAVED},
}


def held_rows(simu) -> dict[str, np.ndarray]:
    """The rank's rows of what a script reads, ghosts included."""
    return {
        "u": simu.displacement,
        "Svm_e": simu.Result("Svm", nodeValues=False),
        "Svm": simu.Result("Svm"),
    }


def results_of(simu, case: str) -> dict[str, np.ndarray]:
    """The case's results at nodes, then on elements (`_e`); Svm for a case outside `CASES`."""
    results = {}
    for name in CASES[case].results if case in CASES else ["Svm"]:
        results[name] = simu.Result(name)
        results[f"{name}_e"] = simu.Result(name, nodeValues=False)
    return results


def iterations_of(simu, case: str) -> dict[str, np.ndarray]:
    """Every array of each saved iteration a script reads: its entries, the case's results at nodes and on elements."""
    iterations = {}
    for i in range(simu.Niter):
        for name, value in simu.Set_Iter(i).items():
            if isinstance(value, np.ndarray):
                iterations[f"{name.replace('/', '|')}@{i}"] = np.asarray(value)
        for name, value in results_of(simu, case).items():
            iterations[f"{name}@{i}"] = value
    return iterations


def fields_of(simu) -> np.ndarray:
    """The unknowns per node, damage after the displacement for PhaseField."""
    mesh = simu.mesh
    fields = [simu._Get_u_n(simu.problemType).reshape(mesh.Nn, -1)]
    if isinstance(simu, Simulations.PhaseField):
        fields.append(simu.damage.reshape(mesh.Nn, 1))
    return np.hstack(fields)


def _resultants(simu, nodes) -> list[float]:
    """The resultant over `nodes` of each unknown of the main problem."""
    return [
        simu.Calc_Resultant(simu.Bc_dofs_nodes(nodes, [unknown]))
        for unknown in simu.Get_unknowns(simu.problemType)
    ]


def scalars_of(simu) -> np.ndarray:
    """Every scalar a script reads, the same on every rank."""
    if isinstance(simu, Simulations.InElastic):
        return np.empty(0)
    scalars = list(simu.Results_dict_Energy().values())
    if isinstance(
        simu, (Simulations.HyperElastic, Simulations.IncompressibleHyperElastic)
    ):
        return np.array([*scalars, simu.Result("W")])
    mesh = simu.mesh
    nodesClamped = mesh.Nodes_Conditions(lambda x, y, z: x == 0)
    scalars += _resultants(simu, nodesClamped)
    if isinstance(simu, Simulations.PhaseField):
        scalars.append(simu.Get_results()["damageMax"])
    if isinstance(simu, Simulations.Beam):
        scalars += [simu.mass, *simu.center]
    if isinstance(simu, Simulations.Elastic):
        nodesPulled = mesh.Nodes_Conditions(lambda x, y, z: x == 2)
        scalars += _resultants(simu, nodesPulled)
        scalars.append(simu.Calc_Energy("K", simu.displacement))
        scalars.append(simu.Result("Wdef"))
    return np.array(scalars, dtype=float)


def global_elements(mesh) -> np.ndarray:
    """Global id of each of the rank's elements, in `Result(..., nodeValues=False)` order."""
    (groupElem,) = mesh.Get_list_groupElem(mesh.dim)
    return groupElem._globalElements


def _child_solve(case: str) -> dict[str, np.ndarray]:
    """Coordinates then unknowns per node, the scalars, the connectivity and the results of `case`."""
    simu = CASES[case].solve()
    nodes = np.hstack([simu.mesh.coord[:, :2], fields_of(simu)])
    results = results_of(simu, case)
    (groupElem,) = simu.mesh.Get_list_groupElem(simu.mesh.dim)
    return dict(
        nodes=nodes, scalars=scalars_of(simu), connect=groupElem.connect, **results
    )


def _child_space(order: str) -> dict[str, np.ndarray]:
    """Coordinates of every node id of the order `order` displacement."""
    mesh = order_mesh(int(order))
    return {"coord": mesh._Get_FunctionSpace(Simulations.Elastic.problemType).coord}


def _child_history(case: str) -> dict[str, np.ndarray]:
    """Displacement per node and Svm per element of each iteration of `case`."""
    simu = history(case)
    arrays = {}
    for i in range(simu.Niter):
        simu.Set_Iter(i)
        arrays[f"u{i}"] = simu.displacement.reshape(-1, 2)
        arrays[f"Svm_e{i}"] = simu.Result("Svm", nodeValues=False)
    return arrays


def _child_iterations(case: str) -> dict[str, np.ndarray]:
    return iterations_of(RUNS[case](), case)


def _child_load(case: str, folder: str) -> dict[str, np.ndarray]:
    return iterations_of(Simulations.Load_Simu(folder), case)


def _child_bytes(case: str) -> dict[str, np.ndarray]:
    """Size of the iteration files of `case`."""
    with tempfile.TemporaryDirectory() as folder:
        history(case, folder)
        files = Path(folder, "Results").glob("*.pickle")
        return {"bytes": np.array(sum(f.stat().st_size for f in files))}


_CHILDREN = {
    "solve": _child_solve,
    "space": _child_space,
    "history": _child_history,
    "iterations": _child_iterations,
    "load": _child_load,
    "bytes": _child_bytes,
}


@functools.cache
def serial_run(child: str, *args: str) -> dict[str, np.ndarray]:
    """`_CHILDREN[child](*args)` run serially, in a child process, once per session."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("OMPI_", "PMI", "MV2_"))
    }
    env["EASYFEA_MPI"] = "off"
    # the child imports from tests/, and `_Heated` unpickles from this module as pytest named it
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).parents[1]), env.get("PYTHONPATH", "")]
    )
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "serial.npz")
        command = [sys.executable, __file__, path, child, *args]
        subprocess.run(command, env=env, check=True)
        with np.load(path) as data:
            return dict(data)


@functools.cache
def solved(case: str):
    """`case` solved over the ranks, once per session, for the tests that only read it."""
    return CASES[case].solve()


def assert_close(
    value: np.ndarray, expected: np.ndarray, name: str, whole: np.ndarray | None = None
) -> None:
    """`value` is `expected` to 1e-6 of the largest |`whole`|, `expected` by default."""
    assert value.shape == expected.shape, name
    reference = expected if whole is None else whole
    scale = max(np.abs(reference).max(initial=0), 1e-300)
    assert np.abs(value - expected).max(initial=0) < 1e-6 * scale, name


def assert_iterations_equal(read: dict, serial: dict) -> None:
    assert read.keys() == serial.keys()
    for name, expected in serial.items():
        assert_close(read[name], expected, name)


def assert_rank_rows(simu, values: dict, serial: dict, suffix: str = "") -> None:
    """`values`, by result name, are the serial rows the rank holds, ghosts included."""
    mesh = simu.mesh
    for name, value in values.items():
        whole = serial[f"{name}{suffix}"]
        rows = global_elements(mesh) if name.endswith("_e") else mesh.globalNodes
        expected = whole.reshape(-1, value.size // rows.size)[rows]
        assert_close(value.reshape(expected.shape), expected, f"{name}{suffix}", whole)


def assert_held_equal(
    simu, expected: dict[str, np.ndarray], label: str, rtol: float = 0.0
):
    for name, values in held_rows(simu).items():
        atol = rtol * np.abs(expected[name]).max()
        np.testing.assert_allclose(
            values,
            expected[name],
            rtol=0,
            atol=atol,
            err_msg=f"{label} {name}",
        )


if __name__ == "__main__":
    path, child, *args = sys.argv[1:]
    np.savez(path, **_CHILDREN[child](*args))
