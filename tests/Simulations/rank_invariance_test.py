# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Under `make test-mpi`, a simulation solved over the ranks matches the same one solved serially by a child process run with `EASYFEA_MPI=off`."""

import functools
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, NamedTuple, Sequence

import numpy as np
import pytest

from EasyFEA import ElemType, Mesh, Mesher, Models, Simulations
from EasyFEA.FEM import BiLinearForm, Field, LinearForm
from EasyFEA.Geoms import Domain, Line
from EasyFEA.Models.InElastic import ONE, Plasticity, _Behavior
from EasyFEA.Models.InElastic.IsotropicHardening import Linear as LinearHardening
from EasyFEA.Models.InElastic.Yield import VonMises
from EasyFEA.Utilities import Allgather, Bcast, Reduce_max, Reduce_sum
from EasyFEA.Utilities._mpi import MPI_COMM

from _numerics import rel_error
from _owned import held_nodes, owned_nodes
from Simulations._simus import incompressible

pytestmark = pytest.mark.mpi


def _cracked_plate(elemType: ElemType):
    """Plate with an off-centre edge crack, so that no symmetry hides a partition."""
    # coarser, one rank plus its ghosts can hold the whole mesh
    domain = Domain((0, 0), (2, 1), 0.35)
    crack = Line((0.7, 0), (0.7, 0.5), 0.35, isOpen=True)
    return domain.Mesh_2D([], elemType, cracks=[crack])


def _order_mesh(order: int) -> Mesh:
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


def _elastic() -> Simulations.Elastic:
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


_HISTORIES = ["plastic", "heated"]


def _load_steps(simu: Simulations.InElastic, case: str, steps: Sequence[float]) -> None:
    """`simu` loaded step after step as `case` of `_HISTORIES`, each step saved."""
    for step in steps:
        pull = 1e-3 * step
        if case == "heated":
            simu.Set_external(T=100.0 * step * simu.mesh.coord[:, 0])
            pull = 0.0
        _clamped_and_pulled(simu, [pull], ["x"])
        simu.Solve()
        simu.Save_Iter()


def _history(
    case: str, folder: str = "", steps: Sequence[float] = (1, 2)
) -> Simulations.InElastic:
    """A new simulation of `case` of `_HISTORIES`, loaded through `steps`."""
    behavior = _plasticity() if case == "plastic" else _Heated(_steel())
    mesh = _cracked_plate(ElemType.TRI3)
    simu = Simulations.InElastic(mesh, behavior, folder=folder)
    _load_steps(simu, case, steps)
    return simu


def _two_meshes(folder: str = "", lives: list | None = None) -> Simulations.Elastic:
    """An order 2 displacement on a TRI3 mesh, then on another, each solved and saved; `lives` collects each saved displacement."""
    meshes = [_order_mesh(2) for _ in range(2)]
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


_CASES = {
    "elastic": _Case(_elastic, ["displacement", "Svm"]),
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

# the cases of `_CASES` saving their iterations
_SAVED = ["phasefield", "thermal", "beam", "weakforms"]

# every run saving its iterations, in the folder given if any
_RUNS = {
    **{case: functools.partial(_history, case) for case in _HISTORIES},
    "two_meshes": _two_meshes,
    **{case: _CASES[case].solve for case in _SAVED},
}


def _held(simu) -> dict[str, np.ndarray]:
    """The rank's rows of what a script reads, ghosts included."""
    return {
        "u": simu.displacement,
        "Svm_e": simu.Result("Svm", nodeValues=False),
        "Svm": simu.Result("Svm"),
    }


def _results(simu, case: str) -> dict[str, np.ndarray]:
    """The case's results at nodes, then on elements (`_e`); Svm for a case outside `_CASES`."""
    results = {}
    for name in _CASES[case].results if case in _CASES else ["Svm"]:
        results[name] = simu.Result(name)
        results[f"{name}_e"] = simu.Result(name, nodeValues=False)
    return results


def _iterations_of(simu, case: str) -> dict[str, np.ndarray]:
    """Every array of each saved iteration a script reads: its entries, the case's results at nodes and on elements."""
    iterations = {}
    for i in range(simu.Niter):
        for name, value in simu.Set_Iter(i).items():
            if isinstance(value, np.ndarray):
                iterations[f"{name.replace('/', '|')}@{i}"] = np.asarray(value)
        for name, value in _results(simu, case).items():
            iterations[f"{name}@{i}"] = value
    return iterations


def _fields(simu) -> np.ndarray:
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


def _scalars(simu) -> np.ndarray:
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


def _globalElements(mesh) -> np.ndarray:
    """Global id of each of the rank's elements, in `Result(..., nodeValues=False)` order."""
    (groupElem,) = mesh.Get_list_groupElem(mesh.dim)
    return groupElem._globalElements


def _child_solve(case: str) -> dict[str, np.ndarray]:
    """Coordinates then unknowns per node, the scalars, the connectivity and the results of `case`."""
    simu = _CASES[case].solve()
    nodes = np.hstack([simu.mesh.coord[:, :2], _fields(simu)])
    results = _results(simu, case)
    (groupElem,) = simu.mesh.Get_list_groupElem(simu.mesh.dim)
    return dict(
        nodes=nodes, scalars=_scalars(simu), connect=groupElem.connect, **results
    )


def _child_space(order: str) -> dict[str, np.ndarray]:
    """Coordinates of every node id of the order `order` displacement."""
    mesh = _order_mesh(int(order))
    return {"coord": mesh._Get_FunctionSpace(Simulations.Elastic.problemType).coord}


def _child_history(case: str) -> dict[str, np.ndarray]:
    """Displacement per node and Svm per element of each iteration of `case`."""
    simu = _history(case)
    arrays = {}
    for i in range(simu.Niter):
        simu.Set_Iter(i)
        arrays[f"u{i}"] = simu.displacement.reshape(-1, 2)
        arrays[f"Svm_e{i}"] = simu.Result("Svm", nodeValues=False)
    return arrays


def _child_iterations(case: str) -> dict[str, np.ndarray]:
    return _iterations_of(_RUNS[case](), case)


def _child_load(case: str, folder: str) -> dict[str, np.ndarray]:
    return _iterations_of(Simulations.Load_Simu(folder), case)


def _child_bytes(case: str) -> dict[str, np.ndarray]:
    """Size of the iteration files of `case`."""
    with tempfile.TemporaryDirectory() as folder:
        _history(case, folder)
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
def _serial(child: str, *args: str) -> dict[str, np.ndarray]:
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
def _solved(case: str):
    """`case` solved over the ranks, once per session, for the tests that only read it."""
    return _CASES[case].solve()


def _assert_close(
    value: np.ndarray, expected: np.ndarray, name: str, whole: np.ndarray | None = None
) -> None:
    """`value` is `expected` to 1e-6 of the largest |`whole`|, `expected` by default."""
    assert value.shape == expected.shape, name
    reference = expected if whole is None else whole
    scale = max(np.abs(reference).max(initial=0), 1e-300)
    assert np.abs(value - expected).max(initial=0) < 1e-6 * scale, name


def _assert_iterations_equal(read: dict, serial: dict) -> None:
    assert read.keys() == serial.keys()
    for name, expected in serial.items():
        _assert_close(read[name], expected, name)


def _assert_rank_rows(simu, values: dict, serial: dict, suffix: str = "") -> None:
    """`values`, by result name, are the serial rows the rank holds, ghosts included."""
    mesh = simu.mesh
    for name, value in values.items():
        whole = serial[f"{name}{suffix}"]
        rows = _globalElements(mesh) if name.endswith("_e") else mesh.globalNodes
        expected = whole.reshape(-1, value.size // rows.size)[rows]
        _assert_close(value.reshape(expected.shape), expected, f"{name}{suffix}", whole)


def _assert_held_equal(
    simu, expected: dict[str, np.ndarray], label: str, rtol: float = 0.0
):
    for name, values in _held(simu).items():
        atol = rtol * np.abs(expected[name]).max()
        np.testing.assert_allclose(
            values, expected[name], rtol=0, atol=atol, err_msg=f"{label} {name}"
        )


@pytest.fixture
def petsc() -> None:
    pytest.importorskip("petsc4py")


@pytest.fixture(name="folder")
def _shared_folder(petsc: None, tmp_path: Path) -> str:
    """Rank 0's `tmp_path`, on every rank."""
    return Bcast(str(tmp_path), MPI_COMM)


_memory_or_folder = pytest.mark.parametrize(
    "inFolder", [False, True], ids=["memory", "folder"]
)


@pytest.mark.parametrize("order", [2, 3])
def test_added_nodes_over_the_ranks_have_the_serial_ids(order):
    mesh = _order_mesh(order)
    space = mesh._Get_FunctionSpace(Simulations.Elastic.problemType)
    held = held_nodes(space)
    globalNodes = space.globalNodes

    serial = _serial("space", str(order))["coord"]

    assert Reduce_max(int(globalNodes.max()), mesh.comm) + 1 == serial.shape[0]
    np.testing.assert_allclose(
        space.coord[held], serial[globalNodes[held]], rtol=0, atol=1e-12
    )
    owned = np.concatenate(Allgather(globalNodes[owned_nodes(space)], mesh.comm))
    assert np.array_equal(np.sort(owned), np.arange(serial.shape[0]))


@pytest.mark.usefixtures("petsc")
@pytest.mark.parametrize("case", _CASES)
def test_Solve_over_the_ranks_matches_the_serial_solve(case):
    simu = _solved(case)
    mesh = simu.mesh
    nodes = owned_nodes(mesh._Get_FunctionSpace())
    assert mesh.Nn < Reduce_sum(nodes.size, mesh.comm)
    assert mesh.coord.shape == (mesh.Nn, 3)
    fields = _fields(simu)
    assert fields.shape[0] == mesh.Nn
    assert simu.Result(_CASES[case].results[-1]).shape[0] == mesh.Nn
    scalars = _scalars(simu)

    serial = _serial("solve", case)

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
@pytest.mark.parametrize("case", _CASES)
def test_Gather_gives_rank_0_the_serial_results(case):
    simu = _CASES[case].solve()
    comm = simu.mesh.comm
    serial = _serial("solve", case)

    simu._Gather()

    if comm.Get_rank() != 0:
        assert simu.mesh.isPartitioned
        return
    assert not simu.mesh.isPartitioned
    for name, values in _results(simu, case).items():
        _assert_close(values, serial[name], name)


@pytest.mark.usefixtures("petsc")
def test_Gather_twice_leaves_every_rank_as_the_first_did():
    simu = _elastic()
    simu._Gather()
    displacement = simu.displacement.copy()

    simu._Gather()

    assert simu.mesh.isPartitioned == (simu.mesh.comm is not None)
    np.testing.assert_array_equal(simu.displacement, displacement)


@pytest.mark.usefixtures("petsc")
def test_Gather_refuses_a_parameter_per_node():
    simu = _elastic()
    simu.rho = np.ones(simu.mesh.Nn)

    with pytest.raises(NotImplementedError, match="rho"):
        simu._Gather()


@pytest.mark.usefixtures("petsc")
@pytest.mark.parametrize("case", _CASES)
def test_Result_over_the_ranks_gives_the_serial_rows_the_rank_holds(case):
    """Ghosts included: a ghost row is its owner's, nodal averages across the partition interfaces too."""
    simu = _solved(case)
    serial = _serial("solve", case)

    _assert_rank_rows(simu, _results(simu, case), serial)


@pytest.mark.parametrize("case", _SAVED)
@_memory_or_folder
def test_Set_Iter_over_the_ranks_gives_the_serial_rows_of_every_iteration(
    case, inFolder, folder
):
    simu = _RUNS[case](folder if inFolder else "")
    serial = _serial("iterations", case)

    for i in reversed(range(simu.Niter)):
        simu.Set_Iter(i)
        _assert_rank_rows(simu, _results(simu, case), serial, f"@{i}")


def test_Paraview_pieces_over_the_ranks_give_back_the_serial_fields(folder):
    """The owned cells, their points by GlobalPointIds, hold the serial fields once; a point in several pieces carries one value."""
    pv = pytest.importorskip("pyvista")
    from EasyFEA import IO

    simu = _elastic()
    simu.Save_Iter()
    comm = simu.mesh.comm
    pvdFile = IO.Paraview.Save_simu(simu, folder, results=["Svm"])
    serial = _serial("solve", "elastic")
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


@pytest.mark.parametrize("case", _HISTORIES)
@_memory_or_folder
def test_Set_Iter_over_the_ranks_gives_back_the_rank_rows_ghosts_included(
    case, inFolder, folder
):
    saveFolder = folder if inFolder else ""
    # an earlier run's files in the folder: a read right after Save_Iter sees this run's
    _history(case, saveFolder, steps=[0.5, 1.25])
    lives = []
    simu = _history(case, saveFolder, steps=[])
    for step in (1, 2):
        _load_steps(simu, case, [step])
        lives.append(_held(simu))

    for i, live in enumerate(lives):
        simu.Set_Iter(i)
        _assert_held_equal(simu, live, f"iteration {i}")
        assert simu.Get_results(i).keys() == simu.Set_Iter(i).keys()


@pytest.mark.parametrize("case", _HISTORIES)
def test_Set_Iter_over_the_ranks_gives_the_serial_iterations(case, folder):
    simu = _history(case, folder)
    mesh = simu.mesh
    serial = _serial("history", case)

    for i in range(simu.Niter):
        simu.Set_Iter(i)
        u = simu.displacement.reshape(-1, 2)
        assert rel_error(u, serial[f"u{i}"][mesh.globalNodes]) < 1e-6
        svm = simu.Result("Svm", nodeValues=False)
        assert rel_error(svm, serial[f"Svm_e{i}"][_globalElements(mesh)]) < 1e-6


def test_Set_Iter_over_the_ranks_reads_an_earlier_mesh_of_an_order_2_space(folder):
    lives: list = []
    simu = _two_meshes(folder, lives)

    for i, live in enumerate(lives):
        simu.Set_Iter(i)
        np.testing.assert_array_equal(simu.displacement, live)


def test_Set_Iter_over_the_ranks_raises_on_every_rank_when_a_file_is_missing(folder):
    simu = _history("plastic", folder, steps=[1])
    comm = simu.mesh.comm
    if comm.Get_rank() == 0:
        Path(
            folder, f"Rank{comm.Get_size() - 1}", "Results", "results0.pickle"
        ).unlink()
    comm.Barrier()

    with pytest.raises(ValueError, match="No such file"):
        simu.Set_Iter(0)


def test_Save_Iter_over_the_ranks_stores_each_row_once(folder):
    simu = _history("plastic", folder)
    comm = simu.mesh.comm
    rank = comm.Get_rank()

    files = sorted(Path(folder, f"Rank{rank}", "Results").glob("*.pickle"))
    size = Reduce_sum(sum(f.stat().st_size for f in files), comm)
    assert len(files) == 2
    assert not Path(folder, "Results").exists()
    serial = _serial("bytes", "plastic")["bytes"]
    assert serial < size < serial * 1.05 + 1024 * comm.Get_size() * len(files)


def test_Set_Iter_over_the_ranks_refuses_a_file_of_another_partition(folder):
    simu = _history("plastic", folder, steps=[1])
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


@pytest.mark.parametrize("case", _HISTORIES)
@_memory_or_folder
def test_Load_Simu_over_the_ranks_resumes_the_run_where_it_was_saved(
    case, inFolder, folder
):
    whole = _history(case)
    expected = _held(whole)
    whole.Set_Iter(0)
    first = _held(whole)

    stopped = _history(case, folder if inFolder else "", steps=(1,))
    stopped.Save(folder)
    simu = Simulations.Load_Simu(folder)
    assert simu.mesh.isPartitioned
    _load_steps(simu, case, [2])

    # the solver is rebuilt: round-off
    _assert_held_equal(simu, expected, "resumed", rtol=1e-10)
    assert simu.Niter == 2
    simu.Set_Iter(0)
    _assert_held_equal(simu, first, "iteration 0")
    assert not Path(folder, "Results").exists()


def test_Load_Simu_over_another_rank_count_raises(folder):
    simu = _history("plastic", folder, steps=[1])
    simu.Save(folder)
    comm = simu.mesh.comm
    if comm.Get_rank() == 0:
        last = Path(folder, f"Rank{comm.Get_size() - 1}")
        last.rename(Path(folder, "moved"))
    comm.Barrier()

    with pytest.raises(ValueError, match="saved over .* rank"):
        Simulations.Load_Simu(folder)


def test_Save_over_the_ranks_removes_an_earlier_serial_save(folder):
    simu = _history("plastic", folder, steps=[1])
    comm = simu.mesh.comm
    if comm.Get_rank() == 0:
        Path(folder, "simulation.pickle").write_bytes(b"serial")
    comm.Barrier()

    simu.Save(folder)
    comm.Barrier()

    assert not Path(folder, "simulation.pickle").exists()


def test_Load_Simu_over_the_ranks_raises_on_every_rank_when_one_file_is_empty(folder):
    simu = _history("plastic", folder, steps=[1])
    simu.Save(folder)
    comm = simu.mesh.comm
    if comm.Get_rank() == comm.Get_size() - 1:
        Path(folder, f"Rank{comm.Get_rank()}", "simulation.pickle").write_bytes(b"")
    comm.Barrier()

    with pytest.raises(ValueError, match="empty"):
        Simulations.Load_Simu(folder)


@pytest.mark.parametrize("case", _RUNS)
def test_Load_Simu_serially_reads_a_run_over_the_ranks_as_the_serial_run(case, folder):
    simu = _RUNS[case](folder)
    simu.Save(folder)
    if simu.mesh.comm.Get_rank() != 0:
        return

    read = _serial("load", case, folder)

    _assert_iterations_equal(read, _serial("iterations", case))


@pytest.mark.parametrize("case", _RUNS)
def test_Set_Iter_after_Gather_gives_the_serial_iterations(case, folder):
    from EasyFEA import Matplotlib

    simu = _RUNS[case](folder)
    comm = simu.mesh.comm
    serial = _serial("iterations", case) if comm.Get_rank() == 0 else {}

    simu._Gather()

    if comm.Get_rank() != 0:
        return
    _assert_iterations_equal(_iterations_of(simu, case), serial)
    if "Svm" not in simu.Results_Available():
        return
    Matplotlib.Movie_simu(simu, "Svm", folder, "movie.gif")
    assert Path(folder, "movie.gif").stat().st_size > 0


if __name__ == "__main__":
    path, child, *args = sys.argv[1:]
    np.savez(path, **_CHILDREN[child](*args))
