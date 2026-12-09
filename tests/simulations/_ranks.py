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

from easyfea import ElemType, Mesh, models, simulations
from easyfea.fem import BiLinearForm, Field, LinearForm
from easyfea.geoms import Domain, Line
from easyfea.models.inelastic import Plasticity
from easyfea.models.inelastic.isotropic_hardening import Linear as LinearHardening
from easyfea.models.inelastic.yield_surfaces import VonMises
from easyfea.utilities import mpi

from tests._owned import owned_nodes
from tests.simulations._simus import incompressible


def _cracked_plate(elem_type: ElemType):
    """Plate with an off-centre edge crack, so that no symmetry hides a partition."""
    # a handful of elements, 8 of TRI3
    domain = Domain((0, 0), (2, 1), 1.5)
    crack = Line((0.7, 0), (0.7, 0.5), 1.5, is_open=True)
    return domain.mesh_2d([], elem_type, cracks=[crack])


def order_mesh(order: int) -> Mesh:
    """The cracked TRI3 plate carrying an order `order` displacement."""
    mesh = _cracked_plate(ElemType.TRI3)
    return mesh._with_function_space(simulations.Elastic.problem_type, order)


def _steel() -> models.elastic.Isotropic:
    return models.elastic.Isotropic(2, E=210e3, v=0.3)


def _plasticity() -> Plasticity:
    return Plasticity(_steel(), VonMises(250.0), LinearHardening(2000.0))


def _clamped_and_pulled(simu, pull: list[float], unknowns: list[str]):
    """Replaces the BCs: clamped at x = 0, `unknowns` set to `pull` at x = 2."""
    simu.reset_bc()
    mesh = simu.mesh
    nodes_clamped = mesh.get_nodes_conditions(lambda x, y, z: x == 0)
    nodes_pulled = mesh.get_nodes_conditions(lambda x, y, z: x == 2)
    simu.add_dirichlet(nodes_clamped, [0, 0], ["x", "y"])
    simu.add_dirichlet(nodes_pulled, pull, unknowns)


def elastic() -> simulations.Elastic:
    """E heterogeneous: softer left of the crack."""
    mesh = _cracked_plate(ElemType.TRI6)
    group = mesh.group_elem
    E_e = np.where(mesh.coord[group.connect].mean(1)[:, 0] < 0.7, 70e3, 210e3)
    simu = simulations.Elastic(mesh, models.elastic.Isotropic(2, E=E_e, v=0.3))
    _clamped_and_pulled(simu, [1e-3, -2e-3], ["x", "y"])
    simu.solve()
    return simu


def _newmark() -> simulations.Elastic:
    simu = simulations.Elastic(_cracked_plate(ElemType.TRI3), _steel())
    simu.rho = 7.8e-9
    simu.solver_set_hyperbolic_algorithm(1e-6)
    _clamped_and_pulled(simu, [1e-3], ["y"])
    simu.solve()
    return simu


def _newton() -> simulations.Hyperelastic:
    simu = simulations.Hyperelastic(
        _cracked_plate(ElemType.TRI3), models.hyperelastic.NeoHookean(2, K=5e3)
    )
    _clamped_and_pulled(simu, [0.4, 0.2], ["x", "y"])
    simu.solve()
    return simu


def _inelastic() -> simulations.Inelastic:
    """Yields around the crack, so that the plastic strain is an internal variable that varies."""
    simu = simulations.Inelastic(_cracked_plate(ElemType.TRI3), _plasticity())
    _clamped_and_pulled(simu, [2e-3], ["x"])
    simu.solve()
    return simu


def _monolithic(folder: str = "") -> simulations.IncompressibleHyperelastic:
    """u and p side by side, a saddle point, P2 and P1; saved."""
    simu = incompressible(_cracked_plate(ElemType.TRI6))
    simu.folder = folder
    _clamped_and_pulled(simu, [0.1, 0.05], ["x", "y"])
    simu.solve()
    simu.save_iter()
    return simu


def _pinned() -> simulations.IncompressibleHyperelastic:
    """u prescribed on the whole boundary, so that p is free up to a constant, pinned at one node."""
    mesh = _cracked_plate(ElemType.TRI6)
    simu = incompressible(mesh)
    nodes_boundary = mesh.get_nodes_conditions(
        lambda x, y, z: (x == 0) | (x == 2) | (y == 0) | (y == 1)
    )
    simu.add_dirichlet(
        nodes_boundary,
        [lambda x, y, z: 0.02 * y**2, lambda x, y, z: 0.02 * x**2],
        ["x", "y"],
    )
    simu.solve()
    return simu


def _exact(simu) -> None:
    """Every problem solved by a direct LU, so that a gap to the serial solve is not an iterative tolerance."""
    try:
        simu._solver_set_petsc4py_options("preonly", "lu", "superlu_dist")
    except ValueError:  # this PETSc build has no superlu_dist
        simu._solver_set_petsc4py_options("preonly", "lu", "mumps")


def _phasefield(folder: str = "") -> simulations.PhaseField:
    """Pulled until the damage grows around the crack, in one step, saved."""
    pfm = models.PhaseField(
        _steel(),
        "MIEHE",
        "AT2",
        2.7,
        0.1,
    )
    simu = simulations.PhaseField(_cracked_plate(ElemType.TRI3), pfm, folder)
    _exact(simu)
    _clamped_and_pulled(simu, [8e-3], ["x"])
    simu.solve(1e-8, 50, conv_option=0)
    simu.save_iter()
    return simu


def _thermal(folder: str = "") -> simulations.Thermal:
    """Heated through the crack's side, cooled at x = 2, transient."""
    mesh = _cracked_plate(ElemType.TRI6)
    simu = simulations.Thermal(mesh, models.Thermal(1.0, 2.0), folder)
    _exact(simu)
    simu.rho = 1.5
    simu.solver_set_parabolic_algorithm(0.05)
    nodes_cooled = mesh.get_nodes_conditions(lambda x, y, z: x == 2)
    nodes_heated = mesh.get_nodes_conditions(lambda x, y, z: x < 1.1)
    simu.reset_bc()
    simu.add_dirichlet(nodes_cooled, [0], ["t"])
    simu.add_volume_load(nodes_heated, [lambda x, y, z: 10 * y], ["t"])
    simu.solve()
    simu.save_iter()
    return simu


# forms at module level, so that a saved simulation pickles them
@BiLinearForm
def _laplacian(u: Field, v: Field):
    return u.grad.dot(v.grad)


@LinearForm
def _source(v: Field):
    x, y, _ = v.get_coords()
    return (1 + x * y) * v


def _weakforms(folder: str = "") -> simulations.WeakForms:
    """A Poisson problem written as forms, ∫ ∇u·∇v = ∫ f v, u = 0 at x = 0."""
    mesh = _cracked_plate(ElemType.TRI3)
    weak_forms = models.WeakForms(
        Field(mesh.group_elem, 1), _laplacian, compute_f=_source
    )
    simu = simulations.WeakForms(mesh, weak_forms, folder)
    _exact(simu)
    nodes_clamped = mesh.get_nodes_conditions(lambda x, y, z: x == 0)
    simu.add_dirichlet(nodes_clamped, [0], ["u"])
    simu.solve()
    simu.save_iter()
    return simu


def load_steps(simu: simulations.Inelastic, case: str, steps: Sequence[float]) -> None:
    """`simu` loaded step after step as `case`, each step saved."""
    for step in steps:
        _clamped_and_pulled(simu, [1e-3 * step], ["x"])
        simu.solve()
        simu.save_iter()


def history(
    case: str, folder: str = "", steps: Sequence[float] = (2,)
) -> simulations.Inelastic:
    """A new simulation of `case`, loaded through `steps`."""
    behavior = _plasticity()
    mesh = _cracked_plate(ElemType.TRI3)
    simu = simulations.Inelastic(mesh, behavior, folder=folder)
    load_steps(simu, case, steps)
    return simu


def two_meshes(folder: str = "", lives: list | None = None) -> simulations.Elastic:
    """An order 2 displacement on a TRI3 mesh, then on another, each solved and saved; `lives` collects each saved displacement."""
    meshes = [order_mesh(2) for _ in range(2)]
    simu = simulations.Elastic(meshes[0], _steel(), folder=folder)
    for i, mesh in enumerate(meshes):
        if i > 0:
            simu.mesh = mesh
        _clamped_and_pulled(simu, [1e-3 * (i + 1)], ["x"])
        simu.solve()
        simu.save_iter()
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
    "monolithic": _Case(_monolithic, ["displacement", "pressure", "Svm"]),
    "pinned": _Case(_pinned, ["displacement", "pressure"]),
    "phasefield": _Case(_phasefield, ["displacement", "damage", "Svm", "psip"]),
    "thermal": _Case(_thermal, ["thermal", "thermal_rate"]),
    "weakforms": _Case(_weakforms, ["u"]),
}

# the runs saving their iterations, in the folder given if any
RUNS = {
    "plastic": functools.partial(history, "plastic"),
    "two_meshes": two_meshes,
}


def results_of(simu, case: str) -> dict[str, np.ndarray]:
    """The case's results at nodes, then on elements (`_e`); Svm for a case outside `CASES`."""
    results = {}
    for name in CASES[case].results if case in CASES else ["Svm"]:
        results[name] = simu.result(name)
        results[f"{name}_e"] = simu.result(name, at_nodes=False)
    return results


def iterations_of(simu, case: str) -> dict[str, np.ndarray]:
    """Every array of each saved iteration a script reads: its entries, the case's results at nodes and on elements."""
    iterations = {}
    for i in range(simu.num_iterations):
        for name, value in simu.set_iter(i).items():
            if isinstance(value, np.ndarray):
                iterations[f"{name.replace('/', '|')}@{i}"] = np.asarray(value)
        for name, value in results_of(simu, case).items():
            iterations[f"{name}@{i}"] = value
    return iterations


def fields_of(simu) -> np.ndarray:
    """The unknowns per node, damage after the displacement for PhaseField."""
    mesh = simu.mesh
    fields = [simu._get_u(simu.problem_type).reshape(mesh.num_nodes, -1)]
    if isinstance(simu, simulations.PhaseField):
        fields.append(simu.damage.reshape(mesh.num_nodes, 1))
    return np.hstack(fields)


def _resultants(simu, nodes) -> list[float]:
    """The resultant over `nodes` of each unknown of the main problem."""
    return [
        simu.compute_resultant(simu.get_nodes_dofs(nodes, [unknown]))
        for unknown in simu.get_unknowns(simu.problem_type)
    ]


def scalars_of(simu) -> np.ndarray:
    """Every scalar a script reads, the same on every rank."""
    if isinstance(simu, simulations.Inelastic):
        return np.empty(0)
    scalars = list(simu.results_dict_energy().values())
    if isinstance(
        simu, (simulations.Hyperelastic, simulations.IncompressibleHyperelastic)
    ):
        return np.array([*scalars, simu.result("strain_energy")])
    mesh = simu.mesh
    nodes_clamped = mesh.get_nodes_conditions(lambda x, y, z: x == 0)
    scalars += _resultants(simu, nodes_clamped)
    if isinstance(simu, simulations.PhaseField):
        scalars.append(simu._get_dict_results()["damage_max"])
    if isinstance(simu, simulations.Elastic):
        nodes_pulled = mesh.get_nodes_conditions(lambda x, y, z: x == 2)
        scalars += _resultants(simu, nodes_pulled)
        scalars.append(simu.compute_energy("K", simu.displacement))
        scalars.append(simu.result("strain_energy"))
    return np.array(scalars, dtype=float)


def global_elements(mesh) -> np.ndarray:
    """Global id of each of the rank's elements, in `Result(..., at_nodes=False)` order."""
    (group_elem,) = mesh.get_list_group_elem(mesh.dim)
    return group_elem._global_elements


def _child_solve(case: str) -> dict[str, np.ndarray]:
    """Coordinates then unknowns per node, the scalars, the connectivity and the results of `case`."""
    simu = CASES[case].solve()
    nodes = np.hstack([simu.mesh.coord[:, :2], fields_of(simu)])
    results = results_of(simu, case)
    (group_elem,) = simu.mesh.get_list_group_elem(simu.mesh.dim)
    return dict(
        nodes=nodes, scalars=scalars_of(simu), connect=group_elem.connect, **results
    )


def _child_space(order: str) -> dict[str, np.ndarray]:
    """Coordinates of every node id of the order `order` displacement."""
    mesh = order_mesh(int(order))
    return {"coord": mesh._get_function_space(simulations.Elastic.problem_type).coord}


def _child_iterations(case: str) -> dict[str, np.ndarray]:
    return iterations_of(RUNS[case](), case)


_CHILDREN = {
    "solve": _child_solve,
    "space": _child_space,
    "iterations": _child_iterations,
}


@functools.cache
def serial_run_here(child: str, *args: str) -> dict[str, np.ndarray]:
    """`_CHILDREN[child](*args)` run serially, in a child process, once per session of this rank."""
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


def serial_run(child: str, *args: str) -> dict[str, np.ndarray]:
    """`serial_run_here` on rank 0, broadcast to every rank: collective."""
    run = serial_run_here(child, *args) if mpi.RANK == 0 else None
    return mpi.bcast(run, mpi.COMM)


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


def check_solve(case: str) -> None:
    """`case` solved over the ranks is the serial solve on the rows each rank owns, and its results are the serial rows each rank holds."""
    simu = solved(case)
    mesh = simu.mesh
    nodes = owned_nodes(mesh._get_function_space())
    assert mesh.num_nodes < mpi.reduce_sum(nodes.size, mesh.comm)
    assert mesh.coord.shape == (mesh.num_nodes, 3)
    fields = fields_of(simu)
    assert fields.shape[0] == mesh.num_nodes
    assert simu.result(CASES[case].results[-1]).shape[0] == mesh.num_nodes
    scalars = scalars_of(simu)

    serial = serial_run("solve", case)

    rows = serial["nodes"][mesh.global_nodes[nodes]]
    np.testing.assert_array_equal(rows[:, :2], mesh.coord[nodes, :2])
    scale = np.abs(serial["nodes"][:, 2:]).max()
    assert np.abs(fields[nodes] - rows[:, 2:]).max(initial=0.0) < 1e-6 * scale
    for scalars_rank in mpi.allgather(scalars, mesh.comm):
        np.testing.assert_array_equal(scalars_rank, scalars)
    # a vanishing resultant is round-off of the largest scalar
    atol = 1e-12 * np.abs(serial["scalars"]).max(initial=1.0)
    np.testing.assert_allclose(scalars, serial["scalars"], rtol=1e-6, atol=atol)
    assert_rank_rows(simu, results_of(simu, case), serial)


def check_gather(case: str) -> None:
    """`case` gathered gives rank 0 the serial results."""
    simu = CASES[case].solve()
    comm = simu.mesh.comm
    serial = serial_run("solve", case)

    simu._gather()

    if comm.Get_rank() != 0:
        assert simu.mesh.is_partitioned
        return
    assert not simu.mesh.is_partitioned
    for name, values in results_of(simu, case).items():
        assert_close(values, serial[name], name)


def _ghost_rows_differ(
    comm, global_ids: np.ndarray, owners: np.ndarray, values: np.ndarray
) -> list[int]:
    """Global ids of the rows this rank holds that differ from their owner's row; rows nobody owns (-1) are skipped."""
    gathered = comm.allgather((comm.Get_rank(), global_ids, owners, values))
    owner_rows = {
        int(i): row
        for rank, ids, row_owners, rows in gathered
        for i, owner, row in zip(ids, row_owners, rows)
        if owner == rank
    }
    return [
        int(i)
        for i, owner, row in zip(global_ids, owners, values)
        if owner >= 0 and not np.array_equal(row, owner_rows[int(i)])
    ]


def check_ghost_rows(case: str) -> None:
    """Every ghost row of the solved `case` is its owner's row: unknowns, speeds, accelerations and internal variables."""
    simu = solved(case)
    mesh = simu.mesh
    comm = mesh.comm
    assert comm is not None
    group_main = mesh.group_elem
    node_ids, node_owners = mesh.global_nodes, group_main._node_owners
    assert (node_owners != comm.Get_rank()).any(), "no ghost node on this rank"

    differ = {}
    for problem_type in simu.problem_types:
        for name, get in (
            ("u", simu._get_u),
            ("v", simu._get_v),
            ("a", simu._get_a),
        ):
            rows = get(problem_type).reshape(mesh.num_nodes, -1)
            differ[f"{name}/{problem_type}"] = _ghost_rows_differ(
                comm, node_ids, node_owners, rows
            )
    groups = {
        group_elem.elem_type: group_elem
        for group_elem in simu._get_function_space().get_list_group_elem(mesh.dim)
    }
    for elem_type, fields in simu._state.dict_internals.items():
        group_elem = groups[elem_type]
        for name, array in fields.items():
            rows = np.asarray(array).reshape(group_elem.num_elements, -1)
            differ[f"internal/{group_elem.elem_type.name}/{name}"] = _ghost_rows_differ(
                comm,
                group_elem._global_elements,
                group_elem._element_owners,
                rows,
            )
    differ = {k: v for k, v in differ.items() if v}
    assert not differ, differ


def assert_iterations_equal(read: dict, serial: dict) -> None:
    assert read.keys() == serial.keys()
    for name, expected in serial.items():
        assert_close(read[name], expected, name)


def assert_rank_rows(simu, values: dict, serial: dict, suffix: str = "") -> None:
    """`values`, by result name, are the serial rows the rank holds, ghosts included."""
    mesh = simu.mesh
    for name, value in values.items():
        whole = serial[f"{name}{suffix}"]
        rows = global_elements(mesh) if name.endswith("_e") else mesh.global_nodes
        expected = whole.reshape(-1, value.size // rows.size)[rows]
        assert_close(value.reshape(expected.shape), expected, f"{name}{suffix}", whole)


if __name__ == "__main__":
    path, child, *args = sys.argv[1:]
    np.savez(path, **_CHILDREN[child](*args))
