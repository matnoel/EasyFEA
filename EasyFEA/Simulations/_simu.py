# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import os
from abc import ABC, abstractmethod
import inspect
import pickle
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from typing import Any, Callable, Iterator
import numpy as np
from scipy import sparse
import textwrap
from functools import cache

from ..__about__ import __version__

# utilities
from ..utilities import paths, terminal, Tic, _params, _types
from ..utilities._cache import (
    CACH_NAME,
    clear_cached_computed_values,
)
from ..utilities._observers import Observable, _IObserver
from ..utilities import mpi

# fem
from ..fem import (
    ElemType,
    Mesh,
    load_mesh,
    _GroupElem,
    FeArray,
    BoundaryCondition,
    LagrangeCondition,
    MatrixType,
)
from ..fem._function_space import _FunctionSpace

# materials
from ..Models import _IModel

# simu
from .Problem._problem_type import ProblemType, _As_problemTypes
from . import _iterations
from ._state import ROLES, Role, SimuState
from .Problem._terms import (
    _MATRICES,
    Term,
    Integrate_terms,
    _Slot_blocks,
    _Contribution,
)
from .Problem._dof_layout import DofLayout, _Field_size
from .Problem._problem import Problem
from .TimeSchemes import _TimeScheme, Elliptic, Parabolic, Hyperbolic
from ..Solvers import (
    SolverType,
    ResolType,
    Backend,
    NonlinearStrategy,
)
from ..Solvers._backends import CAN_USE_PYPARDISO, Get_backend, _Get_PETSc


UnknownValues = dict[ProblemType, _types.FloatArray]
"""Each problem type's raw unknown (the time scheme's `u`, `v` or `a`): the solve's iterate for the solved fields, the committed value for the others."""


# ----------------------------------------------
# _Simu
# ----------------------------------------------
class _Simu(_IObserver, _params.Updatable, ABC):
    r"""
    The following classes inherit from the parent class _Simu:
        - Elastic
        - HyperElastic
        - IncompressibleHyperElastic
        - InElastic
        - PhaseField
        - Beam
        - Thermal
        - WeakForms

    To create new simulation classes, you can take inspiration from existing implementations.\n
    Make sure to follow this interface.\n
    The Thermal class is relatively simple and can serve as a good starting point.\n
    See `Simulations/_thermal.py` for more details.

    To use the interface/inheritance, 3 methods and the class attributes ``problemTypes`` and ``dofFields`` need to be defined.

    General:
    --------

        - problemTypes = (U,)

        The problems the simulation solves, the first being its default ``problemType``.

        - def Get_unknowns(self, problemType=None) -> list[str]:

        The unknowns of each problem type, one per degree of freedom (dof) of a node: ``Get_dof_n`` is their number.

    Solve:
    ------

        - def Get_terms(self, x: UnknownValues, problemType=None) -> list[Term]:

        These functions describe the matrix system :math:`\Krm \, \mathrm{u} + \Crm \, \vrm + \Mrm \, \arm = \Frm`, which `_Simu` then assembles.

    Iterations:
    -----------

        - dofFields = {U: ("displacement", "speed", "accel")}

        The names of each problem type's fields in a saved iteration, by role: u, then v and a when the simulation has them. `Save_Iter` stores the roles the algorithm integrates (elliptic u, parabolic u and v, hyperbolic u, v and a), `Set_Iter` restores them, a role not saved as zero. The names are the keys of `Get_results`.

        - def _Trial_internals(self) -> dict[_GroupElem, dict[str, FeArray]]:

        - _externalNames

        Optional, none by default: the internal variables per group the current solution reaches, and the names of the external variables `Set_external` accepts. `_Commit_Internal_and_External_states` makes the trial internal variables and the external variables set the committed ones of `_state` at the end of a converged `Solve`; `Save_Iter` stores the committed ones, `Set_Iter` restores copies.

    Results:
    --------

        - def Results_nodeFields_elementFields(self, details=False) -> tuple[list[str], list[str]]:

        The results displayed in paraview.

        - def Results_Available(self) -> list[str]:

        - def _Result(self, result: str, nodeValues=True) -> float | _types.FloatArray:

        Optional: by default the dof-field results — each name of ``dofFields`` the time scheme integrates, then ``<name>_norm`` and ``<role><unknown>`` (``ux``, ``vy``) when a node carries several dofs — and ``displacement_matrix``. A subclass extends them, ``[*super().Results_Available(), ...]``, and ends `_Result` with ``return super()._Result(result, nodeValues)``. `_Result` reads the current state only: the base `Result` checks the name and reads a past iteration inside `_Iter_Visit`.

        - def Results_Iter_Summary(self) -> tuple[list[int], list[tuple[str, _types.FloatArray]]]:

        - def Results_dict_Energy(self) -> dict[str, float]:

        - def Results_displacement_matrix(self) -> _types.FloatArray:

        Optional: no summary, no energy and a zero displacement by default.
    """

    __indexMesh: int
    __mesh: Mesh
    __list_results: list[_iterations.Entry]
    __state: SimuState
    __dict_rankMeshes: dict[int, list[Mesh]]
    """By mesh index, every rank's mesh of a run saved over the ranks, read serially; never pickled."""
    __dict_problem: dict[tuple[ProblemType, ...], Problem] = {}
    """By fields, their `Problem`; replaced, never written in place."""
    _resolution: ResolType | None = None
    """overrides the resolution, r2 with Lagrange conditions else r1; for tests"""

    # ----------------------------------------------
    # Abstract method
    # ----------------------------------------------

    problemTypes: tuple[ProblemType, ...]
    """the problems the simulation solves, set on the class so that they are known before any instance; the first is its default"""

    problemType: ProblemType
    """the simulation's default problem type, the first of ``problemTypes``"""

    dofFields: dict[ProblemType, tuple[str, ...]]
    """each problem type's dof fields as named in a saved iteration, by role: u, then v and a when the simulation has them"""

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if "problemTypes" in cls.__dict__:
            cls.problemType = cls.problemTypes[0]

    def _Get_monolithic_problems(self) -> list[tuple[ProblemType, ...]]:
        """Problems solved as one system each, in solve order: one per problem type by default, several fields side by side ``[u | p]`` when their equations couple."""
        return [(problemType,) for problemType in self.problemTypes]

    def __Get_monolithic_problemTypes(
        self, problemType: ProblemType | tuple[ProblemType, ...] | None = None
    ) -> tuple[ProblemType, ...]:
        """The problem types of the monolithic problem holding `problemType` (default the simulation's) or given as its problem types."""
        if problemType is None:
            problemType = self.problemType
        problems = self._Get_monolithic_problems()
        for problemTypes in problems:
            if problemType == problemTypes or problemType in problemTypes:
                return problemTypes
        raise ValueError(
            f"{problemType} is not a problem of this simulation {problems}."
        )

    def __Get_problem(
        self, problemType: ProblemType | tuple[ProblemType, ...] | None = None
    ) -> Problem:
        """The `Problem` of the monolithic problem holding `problemType` (default the simulation's), or of exactly the fields given as a tuple; kept until the mesh changes or it gains or loses a nonlinear strategy."""
        problemTypes = (
            problemType
            if isinstance(problemType, tuple)
            else self.__Get_monolithic_problemTypes(problemType)
        )
        isNonLinear = problemTypes in self.__dict_strategy
        problem = self.__dict_problem.get(problemTypes)
        if problem is None or problem.isNonLinear != isNonLinear:
            if problem is not None:
                problem.Free()
            problem = Problem(self, problemTypes, isNonLinear)
            self.__dict_problem = {**self.__dict_problem, problemTypes: problem}
        return problem

    @abstractmethod
    def Get_unknowns(self, problemType: ProblemType | None = None) -> list[str]:
        """Returns a list of unknowns available in the simulation."""

    def Get_dof_n(self, problemType: ProblemType | None = None) -> int:
        """Returns the number of degrees of freedom per node: one per unknown."""
        return len(self.Get_unknowns(problemType))

    def _Get_FunctionSpace(
        self, problemType: ProblemType | None = None
    ) -> _FunctionSpace:
        """Function space of the problem type's field, held by the mesh."""
        if problemType is None:
            problemType = self.problemType
        return self.mesh._get_function_space(problemType)

    def Calc_Energy(
        self,
        slot: str,
        x: _types.FloatArray,
        problemType: ProblemType | tuple[ProblemType, ...] | None = None,
        dofs: _types.IntArray | None = None,
    ) -> float:
        """Energy `1/2 xᵀ X x`, X the `slot` summed from the contributions (`"K"` strain, `"M"` kinetic), over the owned `dofs`; collective on `mesh.comm`."""
        if slot not in ("K", "C", "M"):
            raise ValueError(f"slot must be 'K', 'C' or 'M', not {slot!r}.")
        problem = self.__Get_problem(problemType)
        if dofs is None:
            dofs = self.Get_dofs(problem.problemTypes)
        fields = tuple(x if s == slot else None for s in _MATRICES)
        product = problem.Get_product(fields)
        energy = 0.5 * x[dofs] @ product[dofs]
        return mpi.reduce_sum(energy, self.mesh.comm)

    def __Get_reaction(self, problem: Problem, slots: str | None) -> _types.FloatArray:
        """Internal force of the slots (default the scheme's), complete on owned rows only."""
        if problem.isNonLinear:
            raise NotImplementedError
        if slots is None:
            roles = self.timeScheme.roles
            slots = "K" + "C" * ("v" in roles) + "M" * ("a" in roles)
        fields = tuple(
            self.__state.Get_dofsValues(role, problem.problemTypes)
            if slot in slots
            else None
            for role, slot in zip(ROLES, _MATRICES)
        )
        return problem.Get_product(fields)

    def Calc_Reaction(
        self,
        dofs: _types.IntArray | None = None,
        problemType: ProblemType | None = None,
        slots: str | None = None,
    ) -> np.ndarray:
        """Internal force `K u + C v + M a` at `dofs` over the scheme's slots or the given `slots` (e.g. `"K"`), `F` not subtracted; under MPI the rank's rows."""
        problem = self.__Get_problem(problemType)
        reaction = self.__Get_reaction(problem, slots)
        if dofs is None:
            dofs = np.arange(reaction.size)
        reaction[~problem.dofLayout._owned_mask()] = 0.0
        # a ghost row from its owner
        problem.system._scatter_forward(reaction, self.mesh.comm)
        return reaction[dofs]

    def Calc_Resultant(
        self,
        dofs: _types.IntArray,
        problemType: ProblemType | None = None,
        slots: str | None = None,
    ) -> float:
        """Sum of :meth:`Calc_Reaction` over `dofs`, each dof once over the ranks; collective on `mesh.comm`."""
        problem = self.__Get_problem(problemType)
        reaction = self.__Get_reaction(problem, slots)
        is_owned = problem.dofLayout._owned_mask()
        dofs = np.asarray(dofs, dtype=int)
        resultant = float(np.sum(reaction[dofs[is_owned[dofs]]]))
        return mpi.reduce_sum(resultant, self.mesh.comm)

    def __Solver_Get_lb_ub(
        self, problemType: ProblemType | tuple[ProblemType, ...]
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        """:py:meth:`Get_lb_ub` of each field of the problem, end to end."""
        bounds = [
            self.Get_lb_ub(problemType) for problemType in _As_problemTypes(problemType)
        ]
        lb = np.concatenate([lb for lb, _ in bounds])
        ub = np.concatenate([ub for _, ub in bounds])
        return lb, ub

    @abstractmethod
    def Get_terms(
        self, x: UnknownValues, problemType: ProblemType | None = None
    ) -> list[Term]:
        r"""Returns the operator terms building this simulation's local matrix system at the trial solution `x`.

        A simulation describes itself as a list rather than a group loop::

            def Get_terms(self, x, problemType=None):
                return [Term("K", operators.bilinear.grad_u_grad_v, coef=self.thermalModel.k)]

        Subclasses compose with ``super().Get_terms(x, problemType) + [...]``, the only way to extend assembly. Return ``[]`` when another problem's term fills this equation's rows.
        """
        return []

    # Iterations

    def Save_Iter(self, iter: dict[str, Any] | None = None) -> None:
        """Saves the current state as a new iteration, in memory or in `folder`, with the entries of `iter` (never mutated) as scalars; an array among them raises."""
        extras = {} if iter is None else iter
        arrays = [k for k, v in extras.items() if isinstance(v, np.ndarray)]
        assert not arrays, (
            f"Save_Iter stores no user arrays ({arrays}): declare them as the simulation's dof fields, internal or external variables"
        )
        state = self.__state
        saved = state.Saved(self.dofFields, self.timeScheme.roles, self._externalNames)
        scalars = {**extras, "indexMesh": self.__indexMesh, **state.dict_iterRecord}
        comm = self.mesh.comm
        _iterations.Append(
            self.__list_results,
            saved,
            scalars,
            self.folder,
            comm,
        )
        self.__Niter += 1
        self.__isMeshSaved = True

    def Get_results(self, iter: int = -1) -> dict:
        """Return the iteration dict at index ``iter``, under flat keys (dof field names, ``internal/<elemType>/<name>``, ``external/<name>``, scalars), loading from disk if pickled. Pure read — no mutation of simulation state (use :meth:`Set_Iter` for that); collective on a partitioned mesh."""
        return self.__Results(*self.__Read(iter))

    def _Get_results_scalars(self, iter: int = -1) -> dict[str, Any]:
        """The scalars of the saved iteration `iter`, from memory; on rank 0 only under MPI."""
        return _iterations.Get_scalars(self.__list_results, iter, None)

    def Set_Iter(self, iter: int = -1) -> dict:
        """Sets the simulation to the saved iteration `iter` (the last by default), dropping every problem's contributions, and returns its entries, as `Get_results`; collective on a partitioned mesh."""
        saved, scalars = self.__Read(iter)
        indexMesh = scalars["indexMesh"]
        if indexMesh != self.__indexMesh:
            self.__Update_mesh(indexMesh)
            self.__indexMesh = indexMesh
        self.__isMeshSaved = True
        record = {
            name: scalars.get(name, v)
            for name, v in self.__state.dict_iterRecord.items()
        }
        self.__state = saved.Restored(record)
        self.need_update()
        return self.__Results(saved, scalars)

    def __Results(self, saved: SimuState, scalars: dict[str, Any]) -> dict[str, Any]:
        """`saved` and `scalars` under the flat keys of `Get_results`."""
        roles = tuple(saved.dict_dofsValues)
        return {**saved.Results(self.dofFields, roles), **scalars}

    def __Read(self, iter: int) -> tuple[SimuState, dict[str, Any]]:
        """A copy of the state saved at `iter`, on the rank's mesh of its index, and its scalars; assembled from every rank's when saved over the ranks and read serially."""
        entries = self.__list_results
        scalars = _iterations.Get_scalars(entries, iter, self.mesh.comm)
        index = scalars["indexMesh"]
        mesh = self.__Get_mesh(index)
        if mesh.is_partitioned or _iterations.Ranks(entries, iter) is None:
            saved = _iterations.Get_local(
                entries,
                iter,
                self.folder,
                mesh.comm,
                self.__Sizes(mesh),
            )
        else:
            states = _iterations.Get_rankStates(entries, iter, self.folder)
            rankMeshes = self.__Get_rankMeshes(iter, index)
            saved = SimuState.Assembled(
                list(zip(states, rankMeshes)), mesh, self.__Get_dof_n_dict()
            )
        return saved, scalars

    def __Get_rankMeshes(self, iter: int, index: int) -> list[Mesh]:
        """Every rank's mesh of index `index`, over which the iteration `iter` was saved; read once."""
        if index not in self.__dict_rankMeshes:
            path = paths.join("Meshes", f"mesh{index}.pickle")
            rank_paths = _iterations.Rank_paths(
                self.__list_results, iter, self.folder, path
            )
            self.__dict_rankMeshes[index] = [load_mesh(p) for p in rank_paths]
        return self.__dict_rankMeshes[index]

    def __Get_dof_n_dict(self) -> dict[ProblemType, int]:
        """The unknowns per node of each problem type of the simulation."""
        return {
            problemType: self.Get_dof_n(problemType)
            for problemType in self.problemTypes
        }

    def __Sizes(self, mesh: Mesh) -> _iterations.Sizes:
        """The rows a saved state holds on `mesh`."""
        groups = mesh.get_list_group_elem(mesh.dim)
        spaceGroups = mesh._get_function_space(self.problemType).get_list_group_elem(
            mesh.dim
        )
        return _iterations.Sizes(
            {
                problemType: mesh._get_function_space(problemType).num_nodes
                * self.Get_dof_n(problemType)
                for problemType in self.problemTypes
            },
            {g.elem_type: g.num_elements for g in (*groups, *spaceGroups)},
            mesh._get_function_space().num_nodes,
        )

    def __Get_mesh(self, index: int) -> Mesh:
        """The mesh of index `index`, loaded from `folder` once saved, shared by the ranks as the current one."""
        if index == self.__indexMesh:
            return self.__mesh
        mesh = self.__listMesh[index]
        if isinstance(mesh, str):
            mesh = load_mesh(paths.join(self.folder, mesh))
            mesh.is_partitioned = self.mesh.is_partitioned
        return mesh

    def __Write_mesh(self) -> None:
        """Writes the current mesh to ``folder/Meshes/``, a rank's partition to ``folder/Rank{r}/Meshes/``, once per mesh index, where the iterations saved on it find it; nothing without a folder."""
        if self.folder == "" or not self.__listMesh:
            return
        index = self.__indexMesh
        if isinstance(self.__listMesh[index], str):
            return
        comm = self.mesh.comm
        root = "" if comm is None else f"Rank{comm.Get_rank()}"
        path = paths.join(root, "Meshes", f"mesh{index}.pickle")
        self.mesh._dump(paths.join(self.folder, path, mkdir=True))
        self.__listMesh[index] = path

    @contextmanager
    def _Iter_Visit(self) -> Iterator[None]:
        """Binds every attribute back on exit, so that a `Set_Iter` inside only reads; exact as long as nothing is written in place. Runs with an empty problem set: those built inside are dropped unfreed, the live solvers never freed."""
        live = dict(self.__dict__)
        self.__dict_problem = {}
        try:
            yield
        finally:
            self.__dict__.clear()
            self.__dict__.update(live)

    # Results

    def Results_Available(self) -> list[str]:
        """Returns a list of available results in the simulation: the dof-field results and ``displacement_matrix``; a subclass extends it."""
        return [*self.__Dof_results(), "displacement_matrix"]

    def __Dof_results(self) -> dict[str, tuple[ProblemType, Role, str | None]]:
        """Each dof-field result → (problem type, role, unknown): unknown None for the field, ``"_norm"`` for its norm."""
        results: dict[str, tuple[ProblemType, Role, str | None]] = {}
        for problemType, names in self.dofFields.items():
            unknowns = self.Get_unknowns(problemType)
            for role, name in zip(ROLES, names):
                if role not in self.timeScheme.roles:
                    continue
                results[name] = (problemType, role, None)
                if len(unknowns) > 1:
                    results[f"{name}_norm"] = (problemType, role, "_norm")
                    for unknown in unknowns:
                        results[f"{role}{unknown}"] = (problemType, role, unknown)
        return results

    def Result(
        self, result: str, nodeValues: bool = True, iter: int | None = None
    ) -> _types.FloatArray | float:
        """Returns the result. Use Results_Available() to know the available results; at ``iter``, read with the simulation put back where it was.

        Examples
        --------
        For elastic simulation.

        >>> simu.Results_Available()   # list valid option strings

        Von Mises stress ():

        >>> svm = simu.Result("Svm", nodeValues=False)  # shape (Ne,)

        Node-interpolated von Mises stress:

        >>> svm = simu.Result("Svm")  # shape (Nn,)

        Result at a specific past iteration:

        >>> u5 = simu.Result("displacement_norm", iter=5)
        """
        if iter is not None:
            with self._Iter_Visit():
                self.Set_Iter(iter)
                return self.Result(result, nodeValues)

        available = self.Results_Available()
        if result not in available:
            raise ValueError(
                f"'{result}' is not a result of {type(self).__name__}: {available}."
            )

        return self._Result(result, nodeValues)

    def _Result(
        self, result: str, nodeValues: bool = True
    ) -> _types.FloatArray | float:
        """The available `result` of the current state, at nodes or elements: here the dof-field results and ``displacement_matrix``, a subclass handling its own first."""
        dofResults = self.__Dof_results()
        if result == "displacement_matrix":
            values = self.Results_displacement_matrix()
        elif result in dofResults:
            problemType, role, unknown = dofResults[result]
            unknowns = self.Get_unknowns(problemType)
            values = self._Get_FunctionSpace(problemType).get_mesh_values(
                self.__state.Get_dofsValues(role, problemType),
                len(unknowns),
            )
            if unknown is None:
                values = values.ravel()
            elif unknown == "_norm":
                values = np.linalg.norm(values, axis=1)
            else:
                values = values[:, unknowns.index(unknown)]
        else:
            raise NotImplementedError(
                f"{type(self).__name__} lists '{result}' but does not compute it."
            )
        return self.Results_Reshape_values_n(values, nodeValues)

    def Results_Iter_Summary(
        self,
    ) -> tuple[list[int], list[tuple[str, _types.FloatArray]]]:
        """Returns the values to be displayed in Plot_Iter_Summary, none by default."""
        return [], []

    def Results_dict_Energy(self) -> dict[str, float]:
        """Returns a dictionary containing the names and values of the calculated energies, none by default."""
        return {}

    def Results_displacement_matrix(self) -> _types.FloatArray:
        """Returns displacements as a matrix [dx, dy, dz] (Nn,3), zero by default."""
        Nn = self.mesh.num_nodes
        return np.zeros((Nn, 3))

    @abstractmethod
    def Results_nodeFields_elementFields(
        self, details=False
    ) -> tuple[list[str], list[str]]:
        """Returns lists of nodesFields and elementsFields displayed in paraview."""

    # ----------------------------------------------
    # core functions
    # ----------------------------------------------

    def _Check_dofs(self, problemType: ProblemType, unknowns: list) -> None:
        """Checks whether the specified unknowns are available for the problem."""
        dofs = self.Get_unknowns(problemType)
        for d in unknowns:
            assert d in dofs, f"{d} is not in {dofs}"

    def __Check_problemTypes(self, problemType: ProblemType) -> None:
        """Checks whether this type of problem is available through the simulation."""
        assert problemType in self.problemTypes, (
            f"This type of problem is not available in this simulation ({self.problemTypes})"
        )

    def _Check_dim_mesh_material(self) -> None:
        """Checks that the material dim matches the mesh dim."""
        dim = self.__model.dim
        assert dim == self.__mesh.dim and dim == self.__mesh.in_dim, (
            "Material and mesh must share the same dimensions and belong to the same space."
        )

    def __str__(self) -> str:
        """Returns a string representation of the simulation; "" off rank 0."""

        if mpi.RANK != 0:
            return ""

        text = terminal.section("Mesh", False)
        text += "\n" + str(self.mesh)  # type: ignore

        text += terminal.section("Model", False)
        text += "\n" + str(self.model)

        text += "\n\nsolver:"

        if self.solver == SolverType.petsc:
            problems = self._Get_monolithic_problems()
            for problemTypes in problems:
                kspType, pcType, solverType = self._Solver_Get_PETSc4Py_Options(
                    problemTypes
                )
                if len(problemTypes) > 1 or len(problems) > 1:
                    names = ", ".join(problemTypes)
                    text += f"\n({names}) {kspType}, {pcType}, {solverType}"
                else:
                    text += f" {kspType}, {pcType}, {solverType}"
        else:
            text += str(self.solver)

        results = self.Results_Get_Iteration_Summary()
        if results and not self.isgathered:
            warning = "Warning: values of rank 0's partition, ghosts included. For the whole mesh: simu._gather() or Save(..., gather=True)."
            results = warning + "\n" + textwrap.dedent(results)

        # a section left unspecified by the simulation is dropped
        for title, summary in (
            ("Boundary Conditions", self.Results_Get_Bc_Summary()),
            ("Results", results),
        ):
            if summary:
                text += terminal.section(title, False)
                text += "\n" + textwrap.dedent(summary)

        text += terminal.section("TicTac", False)

        if Tic.n_tic() > 0:
            text += Tic.resume(False)

        return text

    def __init__(
        self, mesh: Mesh, model: _IModel, folder: str = "", verbosity: bool = True
    ):
        """Creates a simulation.

        Parameters
        ----------
        mesh : Mesh
            The mesh used.
        model : _IModel
            The model used.
        folder: str, optional
            save folder, by default "".
        verbosity : bool, optional
            If True, the simulation can write in the terminal. Defaults to True.
        """

        if verbosity:
            terminal.section("Simulation")

        self.__model = model

        self.__NindexMesh: int = -1
        """Current mesh index in self.__listMesh"""
        self.__listMesh: list[str | Mesh] = []
        """Each mesh index's mesh, or its file in `folder` once written."""

        self.folder = folder

        self.__dim: int = model.dim
        """Simulation dimension."""

        self.__Niter = 0
        self.__list_results = []
        """Saved iterations, see :data:`_iterations.Entry`."""
        self.__state = SimuState.Initial({}, {})
        self.__dict_rankMeshes = {}

        self.mesh = mesh

        self.rho = 1.0

        self._Check_dim_mesh_material()

        self._verbosity: bool = verbosity
        """The simulation can write in the terminal"""

        self.__timeScheme: _TimeScheme = Elliptic()

        self.__dict_strategy: dict[tuple[ProblemType, ...], NonlinearStrategy] = {}
        """Nonlinear strategy of each nonlinear monolithic problem; one absent is linear."""

        # Solver used
        self.__dict_solver: dict[tuple[ProblemType, ...], SolverType] = {}
        """Solver of a monolithic problem overriding `solver`; kept across mesh changes."""
        if mpi.SIZE > 1:
            if _Get_PETSc() is None:
                raise ModuleNotFoundError(
                    "You must install petsc4py in order to run a simulation in parallel."
                )
            self.solver = SolverType.petsc
        elif CAN_USE_PYPARDISO:
            self.solver = SolverType.pypardiso
        elif _Get_PETSc() is not None:
            self.solver = SolverType.petsc
        else:
            self.solver = SolverType.scipy

        # petsc4py options; unset problem types get their defaults on first read.
        self.__dict_solver_petsc4py_options: dict[
            tuple[ProblemType, ...], tuple[str, str, str]
        ] = {}

        self.Bc_Init()

        # simulation will look for material and mesh modifications
        model._add_observer(self)
        mesh._add_observer(self)

    @property
    def model(self) -> _IModel:
        """model used"""
        return self.__model

    rho = _params.PositiveParameter()
    """mass density"""

    def __Get_moments(self) -> _types.FloatArray:
        """Mass, then its first moment along x, y, z. Collective on `mesh.comm`."""
        moments = self.mesh._sum_on_owned_elements_e(
            [
                groupElem._get_moments_e(self.rho)
                for groupElem in self.mesh.get_list_group_elem()
            ]
        )
        return moments * self.model.thickness if self.dim == 2 else moments

    @property
    def mass(self) -> float:
        """Mass of the simulated body. Collective on `mesh.comm`."""
        if self.dim == 1:
            return None  # type: ignore [return-value]
        return float(self.__Get_moments()[0])

    @property
    def center(self) -> _types.FloatArray:
        """Center of mass / barycenter / inertia center. Collective on `mesh.comm`."""

        if self.dim == 1:
            return None  # type: ignore [return-value]

        moments = self.__Get_moments()
        return moments[1:] / moments[0]

    # ----------------------------------------------
    # Solutions
    # ----------------------------------------------

    @property
    def folder(self) -> str:
        return self.__folder

    @folder.setter
    def folder(self, value: str) -> None:
        assert isinstance(value, str)
        if value != "" and not paths.exists(value):
            os.makedirs(value, exist_ok=True)
        self.__folder = value
        self.__Write_mesh()

    @property
    def Niter(self) -> int:
        """Number of iterations"""
        return self.__Niter

    def _Get_u_n(
        self, problemTypes: ProblemType | tuple[ProblemType, ...]
    ) -> _types.FloatArray:
        """A copy of the dof values of `problemTypes`, end to end."""
        return self.__state.Get_dofsValues("u", problemTypes)

    def _Get_v_n(
        self, problemTypes: ProblemType | tuple[ProblemType, ...]
    ) -> _types.FloatArray:
        """A copy of the speeds of `problemTypes`, end to end."""
        return self.__state.Get_dofsValues("v", problemTypes)

    def _Get_a_n(
        self, problemTypes: ProblemType | tuple[ProblemType, ...]
    ) -> _types.FloatArray:
        """A copy of the accelerations of `problemTypes`, end to end."""
        return self.__state.Get_dofsValues("a", problemTypes)

    def _Get_load_n(
        self, problemTypes: ProblemType | tuple[ProblemType, ...]
    ) -> _types.FloatArray | None:
        """The external load the dof values of `problemTypes` were solved under, end to end; None if one is unknown (no step yet, or its values set since)."""
        return self.__state.Get_solvedLoad(problemTypes)

    # This method is overloaded in PhaseFieldSimu
    def Get_lb_ub(
        self, problemType: ProblemType
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        """Returns the lower bound and upper bound."""
        return np.array([]), np.array([])

    # Properties
    @property
    def timeScheme(self) -> _TimeScheme:
        """The time scheme solves use, set by the `Solver_Set_*_Algorithm` methods."""
        return self.__timeScheme

    @property
    def inDim(self) -> int:
        list_dof_n = [
            min(self.Get_dof_n(problemType), 3) for problemType in self.problemTypes
        ]
        inDim = np.max([self.mesh.in_dim, *list_dof_n])
        return inDim

    @property
    def mesh(self) -> Mesh:
        """simulation's mesh. Edited in place (`translate`, `coord`) once an iteration is saved on it, it becomes a new mesh index when `folder` is set, the saved iterations keeping the geometry they were saved on; without a folder, they see the edit."""
        return self.__mesh

    @mesh.setter
    def mesh(self, mesh: Mesh):
        if isinstance(mesh, Mesh):
            # For all old meshes, delete the matrices
            listMesh: list[Mesh] = self.__listMesh
            [m._reset_matrix() for m in listMesh if isinstance(m, Mesh)]  # type: ignore [func-returns-value]

            # set mesh
            self.__NindexMesh += 1
            self.__indexMesh = self.__NindexMesh
            self.__listMesh.append(mesh)
            self.__mesh = mesh
            self.__isMeshSaved = False

            self.__Forget_mesh()
            mesh._add_observer(self)

            self.Bc_Init()
            sizes = {
                problemType: _Field_size(self, problemType)
                for problemType in self.problemTypes
            }
            self.__state = SimuState.Initial(sizes, self.__state.dict_iterRecord)
            self.__Write_mesh()

    @property
    def Nmesh(self) -> int:
        return len(self.__listMesh)

    @property
    def isgathered(self) -> bool:
        """Whether the simulation holds the complete global mesh."""
        return not self.mesh.is_partitioned

    def _gather(self):
        """Gives rank 0 the whole mesh and the current state placed by global id: u, v, a of each problem type, the internal and nodal external variables, the heterogeneous parameters and the iterations kept in memory; rank 0 becomes a serial simulation, the other ranks keep their partition. Collective."""
        # rank 0 already whole: every rank leaves together
        if mpi.SIZE == 1 or mpi.bcast(self.isgathered, mpi.COMM):
            return

        # rank 0 turns serial: its solvers on the world comm are freed while every rank is here
        self.__Free_solvers()

        comm = self.mesh.comm
        self.__Assemble(lambda get: mpi.gather(get(self), comm))

    def _Assemble_ranks(self, simus: list["_Simu"]) -> None:
        """Turns this simulation whole from `simus`, every rank's of a run saved over the ranks, itself rank 0's."""
        self.__Assemble(lambda get: [get(simu) for simu in simus])

    def __Assemble(
        self, collect: Callable[[Callable[["_Simu"], Any]], list | None]
    ) -> None:
        """Turns the simulation whole, serial, from every rank's: `collect(get)` lists `get(simu)` of every rank's simulation on rank 0, None on the others, which keep their partition. One item at a time, collective as `collect` is."""
        list_rankItems = [
            collect(lambda simu: simu.__Get_mesh_item(i)) for i in range(self.Nmesh)
        ]
        states = collect(lambda simu: simu.__state)
        parameters = collect(lambda simu: simu.__Element_parameters())
        if states is not None and parameters is not None:
            self.__dict_rankMeshes = {
                i: [self.__Mesh_of_item(item) for item in rankItems]
                for i, rankItems in enumerate(list_rankItems)
                if rankItems is not None
            }
            for i, rankMeshes in self.__dict_rankMeshes.items():
                parts = [mesh._owned_part() for mesh in rankMeshes]
                mesh = Mesh._assembled(parts, self.mesh.verbosity)
                mesh._reset_matrix()
                self.__listMesh[i] = mesh
            self.__mesh = self.__listMesh[self.__indexMesh]
            self.Bc_Init()
            self.__Forget_mesh()

            rankMeshes = self.__dict_rankMeshes[self.__indexMesh]
            placed = SimuState.Assembled(
                list(zip(states, rankMeshes)), self.mesh, self.__Get_dof_n_dict()
            )
            self.__state = replace(
                placed.Restored(self.__state.dict_iterRecord),
                dict_nextExternals=placed.dict_nextExternals,
            )
            self.need_update()

            for p, (owner, name) in enumerate(self.__Parameters()):
                values = [rankValues[p] for rankValues in parameters]
                if all(value is not None for value in values):
                    value = _Simu.__Placed_per_element(values, rankMeshes, self.mesh)
                    setattr(owner, name, value)

        # one by one, each a message of its own
        entries = self.__list_results
        for index in _iterations.Memory(entries):
            states = collect(
                lambda simu: _iterations.Get_memory(simu.__list_results, index)
            )
            if states is not None:
                indexMesh = _iterations.Get_scalars(entries, index, None)["indexMesh"]
                rankMeshes = self.__dict_rankMeshes[indexMesh]
                whole = SimuState.Assembled(
                    list(zip(states, rankMeshes)),
                    self.__Get_mesh(indexMesh),
                    self.__Get_dof_n_dict(),
                )
                _iterations.Set_whole(entries, index, whole)

    def __Get_mesh_item(self, index: int) -> "str | tuple":
        """The mesh of index `index`: its file in `folder` once written, else its data (`Mesh._get_data`)."""
        item = self.__listMesh[index]
        return item if isinstance(item, str) else item._get_data()

    def __Mesh_of_item(self, item: "str | tuple") -> Mesh:
        """The mesh `__Get_mesh_item` gave, detached."""
        if isinstance(item, str):
            return load_mesh(paths.join(self.folder, item))
        return Mesh._from_data(item)

    def __Element_parameters(self) -> list[np.ndarray | None]:
        """Each parameter's value when one per element of the mesh, None otherwise; raises on one per node."""
        mesh = self.mesh
        values: list[np.ndarray | None] = []
        for owner, name in self.__Parameters():
            value = vars(owner)[name]
            if np.ndim(value) > 0 and len(value) == mesh.num_elements:
                values.append(np.asarray(value))
            elif np.ndim(value) > 0 and len(value) == mesh.num_nodes:
                raise NotImplementedError(
                    f"{type(owner).__name__}.{name} has one value per node: _gather places per-element parameters only."
                )
            else:
                values.append(None)
        return values

    def __Parameters(self) -> list[tuple[object, str]]:
        """The parameters of the simulation and of every model it reaches through attributes, as (owner, name)."""
        owners: list[object] = [self]
        for owner in owners:
            for value in vars(owner).values():
                if isinstance(value, _IModel) and all(value is not o for o in owners):
                    owners.append(value)
        return [
            (owner, name)
            for owner in owners
            for name in vars(owner)
            if isinstance(
                inspect.getattr_static(type(owner), name, None), _params._Parameter
            )
        ]

    @property
    def dim(self) -> int:
        """simulation's dimension"""
        return self.__dim

    @property
    def thickness(self) -> float:
        """Out-of-plane thickness in 2D, 1 otherwise. Operators integrate over the element's own dimension, so every 2D contribution is scaled by this once, in :func:`~EasyFEA.Simulations.Problem._terms.Integrate_terms`."""
        return self.model.thickness if self.dim == 2 else 1.0

    def __Update_mesh(self, index: int) -> None:
        """Updates the mesh for the specified iteration.

        Parameters
        ----------
        index : int
            The mesh index in self.__listMesh.
        """

        mesh = self.__Get_mesh(index)
        mesh._add_observer(self)

        self.__mesh = mesh
        self.__Forget_mesh()

    def _update(self, observable: Observable, event: str) -> None:
        if isinstance(observable, _IModel):
            self.need_update()
        elif isinstance(observable, Mesh):
            self._Check_dim_mesh_material()
            self.__Forget_mesh()
            if observable is self.__mesh:
                self.__Fork_mesh()
        else:
            terminal.print_error("Notification not yet implemented")

    def __Fork_mesh(self) -> None:
        """After an edit of the current mesh, written to `folder`: a new mesh index if an iteration is saved on its index, whose file keeps the geometry before the edit, else the file rewritten; the state carried over."""
        if self.folder == "":
            return
        if self.__isMeshSaved:
            self.__NindexMesh += 1
            self.__indexMesh = self.__NindexMesh
            self.__listMesh.append(self.__mesh)
            self.__isMeshSaved = False
        else:
            self.__listMesh[self.__indexMesh] = self.__mesh
        self.__Write_mesh()

    def __Free_solvers(
        self, list_problemTypes: list[tuple[ProblemType, ...]] | None = None
    ) -> None:
        """Destroys the solvers kept by the systems of `list_problemTypes`, every one by default. Collective."""
        for problem in self.__dict_problem.values():
            if list_problemTypes is None or problem.problemTypes in list_problemTypes:
                problem.Free()

    def __Forget_mesh(self) -> None:
        """Forgets what the mesh's connectivity built: the cached values and every `Problem`, its solver freed. Never in `need_update`, which fires on every Newton iteration. Collective."""
        clear_cached_computed_values(self)
        self.__Free_solvers()
        self.__dict_problem = {}

    def need_update(
        self, problemType: ProblemType | tuple[ProblemType, ...] | None = None
    ) -> None:
        """Drops the contributions of every problem sharing a field with `problemType`, of every problem by default: its next reader rebuilds them."""
        problemTypes = None
        if problemType is not None:
            problemTypes = set(_As_problemTypes(problemType))
        for problem in self.__dict_problem.values():
            if problemTypes is None or not problemTypes.isdisjoint(
                problem.problemTypes
            ):
                problem.need_update()

    @property
    def needs_update(self) -> bool:
        """Whether the contributions of a problem of the simulation are stale."""
        problems = [self.__dict_problem.get(f) for f in self._Get_monolithic_problems()]
        return any(problem is None or problem.needs_update for problem in problems)

    # ----------------------------------------------
    # Solver
    # ----------------------------------------------

    def _Get_list_contribution(
        self, problemTypes: tuple[ProblemType, ...], x: UnknownValues
    ) -> list[_Contribution]:
        """The contributions of every problem type's terms at `x`; raises on a block coupling to a problem type outside `problemTypes`, or on one no term fills."""
        assembled = ", ".join(problemTypes)

        tic = Tic()

        terms = {
            problemType: self.Get_terms(x, problemType) for problemType in problemTypes
        }
        filled = set()
        for _, slot, rows, cols in _Slot_blocks(terms):
            if slot in _MATRICES and cols not in problemTypes:
                raise ValueError(
                    f"{rows}'s equation couples to {cols}: assemble ({assembled}, {cols})."
                )
            if rows not in problemTypes:
                raise ValueError(
                    f"A term fills {rows}'s equation: assemble ({assembled}, {rows})."
                )
            filled.add(rows)
        for problemType in problemTypes:
            if problemType not in filled:
                raise ValueError(
                    f"No term fills {problemType}'s equation: assemble ({', '.join(self.__Get_monolithic_problemTypes(problemType))})."
                )

        list_contribution: list[_Contribution] = []
        for problemType in problemTypes:
            list_contribution += Integrate_terms(self, terms[problemType], problemType)

        tic.tac("Matrix", f"Contributions ({assembled}).", self._verbosity)

        return list_contribution

    def Assembly(
        self, problemType: ProblemType | tuple[ProblemType, ...] | None = None
    ) -> tuple[
        sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix, _types.FloatArray
    ]:
        r"""K, C, M (csr, one pattern) and F (1-D, the terms' load) of :math:`\Krm \, \mathrm{u} + \Crm \, \vrm + \Mrm \, \arm = \Frm`, of one or several problem types ``[u | p]``, no Lagrange rows; built on each call, never read by a solve."""
        problem = self.__Get_problem(
            None if problemType is None else _As_problemTypes(problemType)
        )

        assembly = problem.assembly
        list_contribution = problem.Get_contributions()
        K, C, M = (assembly.Get_operator(list_contribution, slot) for slot in _MATRICES)
        F = assembly.Get_load(list_contribution)
        return K, C, M, F

    @property
    def solver(self) -> str:
        """Solver used to solve the simulation."""
        return self.__solver

    @solver.setter
    def solver(self, value: str):
        solvers = list(SolverType)
        if value not in solvers:
            terminal.print_error(
                f"The solver {value} cannot be used. The solver must be in {solvers}"
            )
        else:
            self.__Check_distributed(value)
            self.__solver = value
            self.__Free_solvers(
                [
                    problem.problemTypes
                    for problem in self.__dict_problem.values()
                    if self.__Solver_Get(problem.problemTypes) != SolverType.petsc
                ]
            )

    def _Solver_Set(
        self,
        solverType: SolverType | None,
        problemType: ProblemType | tuple[ProblemType, ...],
    ) -> None:
        """Sets the solver of one monolithic problem, `None` = back to `solver`; frees its kept PETSc solver on leaving petsc."""
        problemTypes = _As_problemTypes(problemType)
        if solverType is None:
            self.__dict_solver.pop(problemTypes, None)
        else:
            self.__Check_distributed(solverType)
            self.__dict_solver[problemTypes] = SolverType(solverType)
        if self.__Solver_Get(problemTypes) != SolverType.petsc:
            self.__Free_solvers([problemTypes])

    @staticmethod
    def __Check_distributed(solverType: str) -> None:
        if mpi.SIZE > 1 and solverType != SolverType.petsc:
            raise ValueError(
                f"Only petsc solves a system distributed over the ranks, not {solverType}."
            )

    def __Solver_Get(
        self, problemType: ProblemType | tuple[ProblemType, ...]
    ) -> SolverType:
        """Solver of one monolithic problem: its own, else `solver`."""
        return SolverType(
            self.__dict_solver.get(_As_problemTypes(problemType), self.solver)
        )

    def __getstate__(self) -> dict:
        # PETSc objects do not pickle, and a problem is bound to its simulation: a copy rebuilds its own; computed values and rank meshes are rebuilt on demand
        state = {
            **self.__dict__,
            "_Simu__dict_problem": {},
            "_Simu__dict_rankMeshes": {},
        }
        state.pop(CACH_NAME, None)
        return state

    def __setstate__(self, state: dict) -> None:
        # files saved before the settings were keyed by tuples key them by a problem type alone
        for name in (
            "_Simu__dict_solver",
            "_Simu__dict_strategy",
            "_Simu__dict_solver_petsc4py_options",
        ):
            if name in state:
                state[name] = {
                    _As_problemTypes(problemType): value
                    for problemType, value in state[name].items()
                }
        self.__dict__.update(state)

    def _Solver_Set_TimeScheme(self, timeScheme: _TimeScheme) -> None:
        """Sets the time scheme of the next solves, any `_TimeScheme`."""
        if not isinstance(timeScheme, _TimeScheme):
            raise TypeError(f"{timeScheme!r} is not a _TimeScheme.")
        if self.isNonLinear:
            self.__Check_solves_for_u(timeScheme)
        self.__timeScheme = timeScheme

    @staticmethod
    def __Check_solves_for_u(timeScheme: _TimeScheme) -> None:
        """Asserts `timeScheme` solves for u, as a nonlinear strategy needs."""
        assert timeScheme.unknown == "u", (
            f"{type(timeScheme).__name__} solves for {timeScheme.unknown}: only for linear simulations."
        )

    def Solver_Set_Elliptic_Algorithm(self) -> None:
        r"""Sets the algorithm's resolution properties for an elliptic problem.

        Used to solve :math:`\Krm \, \mathrm{u} = \Frm`.

        Examples
        --------
        >>> simu.Solver_Set_Elliptic_Algorithm()
        >>> u = simu.Solve()
        """
        self._Solver_Set_TimeScheme(Elliptic())

    def Solver_Set_Parabolic_Algorithm(self, dt: float, alpha=1 / 2) -> None:
        r"""Sets the algorithm's resolution properties for a parabolic problem.

        Used to solve :math:`\Krm \, u^{n+1} + \Crm \, \vrm^{n+1} = F^{n+1}` with:

        :math:`\mathrm{u}^{n+1} = \mathrm{u}^n + \dt \, \vrm^{n+\alpha}`

        Parameters
        ----------
        dt : float
            The time increment.

        alpha : float, optional
            The alpha criterion in ]0, 1], by default 1/2\n
            - 1 -> Backward Euler
            - 1/2 -> midpoint

        Examples
        --------
        Transient heat equation with Crank-Nicolson (α=0.5):

        >>> simu.Solver_Set_Parabolic_Algorithm(dt=0.01, alpha=0.5)
        >>> simu.add_dirichlet(nodes, [100.0], ["t"])
        >>> for t in times:
        ...     simu.Solve()
        ...     simu.Save_Iter()
        """
        self._Solver_Set_TimeScheme(Parabolic(dt, alpha))

    def Solver_Set_Hyperbolic_Algorithm(
        self,
        dt: float,
        scheme: type[Hyperbolic._Hyperbolic] = Hyperbolic.Newmark,
        **params: float,
    ) -> None:
        r"""Sets the algorithm's resolution properties for a Hyperbolic problem.

        Used to solve :math:`\Krm \, \mathrm{u} + \Crm \, \vrm + \Mrm \, \arm = \Frm`.

        Parameters
        ----------
        dt : float
            The time increment.
        scheme : type[Hyperbolic._Hyperbolic], optional
            A scheme of `TimeSchemes.Hyperbolic`, by default `Newmark`.
        **params
            The scheme's parameters, e.g. `beta`, `gamma` of `Newmark` or `alpha` of `HHT`.

        Examples
        --------
        Newmark average acceleration (unconditionally stable, default):

        >>> simu.Solver_Set_Hyperbolic_Algorithm(dt=0.001)  # beta=0.25, gamma=0.5
        >>> simu.Solve()

        HHT-α (Hilber-Hughes-Taylor, numerical damping with α=1/6, β and γ derived from α):

        >>> from EasyFEA import TimeSchemes
        >>> simu.Solver_Set_Hyperbolic_Algorithm(0.001, TimeSchemes.Hyperbolic.HHT, alpha=1 / 6)

        Midpoint rule (second-order, unconditionally stable):

        >>> simu.Solver_Set_Hyperbolic_Algorithm(0.001, TimeSchemes.Hyperbolic.Midpoint)
        """
        if not (
            isinstance(scheme, type) and issubclass(scheme, Hyperbolic._Hyperbolic)
        ):
            raise TypeError(
                f"scheme must be a TimeSchemes.Hyperbolic one, not {scheme}."
            )
        self._Solver_Set_TimeScheme(scheme(dt, **params))

    def Get_u_v_a(
        self, problemType: ProblemType | None = None, x: UnknownValues | None = None
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        r"""Returns :math:`(\mathrm{u}_t, \vrm_t, \arm_t)` of the trial solution `x` (default the committed one), evaluated at the time scheme's own evaluation point, as node values (the layout `Kinematics` reads); None for a role the scheme does not integrate."""

        if problemType is None:
            problemType = self.problemType
        if x is None:
            x = self._Get_committed_unknown_values()

        u_n, v_n, a_n = (
            self.__state.Get_dofsValues(role, problemType) for role in ROLES
        )
        u_t, v_t, a_t = self.timeScheme.Evaluate(x[problemType], u_n, v_n, a_n)
        space = self._Get_FunctionSpace(problemType)
        dof_n = self.Get_dof_n(problemType)
        return (
            space.get_node_values(u_t, dof_n),
            None if v_t is None else space.get_node_values(v_t, dof_n),
            None if a_t is None else space.get_node_values(a_t, dof_n),
        )

    def _Get_committed_unknown_values(self) -> UnknownValues:
        """Each field's committed value of the time scheme's unknown: `u_n`, `v_n` or `a_n`."""
        return {
            problemType: self.__Get_unknown_n(problemType)
            for problemType in self.problemTypes
        }

    def Solver_Set_Nonlinear_Strategy(
        self,
        strategy: NonlinearStrategy | None,
        problemType: ProblemType | tuple[ProblemType, ...] | None = None,
    ) -> None:
        """Solves the monolithic problem holding `problemType` (default every one) with `strategy`, e.g. :class:`Solvers.Newton`; `None` = linear again."""
        if strategy is not None:
            if not callable(strategy):
                raise TypeError(f"{strategy!r} is not a nonlinear strategy.")
            self.__Check_solves_for_u(self.timeScheme)
        list_problemTypes = (
            self._Get_monolithic_problems()
            if problemType is None
            else [self.__Get_monolithic_problemTypes(problemType)]
        )
        dict_strategy = {
            k: v for k, v in self.__dict_strategy.items() if k not in list_problemTypes
        }
        if strategy is not None:
            dict_strategy.update(dict.fromkeys(list_problemTypes, strategy))
            self._Iter_Record(newtonIter=None, timeIter=None, list_norm_r=None)
        self.__dict_strategy = dict_strategy

    def _Solver_Get_Nonlinear_Strategy(
        self, problemType: ProblemType | tuple[ProblemType, ...] | None = None
    ) -> NonlinearStrategy | None:
        """Nonlinear strategy of the monolithic problem holding `problemType` (default the simulation's), None when linear."""
        return self.__dict_strategy.get(self.__Get_monolithic_problemTypes(problemType))

    @property
    def isNonLinear(self) -> bool:
        """Whether a problem of the simulation is solved by a nonlinear strategy."""
        return any(
            problemTypes in self.__dict_strategy
            for problemTypes in self._Get_monolithic_problems()
        )

    def Solve(self, x0: UnknownValues | None = None) -> _types.FloatArray:
        """Solves each monolithic problem in turn for the current boundary conditions and returns the simulation's problem type's solution; a nonlinear one starts from `x0`'s fields, `u_n` for the others."""

        if x0 is not None:
            if not set(x0) <= set(self.problemTypes):
                raise ValueError(
                    f"{set(x0) - set(self.problemTypes)} are not problems of this simulation."
                )
            for problemTypes in self._Get_monolithic_problems():
                if self._Solver_Get_Nonlinear_Strategy(
                    problemTypes
                ) is None and not set(problemTypes).isdisjoint(x0):
                    raise ValueError(
                        f"{', '.join(problemTypes)} is linear: solved directly, it takes no x0."
                    )
        for problemTypes in self._Get_monolithic_problems():
            self._Solver_Solve_problemType(problemTypes, x0)

        self._Commit_Internal_and_External_states()

        return self._Get_u_n(self.problemType)

    @property
    def _state(self) -> SimuState:
        """The simulation's state on its mesh: dof values, loads, internal and external variables and record."""
        return self.__state

    @property
    def _externalNames(self) -> tuple[str, ...]:
        """Names of the external variables the simulation reads; none by default."""
        return ()

    @property
    def external(self) -> dict[str, _types.FloatArray]:
        """The nodal external variables the next solves see, by name; set them with :meth:`Set_external`."""
        return {name: v.copy() for name, v in self.__state.dict_nextExternals.items()}

    def Set_external(self, **values: float | _types.FloatArray) -> None:
        """Sets external variables for the next solves, each a scalar or a ``(Nn,)`` nodal field on this mesh, e.g. ``T=thermal.thermal``; results show them once solved."""
        Nn = self.mesh.num_nodes
        for name, v in values.items():
            assert name in self._externalNames, (
                f"{type(self.model).__name__} reads no '{name}'"
            )
            v = np.asarray(v, dtype=float)
            v = np.full(Nn, float(v)) if v.ndim == 0 else v.copy()
            assert v.shape == (Nn,), f"'{name}' must be a scalar or a (Nn,) array"
            self.__state = self.__state.With_nextExternals(**{name: v})

    def _Iter_Record(self, **entries: Any) -> None:
        """Replaces the entries `Save_Iter` stores with the next iteration (a loop's convergence); `Set_Iter` restores those of its iteration."""
        self.__state = self.__state.With_iterRecord(**entries)

    def _Trial_internals(self) -> dict[_GroupElem, dict[str, FeArray]]:
        """Internal variables per group reached from the committed ones by the current state; none by default."""
        return {}

    def _Commit_Internal_and_External_states(self) -> None:
        """Makes the trial internal variables and the external variables set the committed ones, at the end of a converged solve."""
        internals = {
            groupElem.elem_type: fields
            for groupElem, fields in self._Trial_internals().items()
        }
        self.__state = self.__state.With_committedState(internals, self._externalNames)

    def _Set_dofsValues(
        self,
        problemTypes: ProblemType | tuple[ProblemType, ...],
        u: _types.FloatArray,
        v: _types.FloatArray | None = None,
        a: _types.FloatArray | None = None,
        load: _types.FloatArray | None = None,
    ) -> None:
        """Sets the dof values of `problemTypes`, end to end in one vector, and the external load they were solved under (unknown if None); every problem sharing no field with them goes stale."""
        problemTypes = _As_problemTypes(problemTypes)
        for problemType in problemTypes:
            self.__Check_problemTypes(problemType)
        slices = DofLayout(self, problemTypes).slices
        self.__state = self.__state.With_solved_dofsValues(
            slices,
            u,
            v,
            a,
            load,
        )

        solved = set(problemTypes)
        for problem in self.__dict_problem.values():
            if solved.isdisjoint(problem.problemTypes):
                problem.need_update()

    def _Solver_Solve_problemType(
        self,
        problemType: ProblemType | tuple[ProblemType, ...],
        x0: UnknownValues | None = None,
    ) -> _types.FloatArray:
        """Solves the monolithic problem holding `problemType`, nonlinear from `x0` (checked by :meth:`Solve`); called by :meth:`Solve`."""

        if mpi.SIZE > 1 and self.isgathered:
            raise RuntimeError(
                "Under MPI, Solve needs a partitioned mesh: mesh under mpirun, or load one saved partitioned, and solve before `_gather`."
            )

        problem = self.__Get_problem(problemType)
        problem.Check_monolithic()

        backend = self.__Get_backend(problem)
        # collective: before the solve, which may raise on one rank only
        problem.Warn_orphan_conditions()
        if problem.isNonLinear:
            x = self.__Nonlinear(problem, backend, x0)
        else:
            x = problem.Solve(backend)

        if len(problem.problemTypes) > 1:
            problem.Shift_pinned(x)

        solutions = self.timeScheme.Evaluate_np1(
            x,
            *(
                self.__state.Get_dofsValues(role, problem.problemTypes)
                for role in ROLES
            ),
        )

        self._Set_dofsValues(problem.problemTypes, *solutions, load=problem._loadNp1)

        return solutions[0]

    def __Nonlinear(
        self,
        problem: Problem,
        backend: Backend,
        x0: UnknownValues | None,
    ) -> _types.FloatArray:
        """The problem's strategy from `x0`'s fields, `u_n` for the others; its norms and time recorded for the next saved iteration."""
        strategy = self._Solver_Get_Nonlinear_Strategy(problem.problemTypes)
        assert strategy is not None
        x0 = x0 or {}
        start = problem.dofLayout.Concatenate(
            lambda problemType: (
                x0[problemType] if problemType in x0 else self._Get_u_n(problemType)
            )
        )
        name = ", ".join(problem.problemTypes)
        if mpi.RANK == 0:
            terminal.section(f"{name} problem at iteration {self.Niter}")
        tic = Tic()
        x, norms = strategy(problem, backend, start)
        timeIter = tic.tac(f"Resolution {name}", "Newton iterations", False)
        self._Iter_Record(newtonIter=len(norms), timeIter=timeIter, list_norm_r=norms)
        return x

    def __Get_backend(self, problem: Problem) -> Backend:
        """The backend of the problem's solver type, options and bounds; guess `u_n` for a linear solve, 0 for Newton's increment."""
        problemTypes = problem.problemTypes
        solverType = self.__Solver_Get(problemTypes)
        options = None
        if solverType == SolverType.petsc:
            options = self._Solver_Get_PETSc4Py_Options(problemTypes)
        lb, ub = self.__Solver_Get_lb_ub(problemTypes)
        nonLinear = problem.isNonLinear
        if nonLinear and np.size(lb) + np.size(ub) > 0:
            raise NotImplementedError(
                "The solver's bounds hold the solution, a nonlinear strategy solves for its increment: solve this problem linearly, Solver_Set_Nonlinear_Strategy(None, problemType)."
            )
        return Get_backend(
            solverType,
            options,
            lb,
            ub,
            None if nonLinear else self.__Get_unknown_n(problemTypes),
        )

    def __Get_unknown_n(
        self, problemType: ProblemType | tuple[ProblemType, ...]
    ) -> _types.FloatArray:
        """The committed value of what the time scheme solves for, `u_n`, `v_n` or `a_n`."""
        return self.__state.Get_dofsValues(self.timeScheme.unknown, problemType)

    def _Solver_Get_load(
        self, problemType: ProblemType | tuple[ProblemType, ...] | None = None
    ) -> _types.FloatArray:
        """External load of the monolithic problem holding `problemType`, Neumann + the terms' F, at the end of the step, of the problem's size."""
        return self.__Get_problem(problemType).Get_load()

    def _Solver_Get_A_b(
        self,
        problemType: ProblemType | tuple[ProblemType, ...] | None = None,
        x: UnknownValues | None = None,
    ) -> tuple[sparse.csr_matrix, _types.FloatArray]:
        """A and b before Dirichlet and Lagrange rows of the monolithic problem holding `problemType` or of the fields given: linear, the kept A (the object the solve uses, never write into it) and b, `x` refused; nonlinear, K_t and R with the problem's fields at the trial solution `x` (default committed), the others committed, never kept."""
        problem = self.__Get_problem(problemType)
        return problem.Get_A_b(
            None if x is None else problem.dofLayout.Concatenate(x.__getitem__)
        )

    def _Solver_Set_PETSc4Py_Options(
        self,
        kspType: str = "cg",
        pcType: str = "gamg",
        solverType: str = "petsc",
        problemType: ProblemType | tuple[ProblemType, ...] | None = None,
    ) -> None:
        """Configure PETSc KSP solver options for the linear system Ax = b.

        The constructor auto-selects defaults based on problem type and mesh dimension
        (see ``__init__``). Call this method to override those defaults.

        Rebuilds the kept PETSc solver, so ``PETSc.Options()`` set since are read again.

        Parameters
        ----------
        kspType : str, optional
            Krylov subspace method, by default ``"cg"``.
            Choose based on matrix symmetry:

            - SPD (symmetric positive definite): ``"cg"``, ``"groppcg"``
            - Symmetric indefinite (Lagrange/saddle-point): ``"minres"``, ``"symmlq"``
            - General / non-symmetric: ``"gmres"``, ``"fgmres"``, ``"lgmres"``, ``"bcgs"``
            - Direct solve (no KSP iterations): ``"preonly"``
            - Smoother / specialised: ``"chebyshev"`` (requires spectral bounds, best as MG smoother)

            https://petsc.org/release/manualpages/KSP/KSPType/
        pcType : str, optional
            Preconditioner type, by default ``"gamg"``.

            +----------------+---------------------+--------------------------------------------------+
            | pcType         | Context             | Notes                                            |
            +================+=====================+==================================================+
            | ``"gamg"``     | serial + MPI        | PETSc AMG, no extra pkg                          |
            | ``"hypre"``    | serial + MPI        | BoomerAMG, requires hypre                        |
            | ``"asm"``      | serial + MPI        | overlapping Schwarz                              |
            | ``"bjacobi"``  | serial + MPI        | block Jacobi (ILU/block)                         |
            | ``"ilu"``      | serial only         | incomplete LU; use bjacobi/asm in MPI            |
            | ``"icc"``      | serial only         | incomplete Cholesky, SPD; use bjacobi/asm in MPI |
            | ``"lu"``       | see solverType      | direct LU factorization                          |
            | ``"cholesky"`` | see solverType      | direct Cholesky, SPD only                        |
            | ``"sor"``      | serial only         | SOR / Gauss-Seidel                               |
            | ``"jacobi"``   | serial + MPI        | diagonal scaling                                 |
            | ``"none"``     | serial + MPI        | no preconditioning                               |
            +----------------+---------------------+--------------------------------------------------+

            https://petsc.org/release/manualpages/PC/PCType/
        solverType : str, optional
            Backend for direct-factorization PC (``"lu"`` / ``"cholesky"``),
            by default ``"petsc"``. Ignored when pcType is not a factorization type.

            +--------------------+---------------+-------------------------------+
            | solverType         | Context       | Notes                         |
            +====================+===============+===============================+
            | ``"petsc"``        | serial only   | built-in, seqaij only         |
            | ``"superlu_dist"`` | serial + MPI  | most common parallel direct   |
            | ``"mumps"``        | serial + MPI  | alternative to superlu_dist   |
            | ``"mkl_pardiso"``  | serial + MPI  | Intel, fast on Intel CPUs     |
            | ``"superlu"``      | serial only   |                               |
            | ``"umfpack"``      | serial only   |                               |
            | ``"cholmod"``      | serial only   | SPD only                      |
            +--------------------+---------------+-------------------------------+

            https://petsc.org/release/manual/ksp/#using-external-linear-solvers
        problemType : ProblemType | tuple[ProblemType, ...], optional
            Problem type, or monolithic problem of several problem types, to configure. ``None`` applies to all of them.

        Raises
        ------
        ValueError
            - Unknown kspType, pcType, or solverType.
            - ``pcType="lu"/"cholesky"`` with ``kspType`` other than ``"preonly"``
              (direct factorization PCs require no KSP iterations).
            - External solverType paired with a non-factorization pcType.
            - ``pcType="sor"`` in MPI context (serial-only PC).
            - ``pcType="lu"/"cholesky"`` with ``solverType="petsc"`` in MPI context
              (seqaij only — use ``solverType="mumps"`` or ``"superlu_dist"``).
            - Requested external package not available in the current PETSc build.
        """

        # ── Valid value sets ──────────────────────────────────────────────────
        # fmt: off
        _valid_ksp = {
            "cg", "groppcg", "pipecg",                     # SPD
            "minres", "symmlq",                             # symmetric indefinite
            "gmres", "fgmres", "lgmres", "bcgs", "bicg",   # non-symmetric
            "cgne", "cgls", "richardson", "chebyshev",     # specialised (chebyshev: MG smoother)
            "preonly",                                      # direct (no KSP iterations)
        }
        _valid_pc = {
            "gamg", "hypre", "ml",                         # algebraic multigrid
            "asm", "gasm", "bjacobi",                      # domain decomposition
            "ilu", "icc",                                   # incomplete factorization
            "lu", "cholesky",                              # direct (backend = solverType)
            "sor",                                         # SOR / Gauss-Seidel (serial only)
            "jacobi", "none",                              # basic
            "ksp", "fieldsplit",                           # composite
        }
        _valid_solver = {
            "petsc",                                       # built-in (seqaij only)
            "mumps", "superlu_dist", "mkl_pardiso",        # parallel direct
            "superlu", "umfpack", "cholmod",               # serial direct
        }
        # fmt: on

        # ── Input validation ──────────────────────────────────────────────────
        if kspType not in _valid_ksp:
            raise ValueError(
                f"Unknown kspType '{kspType}'. Valid options: {sorted(_valid_ksp)}\n"
                "See https://petsc.org/release/manualpages/KSP/KSPType/"
            )
        if pcType not in _valid_pc:
            raise ValueError(
                f"Unknown pcType '{pcType}'. Valid options: {sorted(_valid_pc)}\n"
                "See https://petsc.org/release/manualpages/PC/PCType/"
            )
        if solverType not in _valid_solver:
            raise ValueError(
                f"Unknown solverType '{solverType}'. Valid options: {sorted(_valid_solver)}\n"
                "See https://petsc.org/release/manual/ksp/#using-external-linear-solvers"
            )

        # Direct-factorization PCs must use preonly (no KSP iterations).
        _direct_pc = {"lu", "cholesky"}
        if pcType in _direct_pc and kspType != "preonly":
            raise ValueError(
                f"pcType='{pcType}' is a direct factorization and requires kspType='preonly' "
                f"(no KSP iterations). Got kspType='{kspType}'.\n"
                "See https://petsc.org/release/overview/linear_solve_table/#direct-solvers."
            )

        # External direct-solver backends only apply to factorization PCs.
        if solverType != "petsc" and pcType not in _direct_pc:
            raise ValueError(
                f"solverType='{solverType}' is a direct-solver backend and requires "
                f"pcType in {sorted(_direct_pc)}, got pcType='{pcType}'."
            )

        # ── MPI compatibility ─────────────────────────────────────────────────
        if mpi.SIZE > 1:
            # PCSOR is sequential: does not support mpiaij.
            if pcType == "sor":
                raise ValueError(
                    "pcType='sor' is sequential and cannot be used in MPI context. "
                    "Use pcType='bjacobi' or 'asm' instead."
                )
            # PETSc built-in LU/Cholesky only supports seqaij, not mpiaij.
            if pcType in _direct_pc and solverType == "petsc":
                raise ValueError(
                    f"solverType='petsc' with pcType='{pcType}' only supports sequential "
                    "matrices (seqaij) and cannot be used in MPI context. "
                    "Use a parallel direct solver: solverType='mumps' or 'superlu_dist'."
                )

        # ── External package availability ─────────────────────────────────────
        _external_pc = {"hypre", "ml"}
        if (solverType != "petsc" or pcType in _external_pc) and _Get_PETSc():
            if solverType != "petsc" and not _Simu.__PETSc_Has(solverType):
                raise ValueError(
                    f"solverType='{solverType}' is not available in this PETSc build. "
                    "Check your PETSc installation or use solverType='petsc'."
                )
            if pcType in _external_pc and not _Simu.__PETSc_Has(pcType):
                raise ValueError(
                    f"pcType='{pcType}' requires the '{pcType}' package but it is not "
                    "available in this PETSc build. "
                    "Try pcType='gamg' (built-in AMG) instead."
                )

        # ── Store ─────────────────────────────────────────────────────────────
        list_problemTypes = (
            list(
                dict.fromkeys(
                    [(problemType,) for problemType in self.problemTypes]
                    + self._Get_monolithic_problems()
                )
            )
            if problemType is None
            else [_As_problemTypes(problemType)]
        )
        self.__Free_solvers(list_problemTypes)
        for problemTypes in list_problemTypes:
            self.__dict_solver_petsc4py_options[problemTypes] = (
                kspType,
                pcType,
                solverType,
            )

    def _Solver_Get_PETSc4Py_Options(
        self, problemType: ProblemType | tuple[ProblemType, ...] | None = None
    ) -> tuple[str, str, str]:
        """Returns (kspType, pcType, solverType) petsc4py options for the given (or default) problem type, or monolithic problem."""

        problemTypes = _As_problemTypes(
            self.problemType if problemType is None else problemType
        )

        if problemTypes not in self.__dict_solver_petsc4py_options:
            self._Solver_Set_PETSc4Py_Options(
                *self.__Default_PETSc4Py_Options(problemTypes),
                problemType=problemTypes,
            )

        return self.__dict_solver_petsc4py_options[problemTypes]

    def __Default_PETSc4Py_Options(
        self, problemTypes: tuple[ProblemType, ...]
    ) -> tuple[str, str, str]:
        """Best available (kspType, pcType, solverType) for the monolithic problem."""
        if len(problemTypes) > 1:
            # several fields side by side, possibly a saddle point: an external LU, the ones a saddle point is accepted with under MPI
            if _Simu.__PETSc_Has("mumps"):
                return "preonly", "lu", "mumps"
            return (
                "preonly",
                "lu",
                "superlu_dist" if _Simu.__PETSc_Has("superlu_dist") else "petsc",
            )
        if self.Get_dof_n(problemTypes[0]) == 1:
            # Scalar problems
            # cg+gamg: works in serial and MPI, no external packages needed.
            # Good default for scalar SPD problems
            return "cg", "gamg", "petsc"
        # Vector problems
        if _Simu.__PETSc_Has("superlu_dist"):
            return "preonly", "lu", "superlu_dist"
        if _Simu.__PETSc_Has("mumps"):
            return "preonly", "lu", "mumps"
        if mpi.SIZE == 1:
            # No external direct solver: built-in LU (serial only).
            return "preonly", "lu", "petsc"
        # MPI context without any parallel direct solver: iterative fallback.
        return "cg", "gamg", "petsc"

    def Get_dofs(
        self, problemType: ProblemType | tuple[ProblemType, ...] | None = None
    ) -> _types.IntArray:
        """Returns (owned) dofs associated with the problem type, or with a monolithic problem's fields end to end."""

        if problemType is None:
            problemType = self.problemType

        problemTypes = _As_problemTypes(problemType)
        dofLayout = DofLayout(self, problemTypes)
        owners, rank = dofLayout.Owners()
        size = dofLayout.Ndof
        return np.arange(size)[mpi._owned(owners, rank)]

    # ----------------------------------------------
    # Boundary conditions
    # ----------------------------------------------

    def Bc_Init(self) -> None:
        """Initializes Dirichlet, Neumann and Lagrange boundary conditions"""
        # DIRICHLET
        self.__Bc_Dirichlet: list[BoundaryCondition] = []
        """Dirichlet conditions list[BoundaryCondition]"""
        # NEUMANN
        self.__Bc_Neumann: list[BoundaryCondition] = []
        """Neumann conditions list[BoundaryCondition]"""
        # LAGRANGE
        self.__Bc_Lagrange: list[LagrangeCondition] = []
        """Lagrange conditions list[BoundaryCondition]"""
        self.__Bc_Display: list[BoundaryCondition | LagrangeCondition] = []
        """Boundary conditions for display list[BoundaryCondition]"""

    @property
    def Bc_Dirichlet(self) -> list[BoundaryCondition]:
        """Returns a copy of the Dirichlet conditions."""
        return self.__Bc_Dirichlet.copy()

    @property
    def Bc_Neuman(self) -> list[BoundaryCondition]:
        """Returns a copy of the Neumann conditions."""
        return self.__Bc_Neumann.copy()

    @property
    def Bc_Lagrange(self) -> list[LagrangeCondition]:
        """Returns a copy of the Lagrange conditions."""
        return self.__Bc_Lagrange.copy()

    def _Bc_Add_Lagrange(self, newBc: LagrangeCondition):
        """Adds Lagrange conditions."""
        assert isinstance(newBc, LagrangeCondition)
        self.__Bc_Lagrange.append(newBc)

    @property
    def Bc_Display(self) -> list[BoundaryCondition | LagrangeCondition]:
        """Returns a copy of the boundary conditions for display."""
        return self.__Bc_Display.copy()

    def Bc_vector_Dirichlet(self, problemType: ProblemType = None) -> _types.FloatArray:
        """Returns a vector filled with Dirichlet boundary conditions values."""
        if problemType is None:
            problemType = self.problemType
        dofs = self.Bc_dofs_Dirichlet(problemType)
        dofsValues = self.Bc_values_Dirichlet(problemType)
        size = _Field_size(self, problemType)
        csr_vector = sparse.csr_matrix(
            (dofsValues, (dofs, np.zeros_like(dofs))), shape=(size, 1)
        )
        vector = csr_vector.toarray().ravel()
        return vector

    def Bc_vector_Neumann(self, problemType: ProblemType = None) -> _types.FloatArray:
        """Returns a vector filled with Neuman boundary conditions values."""
        if problemType is None:
            problemType = self.problemType
        dofs = self.Bc_dofs_Neumann(problemType)
        dofsValues = self.Bc_values_Neumann(problemType)
        size = _Field_size(self, problemType)
        csr_vector = sparse.csr_matrix(
            (dofsValues, (dofs, np.zeros_like(dofs))), shape=(size, 1)
        )
        vector = csr_vector.toarray().ravel()
        return vector

    def Bc_dofs_Dirichlet(self, problemType: ProblemType = None) -> _types.IntArray:
        """Returns dofs related to Dirichlet conditions."""
        if problemType is None:
            problemType = self.problemType
        return BoundaryCondition.get_dofs(problemType, self.__Bc_Dirichlet)

    def Bc_values_Dirichlet(self, problemType: ProblemType = None) -> _types.FloatArray:
        """Returns dofs values related to Dirichlet conditions."""
        if problemType is None:
            problemType = self.problemType
        return BoundaryCondition.get_values(problemType, self.__Bc_Dirichlet)

    def Bc_dofs_Neumann(self, problemType: ProblemType = None) -> _types.IntArray:
        """Returns dofs related to Neumann conditions."""
        if problemType is None:
            problemType = self.problemType
        return BoundaryCondition.get_dofs(problemType, self.__Bc_Neumann)

    def Bc_values_Neumann(self, problemType: ProblemType = None) -> _types.FloatArray:
        """Returns dofs values related to Neumann conditions."""
        if problemType is None:
            problemType = self.problemType
        return BoundaryCondition.get_values(problemType, self.__Bc_Neumann)

    def Bc_dofs_known_unknown(
        self, problemType: ProblemType | tuple[ProblemType, ...]
    ) -> tuple[_types.IntArray, _types.IntArray]:
        """Returns known and unknown dofs; of a monolithic problem, the fields end to end, a field left free up to a constant pinned at its first DOF; of a field inside one, its slice. Collective on `mesh.comm`."""
        tic = Tic()

        problem = self.__Get_problem(problemType)
        unknown = problem.Get_unknown_mask()
        if problemType in problem.problemTypes and len(problem.problemTypes) > 1:
            unknown = unknown[problem.dofLayout.slices[problemType]]
        dofsKnown = np.flatnonzero(~unknown)
        dofsUnknown = np.flatnonzero(unknown)

        tic.tac("Solver", f"Get dofs ({problemType})", self._verbosity)

        return dofsKnown, dofsUnknown

    def Bc_dofs_nodes(
        self,
        nodes: _types.IntArray,
        unknowns: list[str],
        problemType: ProblemType = None,
    ) -> _types.IntArray:
        """Returns degrees of freedom associated with the nodes, based on the problem type and unknowns.

        Parameters
        ----------
        nodes : _types.IntArray
            nodes.
        unknowns : list
            unknowns (e.g ["x","y","rz"])
        problemType : str
            Problem type.

        Returns
        -------
        _types.IntArray
            Degrees of freedom.
        """

        if len(nodes) == 0:
            return np.array([], dtype=int)

        if problemType is None:
            problemType = self.problemType

        self.__Check_problemTypes(problemType)

        availableUnknowns = self.Get_unknowns(problemType)
        components = BoundaryCondition._get_components(availableUnknowns, unknowns)

        return self._Get_FunctionSpace(problemType).get_dofs(
            nodes, len(availableUnknowns), components
        )

    def __Bc_evaluate(
        self, coord: _types.FloatArray, values, option="nodes"
    ) -> _types.FloatArray:
        """Evaluates values at nodes or gauss points."""

        assert option in ["nodes", "gauss"], "Must be in ['nodes','gauss']"
        if option == "nodes":
            values_eval = np.zeros(coord.shape[0])
        elif option == "gauss":
            values_eval = np.zeros((coord.shape[0], coord.shape[1]))
        else:
            raise TypeError("option error")

        if callable(values):
            # Evaluate function at coordinates
            if option == "nodes":
                values_eval[:] = values(coord[:, 0], coord[:, 1], coord[:, 2])
            elif option == "gauss":
                values_eval[:, :] = values(
                    coord[:, :, 0], coord[:, :, 1], coord[:, :, 2]
                )
            else:
                raise TypeError("option error")

        else:
            if option == "nodes":
                values_eval[:] = values
            elif option == "gauss":
                values_eval[:, :] = values
            else:
                raise TypeError("option error")

        return values_eval

    @staticmethod
    def __Bc_values_on(value: Any, kept: _types.BoolArray) -> Any:
        """The values of a per-node array on the ``kept`` nodes (a function or a constant as is); another size raises."""
        if callable(value) or np.size(value) == 1:
            return value
        if np.size(value) != kept.size:
            raise ValueError(
                f"{np.size(value)} values for {kept.size} nodes: pass a function of (x, y, z)."
            )
        return np.asarray(value)[kept]

    def __Bc_check_inputs(self, nodes, values, unknowns) -> bool:
        """Validates inputs shared by all add_* boundary condition methods.

        Returns False when inputs are empty (caller should return early).
        Raises AssertionError when len(values) != len(unknowns).
        """
        if len(nodes) == 0 or len(values) == 0:
            return False
        assert len(values) == len(unknowns), (
            f"len(values)={len(values)} must equal len(unknowns)={len(unknowns)}."
        )
        return True

    def add_dirichlet(
        self,
        nodes: _types.IntArray,
        values: list,
        unknowns: list[str],
        problemType: ProblemType | None = None,
        description="",
    ) -> None:
        """Adds Dirichlet's boundary conditions.

        Parameters
        ----------
        nodes : _types.IntArray
            nodes
        values : list
            list of values that can contains floats, arrays or functions or functions.\n
            e.g [10, lambda x,y,z: 10*x - 20*y + x*z, _types.FloatArray]\n
            The functions use the x, y and z nodes coordinates.\n
            Please note that the functions must take 3 input parameters in the order x, y, z, whether the problem is 1D, 2D or 3D.
        unknowns : list[str]
            unknowns where values will be applied (e.g ['y', 'x'])
        problemType : ProblemType, optional
            problem type, if not specified, we take the basic problem of the problem
        description : str, optional
            Description of the condition, by default "".

        Examples
        --------
        Fix all displacement DOFs to zero on the left wall (elastic simulation):

        >>> simu.add_dirichlet(nodes, [0, 0], ["x", "y"])

        Impose temperature 100°C on the top boundary (thermal simulation):

        >>> simu.add_dirichlet(nodes, [100.0], ["t"])

        Spatially varying temperature (uses node coordinates):

        >>> simu.add_dirichlet(nodes, [lambda x, y, z: 100 * x], ["t"])
        """

        if not self.__Bc_check_inputs(nodes, values, unknowns):
            return

        if problemType is None:
            problemType = self.problemType

        self.__Check_problemTypes(problemType)

        assert len(nodes) > 0, "Empty node list"
        nodes = np.asarray(nodes)

        # the selected nodes carrying a DOF, in their order (Np,); which of the given nodes are kept (nNodes,)
        space = self._Get_FunctionSpace(problemType)
        spaceNodes = space.get_dof_nodes(nodes)
        kept = np.isin(nodes, spaceNodes)
        if spaceNodes.size == 0:
            raise ValueError(f"No selected node carries a {problemType} DOF.")
        coordo_n = space.coord[spaceNodes]

        # initialize the value vector for each node
        dofsValues_dir = np.zeros((spaceNodes.size, len(unknowns)))

        for d, _ in enumerate(unknowns):
            value = self.__Bc_values_on(values[d], kept)
            eval_n = self.__Bc_evaluate(coordo_n, value, option="nodes")
            dofsValues_dir[:, d] = eval_n.ravel()

        dofsValues = dofsValues_dir.ravel()

        dofs = self.Bc_dofs_nodes(spaceNodes, unknowns, problemType)

        self.__Bc_Add_Dirichlet(
            problemType,
            spaceNodes,
            dofsValues,
            dofs,
            unknowns,
            description,
        )

    def add_neumann(
        self,
        nodes: _types.IntArray,
        values: list,
        unknowns: list[str],
        problemType: ProblemType = None,
        description="",
    ) -> None:
        """Adds Neumann's boundary conditions.

        Parameters
        ----------
        nodes : _types.IntArray
            nodes
        values : list
            list of values that can contains floats, arrays or functions or functions.\n
            e.g [10, lambda x,y,z: 10*x - 20*y + x*z, _types.FloatArray]\n
            The functions use the x, y and z nodes coordinates.\n
            Please note that the functions must take 3 input parameters in the order x, y, z, whether the problem is 1D, 2D or 3D.
        unknowns : list[str]
            unknowns where values will be applied (e.g ['y', 'x'])
        problemType : ProblemType, optional
            problem type, if not specified, we take the basic problem of the problem
        description : str, optional
            Description of the condition, by default "".

        Examples
        --------
        Concentrated force of -500 N in y at the beam tip (beam simulation):

        >>> nodes = mesh.nodes_point((L, h/2))
        >>> simu.add_neumann(nodes, [-500], ["y"])
        """

        if not self.__Bc_check_inputs(nodes, values, unknowns):
            return

        if problemType is None:
            problemType = self.problemType

        self.__Check_problemTypes(problemType)

        dofsValues, dofs, nodes = self.__Bc_pointLoad(
            problemType, nodes, values, unknowns
        )

        self._Bc_Add_Neumann(
            problemType, nodes, dofsValues, dofs, unknowns, description
        )

    def add_lineLoad(
        self,
        nodes: _types.IntArray,
        values: list,
        unknowns: list[str],
        problemType: ProblemType = None,
        description="",
    ) -> None:
        """Adds a linear load.

        Parameters
        ----------
        nodes : _types.IntArray
            nodes
        values : list
            list of values that can contain floats, arrays or functions or lambda functions.\n
            e.g = [10, lambda x,y,z: 10*x - 20*y + x*z, _types.FloatArray] \n
            functions use x, y and z integration points coordinates (x,y,z are in this case arrays of dim (e,problem)) \n
            Please note that the functions must take 3 input parameters in the order x, y, z, whether the problem is 1D, 2D or 3D.
        unknowns : list[str]
            unknowns where values will be applied (e.g ['y', 'x'])
        problemType : ProblemType, optional
            problem type, if not specified, we take the basic problem of the problem
        description : str, optional
            Description of the condition, by default "".

        Examples
        --------
        Distributed load of -1000 N/m along y (elastic simulation):

        >>> simu.add_lineLoad(nodes, [-1000], ["y"])

        Spatially varying load (uses integration-point coordinates):

        >>> simu.add_lineLoad(nodes, [lambda x, y, z: -500 * (1 + x)], ["y"])
        """

        if not self.__Bc_check_inputs(nodes, values, unknowns):
            return

        if problemType is None:
            problemType = self.problemType

        self.__Check_problemTypes(problemType)

        dofsValues, dofs, nodes = self.__Bc_lineLoad(
            problemType, nodes, values, unknowns
        )

        self._Bc_Add_Neumann(
            problemType, nodes, dofsValues, dofs, unknowns, description
        )

    def add_surfLoad(
        self,
        nodes: _types.IntArray,
        values: list,
        unknowns: list[str],
        problemType: ProblemType = None,
        description="",
    ) -> None:
        """Adds a surface load.

        Parameters
        ----------
        nodes : _types.IntArray
            nodes
        values : list
            list of values that can contain floats, arrays or functions or lambda functions.\n
            e.g = [10, lambda x,y,z: 10*x - 20*y + x*z, _types.FloatArray] \n
            functions use x, y and z integration points coordinates (x,y,z are in this case arrays of dim (e,problem)) \n
            Please note that the functions must take 3 input parameters in the order x, y, z, whether the problem is 1D, 2D or 3D.
        unknowns : list[str]
            unknowns where values will be applied (e.g ['y', 'x'])
        problemType : ProblemType, optional
            problem type, if not specified, we take the basic problem of the problem
        description : str, optional
            Description of the condition, by default "".

        Examples
        --------
        Uniform pressure of -800 Pa along x:

        >>> simu.add_surfLoad(nodes, [-800], ["x"])
        """

        if not self.__Bc_check_inputs(nodes, values, unknowns):
            return

        if problemType is None:
            problemType = self.problemType

        self.__Check_problemTypes(problemType)

        dim = self.mesh.dim

        if dim == 2:
            dofsValues, dofs, nodes = self.__Bc_lineLoad(
                problemType, nodes, values, unknowns
            )
            # multiplied by thickness
            dofsValues *= self.model.thickness
        elif dim == 3:
            dofsValues, dofs, nodes = self.__Bc_surfload(
                problemType, nodes, values, unknowns
            )
        else:
            raise NotImplementedError("Unknown configuration.")

        self._Bc_Add_Neumann(
            problemType, nodes, dofsValues, dofs, unknowns, description
        )

    def add_pressureLoad(
        self,
        nodes: _types.IntArray,
        magnitude: float,
        problemType: ProblemType = None,
        description="",
    ) -> None:
        """Adds a pressure.

        Parameters
        ----------
        nodes : _types.IntArray
            nodes. (must belong to the edge of the mesh.)
        magnitude : float
            pressure magnitude
        problemType : str, optional
            problem type, if not specified, we take the basic problem of the problem
        description : str, optional
            Description of the condition, by default "".

        Examples
        --------
        Normal inward/outward pressure of 1 MPa on a cylinder surface (elastic simulation):

        >>> simu.add_pressureLoad(cylinder_nodes, magnitude=1e6)
        """

        if len(nodes) == 0 or magnitude == 0:
            return

        if problemType is None:
            problemType = self.problemType

        self.__Check_problemTypes(problemType)

        if self.dim == 1:
            terminal.print_error("Cant apply pressure on 1D mesh.")
            return

        if len(self.Get_unknowns(problemType)) == 0:
            terminal.print_error("Cant apply pressure on scalar problems.")
            return

        dofsValues, dofs, nodes = self.__Bc_pressureload(problemType, nodes, magnitude)

        unknowns = self.Get_unknowns(problemType)[: self.mesh.in_dim]

        self._Bc_Add_Neumann(
            problemType, nodes, dofsValues, dofs, unknowns, description
        )

    def add_volumeLoad(
        self,
        nodes: _types.IntArray,
        values: list,
        unknowns: list[str],
        problemType: ProblemType = None,
        description="",
    ) -> None:
        """Adds a volumetric load.

        Parameters
        ----------
        nodes : _types.IntArray
            nodes
        values : list
            list of values that can contain floats, arrays or functions or lambda functions.\n
            e.g = [10, lambda x,y,z: 10*x - 20*y + x*z, _types.FloatArray] \n
            functions use x, y and z integration points coordinates (x,y,z are in this case arrays of dim (e,problem)) \n
            Please note that the functions must take 3 input parameters in the order x, y, z, whether the problem is 1D, 2D or 3D.
        unknowns : list[str]
            unknowns where values will be applied (e.g ['y', 'x'])
        problemType : ProblemType, optional
            problem type, if not specified, we take the basic problem of the problem
        description : str, optional
            Description of the condition, by default "".

        Examples
        --------
        Gravity in -y direction, ρ = 7800 kg/m³ (elastic simulation):

        >>> simu.add_volumeLoad(mesh.nodes, [-7800 * 9.81], ["y"])
        """

        if not self.__Bc_check_inputs(nodes, values, unknowns):
            return

        if problemType is None:
            problemType = self.problemType

        self.__Check_problemTypes(problemType)

        dim = self.mesh.dim

        if dim == 2:
            dofsValues, dofs, nodes = self.__Bc_surfload(
                problemType, nodes, values, unknowns
            )
            # multiplied by thickness
            dofsValues = dofsValues * self.model.thickness
        elif dim == 3:
            dofsValues, dofs, nodes = self.__Bc_volumeload(
                problemType, nodes, values, unknowns
            )
        else:
            raise NotImplementedError("Unknown configuration.")

        self._Bc_Add_Neumann(
            problemType, nodes, dofsValues, dofs, unknowns, description
        )

    def __Bc_pointLoad(
        self,
        problemType: ProblemType,
        nodes: _types.IntArray,
        values: list,
        unknowns: list,
    ) -> tuple[_types.FloatArray, _types.IntArray, _types.IntArray]:
        """Adds a point load shared between the selected nodes carrying a DOF.
        return dofsValues, dofs, those nodes"""

        nodes = np.asarray(nodes)
        space = self._Get_FunctionSpace(problemType)
        spaceNodes = space.get_dof_nodes(nodes)
        if spaceNodes.size == 0:
            raise ValueError(f"No selected node carries a {problemType} DOF.")
        kept = np.isin(nodes, spaceNodes)
        coord_n = space.coord[spaceNodes]

        # initialize the value vector for each node (Nn, Ndof)
        values_n_d = np.zeros((spaceNodes.size, len(unknowns)))

        for i in range(len(unknowns)):
            value = self.__Bc_values_on(values[i], kept)
            eval_n = self.__Bc_evaluate(coord_n, value, option="nodes")
            eval_n /= spaceNodes.size
            values_n_d[:, i] = eval_n.ravel()

        dofsValues = values_n_d.ravel()

        dofs = self.Bc_dofs_nodes(spaceNodes, unknowns, problemType)

        return dofsValues, dofs, spaceNodes

    @staticmethod
    def __Bc_elements(
        groupElem: "_GroupElem", spaceGroup: "_GroupElem", nodes: _types.IntArray
    ) -> _types.IntArray:
        """Elements whose nodes the selection holds, on the group with the fewest: a space's selection misses a TRI6's mid nodes under P1, a geometry's a TRI3's added nodes under P2."""
        group = min(
            groupElem, spaceGroup, key=lambda group: group.num_nodes_per_element
        )
        return group.get_elements_nodes(nodes, exclusively=True)

    def __Bc_Integration_Dim(
        self,
        dim: int,
        problemType: ProblemType,
        nodes: _types.IntArray,
        values: list,
        unknowns: list[str],
    ) -> tuple[_types.FloatArray, _types.IntArray, _types.IntArray]:
        """Integrates on the elements of the specified dimension, with the problem type's space (TRI3 → TRI6 under P2).
        return dofsValues, dofs, nodesUsedByElements"""

        list_dofsValues: list = [np.array([])]
        list_dofs: list = [np.array([], dtype=int)]
        list_nodesUsed: list = [np.array([], dtype=int)]
        # nodes != Nodes dont remove
        Nn = self.mesh.num_nodes

        space = self._Get_FunctionSpace(problemType)

        # For each group element
        for groupElem, spaceGroup in zip(
            self.mesh.get_list_group_elem(dim), space.get_list_group_elem(dim)
        ):
            elements = self.__Bc_elements(groupElem, spaceGroup, nodes)
            if elements.shape[0] == 0:
                continue
            connect = groupElem.connect[elements]
            spaceNodes = spaceGroup.connect[elements]
            Ne = elements.shape[0]
            list_nodesUsed.append(spaceNodes.ravel())

            # Get the coordinates of the Gauss points if you need to devaluate the function
            matrixType = MatrixType.mass
            coord_e_p = spaceGroup.get_quadrature_coordinates(matrixType, elements)

            N_pg = spaceGroup.get_shape_functions_ref(matrixType)
            wJ_e_pg = spaceGroup.get_weighted_jacobian(matrixType)[elements]

            # initialize the matrix of values for each point used by the elements and each gauss point (Ne*nPe, dir)
            dofsValues_u = np.zeros(
                (Ne * spaceGroup.num_nodes_per_element, len(unknowns))
            )
            # initialize the dofs vector
            dofs_u = np.zeros_like(dofsValues_u, dtype=int)

            # Integrated for all unknowns
            for u, unknown in enumerate(unknowns):
                if isinstance(values[u], (int, float)) or callable(values[u]):
                    # evaluate on gauss points (Ne, nPg)
                    eval_e_p = self.__Bc_evaluate(coord_e_p, values[u], option="gauss")
                    # integrate the elements (Ne, nPg, nPe)
                    values_e_p = np.einsum(
                        "ep,ep,pin->epn", wJ_e_pg, eval_e_p, N_pg, optimize="optimal"
                    )

                else:
                    # evaluate on nodes
                    eval_n = np.zeros(Nn, dtype=float)
                    # the nodes off the geometry are interpolated below
                    onGeometry = np.asarray(nodes) < Nn
                    eval_n[np.asarray(nodes)[onGeometry]] = self.__Bc_values_on(
                        values[u], onGeometry
                    )
                    eval_e = eval_n[connect]  # (Ne, nPe)
                    if spaceGroup is not groupElem:
                        # the node values interpolated at the space's nodes (Ne, nPe space)
                        xi = spaceGroup.get_local_coords()
                        N = groupElem._eval_functions(groupElem._shape_functions(), xi)[
                            :, 0
                        ]
                        eval_e = eval_e @ N.T
                    # integrate the elements (Ne, nPg, nPe)
                    values_e_p = np.einsum(
                        "ep,en,pin->epn", wJ_e_pg, eval_e, N_pg, optimize="optimal"
                    )

                # set calculated (sum on integration points) values and dofs
                dofsValues_u[:, u] = np.sum(values_e_p, axis=1).ravel()
                dofs_u[:, u] = self.Bc_dofs_nodes(
                    spaceNodes.ravel(), [unknown], problemType
                )

            list_dofsValues.append(dofsValues_u.ravel())
            list_dofs.append(dofs_u.ravel())

        dofsValues = np.concatenate(list_dofsValues)
        dofs = np.concatenate(list_dofs).astype(int)
        nodesUsedByElements = np.concatenate(list_nodesUsed).astype(int)

        return dofsValues, dofs, nodesUsedByElements

    def __Bc_lineLoad(
        self,
        problemType: ProblemType,
        nodes: _types.IntArray,
        values: list,
        unknowns: list,
    ) -> tuple[_types.FloatArray, _types.IntArray, _types.IntArray]:
        """Adds a linear load.\n
        returns dofsValues, dofs, nodes"""

        self._Check_dofs(problemType, unknowns)

        dofsValues, dofs, nodes = self.__Bc_Integration_Dim(
            dim=1,
            problemType=problemType,
            nodes=nodes,
            values=values,
            unknowns=unknowns,
        )

        return dofsValues, dofs, nodes

    def __Bc_surfload(
        self,
        problemType: ProblemType,
        nodes: _types.IntArray,
        values: list,
        unknowns: list,
    ) -> tuple[_types.FloatArray, _types.IntArray, _types.IntArray]:
        """Apply a surface force.\n
        returns dofsValues, dofs, nodes"""

        self._Check_dofs(problemType, unknowns)

        dofsValues, dofs, nodes = self.__Bc_Integration_Dim(
            dim=2,
            problemType=problemType,
            nodes=nodes,
            values=values,
            unknowns=unknowns,
        )

        return dofsValues, dofs, nodes

    def __Bc_volumeload(
        self,
        problemType: ProblemType,
        nodes: _types.IntArray,
        values: list,
        unknowns: list,
    ) -> tuple[_types.FloatArray, _types.IntArray, _types.IntArray]:
        """Adds a volumetric load.\n
        returns dofsValues, dofs, nodes"""

        self._Check_dofs(problemType, unknowns)

        dofsValues, dofs, nodes = self.__Bc_Integration_Dim(
            dim=3,
            problemType=problemType,
            nodes=nodes,
            values=values,
            unknowns=unknowns,
        )

        return dofsValues, dofs, nodes

    def __Bc_pressureload(
        self, problemType: ProblemType, nodes: _types.IntArray, magnitude: float
    ) -> tuple[_types.FloatArray, _types.IntArray, _types.IntArray]:
        """Adds a pressure load.\n
        returns dofsValues, dofs, nodes"""

        # here we need to get the normal vector

        mesh = self.mesh
        dim = mesh.dim
        inDim = mesh.in_dim

        if dim == 2:
            # will use 1D elements
            magnitude *= self.model.thickness

        # issue #29 revealed an error in this function.
        # Both methods below yield similar (though not identical) results.

        # -------------------
        # Method 1
        # -------------------
        # the normals live on the geometry's nodes of the selected elements
        space = self._Get_FunctionSpace(problemType)
        geometryNodes = np.unique(
            np.concatenate(
                [
                    groupElem.connect[
                        self.__Bc_elements(groupElem, spaceGroup, nodes)
                    ].ravel()
                    for groupElem, spaceGroup in zip(
                        mesh.get_list_group_elem(dim - 1),
                        space.get_list_group_elem(dim - 1),
                    )
                ]
            )
        )
        unknowns = self.Get_unknowns(problemType)[:inDim]
        if geometryNodes.size == 0:
            return np.array([]), np.array([], dtype=int), np.array([], dtype=int)
        normals, nodes = mesh.get_normals(geometryNodes)

        values = [val * magnitude for val in normals[:, :inDim].T]

        dofsValues, dofs, nodes = self.__Bc_Integration_Dim(
            dim - 1,
            problemType=problemType,
            nodes=nodes,
            values=values,
            unknowns=unknowns,
        )

        return dofsValues, dofs, nodes

        # # -------------------
        # # Method 2:
        # # -------------------

        # unknowns = self.Get_unknowns(problemType)[:inDim]
        # dofsValues = np.array([], dtype=float)
        # dofs = np.array([], dtype=int)
        # Nodes = np.array([], dtype=int)  # Nodes used by the elements
        # # nodes != Nodes dont remove

        # # For each group element
        # for groupElem in self.mesh.get_list_group_elem(dim - 1):
        #     # Retrieve elements that exclusively use nodes
        #     elements = groupElem.get_elements_nodes(nodes, exclusively=True)
        #     if elements.shape[0] == 0:
        #         continue
        #     connect = groupElem.connect[elements]
        #     Nodes = np.append(Nodes, np.reshape(connect, -1))

        #     matrixType = MatrixType.mass
        #     N_pg = groupElem.get_shape_functions_ref(matrixType)
        #     wJ_e_pg = groupElem.get_weighted_jacobian(matrixType)[elements]

        #     # evaluate normals on gauss points (Ne, nPg, inDim)
        #     normals_e_pg = groupElem.get_normals(matrixType)[elements, :, :inDim]
        #     # integrate the elements (Ne, nPg, nPe, inDim)
        #     values_e_pg = magnitude * np.einsum(
        #         "ep,epd,pin->epnd", wJ_e_pg, normals_e_pg, N_pg, optimize="optimal"
        #     )

        #     # sum over integration points (Ne, nPe, inDim)
        #     values_e = np.sum(values_e_pg, axis=1)
        #     # append dofs values
        #     dofsValues = np.append(dofsValues, np.ravel(values_e))

        #     # append new dofs
        #     new_dofs = self.Bc_dofs_nodes(connect.ravel(), unknowns, problemType)
        #     dofs = np.append(dofs, new_dofs.ravel())

        # return dofsValues, dofs, Nodes

    def _Bc_Add_Neumann(
        self,
        problemType: ProblemType,
        nodes: _types.IntArray,
        dofsValues: _types.FloatArray,
        dofs: _types.IntArray,
        unknowns: list[str],
        description="",
    ) -> None:
        """Adds Neumann's boundary conditions.\n
        If a neumann condition is already applied to the dof, the condition will not be taken into account for the dof.
        """

        # selected nodes on this rank, but no complete element of the selection
        if len(dofs) == 0:
            if mpi.SIZE > 1:
                return
            raise ValueError(f"No {problemType} element lies in the selection.")

        tic = Tic()

        self._Check_dofs(problemType, unknowns)

        new_Bc = BoundaryCondition(
            problemType, nodes, dofs, unknowns, dofsValues, f"Neumann {description}"
        )
        self.__Bc_Neumann.append(new_Bc)

        tic.tac("Boundary Conditions", "Add Neumann condition ", self._verbosity)

    def __Bc_Add_Dirichlet(
        self,
        problemType: ProblemType,
        nodes: _types.IntArray,
        dofsValues: _types.FloatArray,
        dofs: _types.IntArray,
        unknowns: list,
        description="",
    ) -> None:
        """Adds Dirichlet's boundary conditions.\n
        If a Dirichlet's dof is entered more than once, the conditions are added together.
        """

        tic = Tic()

        self.__Check_problemTypes(problemType)

        new_Bc = BoundaryCondition(
            problemType, nodes, dofs, unknowns, dofsValues, f"Dirichlet {description}"
        )

        self.__Bc_Dirichlet.append(new_Bc)

        tic.tac("Boundary Conditions", "Add Dirichlet condition", self._verbosity)

    # Functions to create links between degrees of freedom

    def _Bc_Add_Display(
        self,
        nodes: _types.IntArray,
        unknowns: list[str],
        description: str,
        problemType: ProblemType = None,
    ) -> None:
        """Adds a display condition."""

        if problemType is None:
            problemType = self.problemType

        self.__Check_problemTypes(problemType)

        dofs = self.Bc_dofs_nodes(nodes, unknowns, problemType)

        dofsValues = np.array([0] * len(dofs))

        new_Bc = BoundaryCondition(
            problemType, nodes, dofs, unknowns, dofsValues, description
        )
        self.__Bc_Display.append(new_Bc)

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    def _Results_Check_Available(self, result: str) -> bool:
        """Check that the result is available"""
        availableResults = self.Results_Available()
        if result in availableResults:
            return True
        else:
            terminal.print_error(
                f"\nFor a {self.problemType} problem result must be in : \n {availableResults}"
            )
            return False

    def Results_Set_Iteration_Summary(self, text: str, remove: bool = False) -> None:
        """Sets and print the iteration's summary."""
        end = "\r" if remove else "\n"
        terminal.print_color(text, end=end)

    def Results_Get_Iteration_Summary(self) -> str:
        """Returns the iteration's summary, empty when the simulation specifies none."""
        return ""

    def Results_Set_Bc_Summary(self) -> None:
        """Sets the simulation loading summary."""

    def Results_Get_Bc_Summary(self) -> str:
        """Returns the simulation loading summary, empty when the simulation specifies none."""
        return ""

    def Results_Reshape_values_n(
        self, values_n: _types.FloatArray, nodeValues: bool
    ) -> _types.FloatArray:
        """Node values ``(Nn, ...)`` or raveled, at nodes or averaged over each element's nodes."""
        mesh = self.mesh
        Nn = mesh.num_nodes
        if values_n.size % Nn != 0:
            raise ValueError(f"{values_n.size} values cannot be at the {Nn} nodes.")
        is1d = values_n.ndim == 1
        values_n = values_n.reshape(Nn, -1)

        if nodeValues:
            return values_n.ravel() if is1d else values_n

        # element order matches get_list_group_elem(dim) / get_node_values
        values_e = np.concatenate(
            [
                np.mean(values_n[groupElem.connect], axis=1)
                for groupElem in mesh.get_list_group_elem(mesh.dim)
            ]
        )
        return values_e.ravel() if is1d else values_e

    def Results_Reshape_values_e(
        self, values_e: _types.FloatArray, nodeValues: bool
    ) -> _types.FloatArray:
        """Element values ``(Ne, ...)`` or raveled, on elements or averaged at nodes; at nodes collective on a partitioned mesh, the ghost rows their owners'."""
        mesh = self.mesh
        Ne = mesh.num_elements
        if values_e.size % Ne != 0:
            raise ValueError(f"{values_e.size} values cannot be on the {Ne} elements.")
        is1d = values_e.ndim == 1
        values_e = values_e.reshape(Ne, -1)

        if not nodeValues:
            return values_e.ravel() if is1d else values_e

        # exact on the owned rows only
        values_n = mesh.get_node_values(values_e)
        mpi._scatter_forward(values_n, mesh._get_function_space()._get_exchange())
        return values_n.ravel() if is1d else values_n

    def Save(
        self,
        folder: str,
        filename: str = "simulation",
        gather=False,
        additionalInfos: str = "",
    ) -> str | None:
        """Saves the simulation as 'filename.pickle' and its summary in the folder; on a partitioned mesh, each rank its partition in 'Rank{r}/', the iterations kept in memory written to it as `Save_Iter` would. Collective unless `mpi.gather`."""

        if mpi.gather:
            self._gather()
            if mpi.RANK != 0:
                return None

        comm = self.mesh.comm
        root = folder if comm is None else paths.join(folder, f"Rank{comm.Get_rank()}")
        path_simu = paths.join(root, f"{filename}.pickle", mkdir=True)

        # meshes read from the folder they were saved in, before it changes
        list_mesh = []
        for i in range(self.Nmesh):
            path = paths.join(root, "Meshes", f"mesh{i}.pickle", mkdir=True)
            self.__Get_mesh(i)._dump(path)
            list_mesh.append(os.path.relpath(path, folder))
        self.__listMesh = list_mesh
        self.folder = folder

        # the rank's rows of the iterations kept in memory, in the same files as Save_Iter's
        if comm is not None:
            isRoot = comm.Get_rank() == 0
            # an earlier serial save would read first, one over more ranks as this one's
            if isRoot and paths.exists(old := paths.join(folder, f"{filename}.pickle")):
                os.remove(old)
            stale = comm.Get_size()
            while isRoot and paths.exists(
                old := paths.join(folder, f"Rank{stale}", f"{filename}.pickle")
            ):
                os.remove(old)
                stale += 1
            _iterations.Write_memory(self.__list_results, folder, comm)

        def dump() -> None:
            with open(path_simu, "wb") as file:
                pickle.dump(self, file)

        if comm is None:
            dump()
        else:
            # every rank's file written before any rank loads one
            _iterations._Collectively(comm, dump)

        # Save simulation summary
        path_summary = paths.join(folder, "summary.txt", mkdir=True)
        summary = f"Simulation completed on: {datetime.now()}\n"
        summary += f"version: {__version__}"
        if mpi.SIZE > 1:
            summary += f"\nNproc: {mpi.SIZE}"
        summary += str(self)
        if str(additionalInfos) != "":
            summary += terminal.section("Additional information", False)
            summary += "\n" + str(additionalInfos)

        if mpi.RANK == 0:
            with open(path_summary, "w", encoding="utf8") as file:
                file.write(summary)

            path = folder.replace(paths.EASYFEA_DIR, "")
            terminal.print_color(f"Saved simulation and summary in:\n{path}\n", "green")

        return path_simu

    @staticmethod
    @cache
    def __PETSc_Has(package: str) -> bool:
        """Whether petsc4py is usable and its PETSc build ships `package`."""
        PETSc = _Get_PETSc()
        return PETSc is not None and PETSc.Sys.hasExternalPackage(package)

    @staticmethod
    def __Placed_per_element(
        values: list[np.ndarray], rankMeshes: list[Mesh], wholeMesh: Mesh
    ) -> np.ndarray:
        """One value per element of `wholeMesh`, its main groups end to end, from every rank's on its mesh: the rows each rank owns placed at their global ids."""
        parts: dict[ElemType, list[tuple[_types.IntArray, np.ndarray]]] = {}
        for value, mesh in zip(values, rankMeshes):
            groups = mesh.get_list_group_elem()
            splits = np.cumsum([groupElem.num_elements for groupElem in groups])[:-1]
            for groupElem, part in zip(groups, np.split(value, splits)):
                owned = mpi._owned(groupElem._element_owners, groupElem.rank)
                rows = (groupElem._global_elements[owned], part[owned])
                parts.setdefault(groupElem.elem_type, []).append(rows)
        return np.concatenate(
            [
                mpi._place_rows(parts[groupElem.elem_type], groupElem.num_elements)
                for groupElem in wholeMesh.get_list_group_elem()
            ]
        )


def Load_Simu(folder: str, filename: str = "simulation", gather=False) -> _Simu:
    """Loads the simulation from the specified folder; under MPI a simulation saved over as many ranks, each rank its partition, to resume it.

    Parameters
    ----------
    folder : str
        simulation's folder.
    filename : str, optional
        The simualtion's name, by default "simulation".
    mpi.gather : bool, optional
        mpi.gather simu on root rank, by default False.

    Returns
    -------
    _Simu
        The loaded simulation.
    """

    path_simu = paths.join(folder, f"{filename}.pickle")
    ranks = 0
    while paths.exists(paths.join(folder, f"Rank{ranks}", f"{filename}.pickle")):
        ranks += 1
    if mpi.SIZE > 1:
        if ranks != mpi.SIZE:
            raise ValueError(
                f"{folder} holds a simulation saved over {ranks or 1} rank(s): load it on as many, not {mpi.SIZE}."
            )
        path_simu = paths.join(folder, f"Rank{mpi.RANK}", f"{filename}.pickle")
    elif ranks > 0 and not paths.exists(path_simu):
        rank_paths = [
            paths.join(folder, f"Rank{r}", f"{filename}.pickle") for r in range(ranks)
        ]
        simus = [__Load_pickle(path, folder) for path in rank_paths]
        if any(simu is None for simu in simus):
            return None  # type: ignore [return-value]
        simus[0]._Assemble_ranks(simus)
        return simus[0]
    assert paths.exists(path_simu), f"The file {path_simu} cannot be found."

    if mpi.SIZE > 1:
        simu = _iterations._Collectively(mpi.COMM, __Loaded, path_simu, folder)
    else:
        simu = __Load_pickle(path_simu, folder)
    if simu is None:
        return None  # type: ignore [return-value]
    # the same partition on the same ranks: shared again
    simu.mesh.is_partitioned = mpi.SIZE > 1

    if mpi.gather:
        simu._gather()
    return simu


def __Loaded(path: str, folder: str) -> _Simu:
    """:func:`__Load_pickle`, raising when the file is empty."""
    simu = __Load_pickle(path, folder)
    if simu is None:
        raise ValueError(f"{path} is empty or corrupted.")
    return simu


def __Load_pickle(path: str, folder: str) -> _Simu:
    """The simulation pickled to `path`, saved in `folder`; None when the file is empty."""
    try:
        with open(path, "rb") as file:
            simu: _Simu = pickle.load(file)
    except EOFError:
        terminal.print_error(f"The file:\n{path}\nis empty or corrupted.")
        return None  # type: ignore [return-value]
    simu.folder = folder
    return simu
