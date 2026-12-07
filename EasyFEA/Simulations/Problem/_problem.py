# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Fields of a simulation solved as one system: their system, assembly and contributions."""

from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse

from ...fem import BoundaryCondition, operators
from ...solvers import Constraints, LagrangeConstraint, System
from ...solvers._backends import Backend
from ...solvers._problem_protocol import _Problem
from ...utilities import terminal, Tic, _types
from ...utilities import mpi
from ._assembly import Assembly
from ._dof_layout import DofLayout
from ._problem_type import ProblemType
from ._terms import _MATRICES, Term, _Slot_blocks, _Contribution
from ..TimeSchemes import Elliptic
from .._state import ROLES

if TYPE_CHECKING:
    from .._simu import _Simu, UnknownValues


class Problem(_Problem):
    """Fields of a simulation solved as one system ``[u | p | …]``: its system, assembly and contributions, kept until the mesh changes; linear, also its contributions and A."""

    def __init__(
        self,
        simu: "_Simu",
        problemTypes: tuple[ProblemType, ...],
        isNonLinear: bool = False,
    ) -> None:
        if len(set(problemTypes)) < len(problemTypes):
            raise ValueError(f"A field is given twice in {problemTypes}.")
        self.simu = simu
        self.problemTypes = problemTypes
        self.dofLayout = DofLayout(simu, problemTypes)
        self.isNonLinear = isNonLinear
        """whether the terms read the iterate"""
        self.needs_update = True
        """whether the contributions changed since last integrated"""
        self.__list_contribution: list[_Contribution] | None = None
        self.__A: sparse.csr_matrix | None = None
        """the kept A, read-only"""
        self.__ACoefs: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.__termRows: _types.BoolArray | None = None
        """rows a K, C or M term fills, kept until `need_update`"""
        self._loadNp1: _types.FloatArray | None = None
        """the end-of-step external load of the last b built, committed as the next step's F_n"""
        self.__pinnedFor: _types.BoolArray | None = None
        """the free dofs the pinned ones were found for"""
        self.__pinned: tuple[_types.IntArray, dict[ProblemType, _types.FloatArray]] = (
            np.empty(0, dtype=np.int64),
            {},
        )

    @property
    def comm(self):
        """The mesh's communicator, None = no reduction."""
        return self.simu.mesh.comm

    @cached_property
    def system(self) -> System:
        """The linear system."""
        owners, rank = self.dofLayout.Owners()
        globalIds = None
        if self.comm is not None:
            globalIds = self.dofLayout.GlobalIds()
        return System(owners, rank, globalIds)

    @cached_property
    def assembly(self) -> Assembly:
        """The assembly on `dofLayout`."""
        return Assembly(self.dofLayout)

    def Free(self) -> None:
        """Destroys the solver kept by the system. Collective."""
        if "system" in self.__dict__:
            self.system.free()

    def Check_monolithic(self) -> None:
        """Rejects what fields solved side by side cannot run yet; nothing for a field alone."""
        if len(self.problemTypes) == 1:
            return
        names = ", ".join(self.problemTypes)
        if not isinstance(self.simu.timeScheme, Elliptic):
            # each block would need its own time-scheme coefficients
            raise NotImplementedError(
                f"({names}) solved as one system supports the elliptic algorithm only, not {self.simu.timeScheme!r}."
            )
        if len(self.simu.Bc_Lagrange) > 0:
            raise NotImplementedError(
                f"({names}) solved as one system does not support Lagrange boundary conditions."
            )

    def __Get_trial(self, x: _types.FloatArray) -> "UnknownValues":
        """The trial solution of the iterate `x`: the fields views into `x`, the others committed."""
        trial = self.simu._Get_committed_unknown_values()
        for problemType, dofs in self.dofLayout.slices.items():
            trial[problemType] = x[dofs]
        return trial

    # ----------------------------------------------
    # Contributions
    # ----------------------------------------------

    def __Integrate_contributions(
        self, trial: "UnknownValues | None" = None
    ) -> list[_Contribution]:
        """The fields' contributions integrated at `trial` (default committed)."""
        if trial is None:
            trial = self.simu._Get_committed_unknown_values()
        self.needs_update = False
        return self.simu._Get_list_contribution(self.problemTypes, trial)

    def Get_contributions(self) -> list[_Contribution]:
        """The fields' contributions at the committed state, kept when linear."""
        if self.isNonLinear:
            return self.__Integrate_contributions()
        if self.__list_contribution is None:
            self.__list_contribution = self.__Integrate_contributions()
        return self.__list_contribution

    def need_update(self) -> None:
        """Marks the contributions stale, forgets them, A and the connected rows."""
        self.needs_update = True
        self.__termRows = None
        self.__list_contribution = None
        self.__A = None

    def __Get_load(self, list_contribution: list[_Contribution]) -> _types.FloatArray:
        """External load, Neumann + the F of `list_contribution`."""
        simu = self.simu
        dofs = self.dofLayout.Concatenate_dofs(simu.Bc_dofs_Neumann)
        dofsValues = self.dofLayout.Concatenate(simu.Bc_values_Neumann)

        load = np.zeros(self.dofLayout.Ndof, dtype=float)
        np.add.at(load, np.asarray(dofs, dtype=int), dofsValues)
        load += self.assembly.Get_load(list_contribution)
        return load

    def __Get_b(
        self, list_contribution: list[_Contribution], x: _types.FloatArray
    ) -> _types.FloatArray:
        """b of `A dx = b` at the iterate x: the external load at the evaluation point minus the internal forces of `list_contribution`."""
        simu = self.simu
        tic = Tic()

        u_n, v_n, a_n = (
            simu._state.Get_dofsValues(role, self.problemTypes) for role in ROLES
        )
        fields = tuple(
            problemType if problemType is not None and problemType.any() else None
            for problemType in simu.timeScheme.Evaluate(x, u_n, v_n, a_n)
        )
        F_np1 = self.__Get_load(list_contribution)
        F_n = simu._Get_load_n(self.problemTypes)
        load = simu.timeScheme.Evaluate_load(F_np1 if F_n is None else F_n, F_np1)
        self._loadNp1 = F_np1
        b = self.assembly.Get_b(list_contribution, load, fields)

        tic.tac("Matrix", f"b ({', '.join(self.problemTypes)})", simu._verbosity)

        return b

    def __Assemble_A(self, list_contribution, coefs) -> sparse.csr_matrix:
        """`assembly.Get_A`, timed."""
        tic = Tic()
        A = self.assembly.Get_A(list_contribution, coefs)
        tic.tac("Matrix", "Assemble A", self.simu._verbosity)
        return A

    def __Get_A(self) -> sparse.csr_matrix:
        """A for the time scheme at the committed state; linear, kept while the contributions and coefs hold."""
        if self.isNonLinear:
            return self.__Assemble_A(
                self.Get_contributions(), self.simu.timeScheme.coefs
            )
        coefs = self.simu.timeScheme.coefs
        if self.__A is None or coefs != self.__ACoefs:
            self.__A = self.__Assemble_A(self.Get_contributions(), coefs)
            self.__ACoefs = coefs
        return self.__A

    def assemble_system(
        self, x: _types.FloatArray | None = None
    ) -> tuple[sparse.csr_matrix, _types.FloatArray]:
        """A and b of `A dx = b` at the iterate x (default committed); linear, at x = 0 and `x` refused."""
        if self.isNonLinear:
            trial = (
                self.simu._Get_committed_unknown_values()
                if x is None
                else self.__Get_trial(x)
            )
            list_contribution = self.__Integrate_contributions(trial)
            A = self.__Assemble_A(list_contribution, self.simu.timeScheme.coefs)
            x = self.dofLayout.Concatenate(trial.__getitem__)
        else:
            if x is not None:
                raise ValueError("A linear problem's A and b do not depend on x.")
            list_contribution = self.Get_contributions()
            if any(contribution.slot == "R" for contribution in list_contribution):
                # R is integrated at u_n, not at x = 0
                raise ValueError(
                    "A term declaring an internal force R needs a nonlinear strategy: call `Solver_Set_Nonlinear_Strategy`, or declare a force independent of u in the F slot."
                )
            A = self.__Get_A()
            x = np.zeros(self.dofLayout.Ndof)
        return A, self.__Get_b(list_contribution, x)

    def Solve(self, backend: Backend) -> _types.FloatArray:
        """x of `A x = b`, one solve of a linear problem."""
        A, b = self.assemble_system()
        x, _ = self.system.solve(
            A,
            b,
            np.zeros(self.dofLayout.Ndof),
            self.constraints(),
            backend,
            self.simu.mesh.comm,
        )
        return x

    def Get_load(self) -> _types.FloatArray:
        """External load at the committed state, Neumann + the terms' F."""
        return self.__Get_load(self.Get_contributions())

    def Get_product(
        self, fields: tuple[_types.FloatArray | None, ...]
    ) -> _types.FloatArray:
        """`K·u + C·v + M·a` of the committed contributions, `fields = (u, v, a)`, a None skipped; complete on owned rows only."""
        return self.assembly.Get_product(self.Get_contributions(), fields)

    # ----------------------------------------------
    # Solve
    # ----------------------------------------------

    def constraints(self, x: _types.FloatArray | None = None) -> Constraints:
        """The known dofs at the Dirichlet values, orphan and pinned ones at x (default 0), every one at x when the scheme solves for a; the Lagrange constraints."""
        simu = self.simu
        knownDofs = np.flatnonzero(~self.Get_unknown_mask())
        target = np.zeros(self.dofLayout.Ndof) if x is None else x.copy()
        if simu.timeScheme.unknown != "a":
            dofs = self.dofLayout.Concatenate_dofs(simu.Bc_dofs_Dirichlet)
            dofs = np.asarray(dofs, dtype=int)
            target[dofs] = 0.0
            np.add.at(
                target, dofs, self.dofLayout.Concatenate(simu.Bc_values_Dirichlet)
            )

        list_lagrangeConstraint = tuple(
            LagrangeConstraint(
                condition.dofs,
                condition.lagrange_coefs.ravel(),
                float(condition.dofs_values[0]),
            )
            for condition in simu.Bc_Lagrange
            if condition.problem_type in self.problemTypes
        )
        return Constraints(
            knownDofs, target[knownDofs], list_lagrangeConstraint, simu._resolution
        )

    def __Get_free_mask(self) -> _types.BoolArray:
        """Whether each dof is free: not Dirichlet, not orphan."""
        dofs = self.dofLayout.Concatenate_dofs(self.simu.Bc_dofs_Dirichlet)
        free = np.ones(self.dofLayout.Ndof, dtype=bool)
        free[np.asarray(dofs, dtype=int)] = False
        free[self.__Get_orphan_dofs()] = False
        return free

    def Get_unknown_mask(self) -> _types.BoolArray:
        """Whether each dof is solved for: free and not pinned. Collective on `mesh.comm`."""
        unknown = self.__Get_free_mask()
        unknown[self.__Get_pinned(unknown)[0]] = False
        return unknown

    def __Get_orphan_dofs(self) -> _types.IntArray:
        """Dofs in no element and no Lagrange condition: known, 0 unless a Dirichlet value sets them, loads dropped."""
        return np.flatnonzero(~self.__Get_connected_rows())

    def __Get_connected_rows(self) -> _types.BoolArray:
        """Rows a K, C or M term fills on its groups, ghost elements included, and the Lagrange dofs; read from the committed terms, never integrated; a copy."""
        if self.__termRows is None:
            simu = self.simu
            committed = simu._Get_committed_unknown_values()
            termRows = np.zeros(self.dofLayout.Ndof, dtype=bool)
            terms = {
                problemType: simu.Get_terms(committed, problemType)
                for problemType in self.problemTypes
            }
            matrixRows: dict[Term, set[ProblemType]] = {}
            for term, slot, rows, _ in _Slot_blocks(terms):
                if slot in _MATRICES:
                    matrixRows.setdefault(term, set()).add(rows)
            for term, problemTypes in matrixRows.items():
                for (groupElem,) in term._Get_problemTypes_groups(simu, ()):
                    for rows in problemTypes:
                        termRows[self.assembly.Dofs_e(rows, groupElem)] = True
            self.__termRows = termRows
        lagrange = self.dofLayout.Concatenate_dofs(
            lambda problemType: BoundaryCondition.get_dofs(
                problemType,
                self.simu.Bc_Lagrange,  # type: ignore [arg-type]
            )
        )
        connected = self.__termRows.copy()
        connected[np.asarray(lagrange, dtype=int)] = True
        return connected

    def Warn_orphan_conditions(self) -> None:
        """Warns when a load or a Dirichlet condition touches an orphan dof. Collective on `mesh.comm`."""
        simu = self.simu
        orphans = self.__Get_orphan_dofs()
        touched = 0
        if orphans.size > 0:
            conditions = [
                self.dofLayout.Concatenate_dofs(Bc_dofs)
                for Bc_dofs in (simu.Bc_dofs_Neumann, simu.Bc_dofs_Dirichlet)
            ]
            orphans = np.intersect1d(orphans, simu.Get_dofs(self.problemTypes))
            touched = np.isin(orphans, np.concatenate(conditions)).sum()
        touched = mpi.reduce_sum(int(touched), simu.mesh.comm)
        if touched > 0:
            terminal.print_error(
                f"WARNING: {touched} dofs in no element carry a load or a Dirichlet condition: they stay at 0 (or the Dirichlet value), their loads dropped."
            )

    # ----------------------------------------------
    # Pinned dofs
    # ----------------------------------------------

    def __Get_pinned(
        self, free: _types.BoolArray
    ) -> tuple[_types.IntArray, dict[ProblemType, _types.FloatArray]]:
        """Dofs pinning the fields left free up to a constant, and their zero-mean weights, kept until `free` changes. Collective on `mesh.comm`."""
        if len(self.problemTypes) == 1:
            return np.empty(0, dtype=np.int64), {}
        stale = self.__pinnedFor is None or not np.array_equal(free, self.__pinnedFor)
        if mpi.reduce_max(stale, self.simu.mesh.comm):
            self.__pinned = self.__Find_pinned(free)
            self.__pinnedFor = free.copy()
        return self.__pinned

    def __Find_pinned(
        self, free: _types.BoolArray
    ) -> tuple[_types.IntArray, dict[ProblemType, _types.FloatArray]]:
        """DOF at global node 0 of each scalar field without a diagonal block whose constant the other fields' free equations are blind to, ``‖A_rc[free] · 1‖ ≤ ε ‖A_rc[free]‖``, and the field's zero-mean weights."""
        simu = self.simu
        committed = simu._Get_committed_unknown_values()
        terms = {
            problemType: simu.Get_terms(committed, problemType)
            for problemType in self.problemTypes
        }
        diagonal = {
            rows
            for _, slot, rows, cols in _Slot_blocks(terms)
            if slot in _MATRICES and rows == cols
        }
        A = self.__Get_A()
        owned = self.dofLayout._owned_mask()
        pinned: list[int] = []
        weights = {}
        comm = simu.mesh.comm
        for problemType, dofs in self.dofLayout.slices.items():
            if simu.Get_dof_n(problemType) != 1 or problemType in diagonal:
                continue
            isField = np.zeros(A.shape[0], dtype=bool)
            isField[dofs] = True
            # rows complete only where owned under MPI
            A_rc = A[:, isField][owned & free & ~isField]
            constant = mpi.reduce_sum(
                np.sum((A_rc @ np.ones(A_rc.shape[1])) ** 2), comm
            )
            scale = mpi.reduce_sum(A_rc.multiply(A_rc).sum(), comm)
            if constant <= (1e-10) ** 2 * scale:
                space = simu._Get_FunctionSpace(problemType)
                node = space.get_dof_nodes(np.flatnonzero(space.global_nodes == 0))
                pinned.extend(dofs.start + space.get_dofs(node, 1))
                weights[problemType] = self.__Get_weights(problemType)
        return np.asarray(pinned, dtype=np.int64), weights

    def __Get_weights(self, problemType: ProblemType) -> _types.FloatArray:
        """``∫ N_i dΩ`` of each node of a scalar field."""
        simu = self.simu
        space = simu._Get_FunctionSpace(problemType)
        weights = np.zeros(space.num_nodes)
        dim = simu.mesh.dim
        for groupElem, spaceGroup in zip(
            simu.mesh.get_list_group_elem(dim), space.get_list_group_elem(dim)
        ):
            V_e = operators.linear.v(spaceGroup)
            np.add.at(weights, space.get_assembly(groupElem, 1), V_e)
        return weights

    def Shift_pinned(self, x: _types.FloatArray) -> None:
        """Shifts each pinned field to zero mean, ``∫ field dΩ = 0`` with weights ``∫ N_i dΩ``, in place in `x`. Collective on `mesh.comm`."""
        simu = self.simu
        comm = simu.mesh.comm
        slices = self.dofLayout.slices
        _, dict_weights = self.__Get_pinned(self.__Get_free_mask())
        for problemType, weights in dict_weights.items():
            values = x[slices[problemType]]
            owned = simu.Get_dofs(problemType)
            mean = mpi.reduce_sum(
                weights[owned] @ values[owned], comm
            ) / mpi.reduce_sum(weights[owned].sum(), comm)
            values -= mean
