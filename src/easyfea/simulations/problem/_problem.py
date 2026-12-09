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
from ._terms import _MATRICES, Term, _get_slot_blocks, _Contribution
from ..time_schemes import Elliptic
from .._state import ROLES

if TYPE_CHECKING:
    from .._simu import _Simu, UnknownValues


class Problem(_Problem):
    """Fields of a simulation solved as one system ``[u | p | …]``: its system, assembly and contributions, kept until the mesh changes; linear, also its contributions and A."""

    def __init__(
        self,
        simu: "_Simu",
        problem_types: tuple[ProblemType, ...],
        is_nonlinear: bool = False,
    ) -> None:
        if len(set(problem_types)) < len(problem_types):
            raise ValueError(f"A field is given twice in {problem_types}.")
        self.simu = simu
        self.problem_types = problem_types
        self.dof_layout = DofLayout(simu, problem_types)
        self.is_nonlinear = is_nonlinear
        """whether the terms read the iterate"""
        self.needs_update = True
        """whether the contributions changed since last integrated"""
        self.__list_contribution: list[_Contribution] | None = None
        self.__A: sparse.csr_matrix | None = None
        """the kept A, read-only"""
        self.__A_coefs: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.__term_rows: _types.BoolArray | None = None
        """rows a K, C or M term fills, kept until `request_update`"""
        self._assembled_load: _types.FloatArray | None = None
        """the end-of-step external load f_tnp1 of the last `b` built; the solve commits it, and `_Simu._get_committed_load` returns it next step as f_tn (pending until then, committed after)"""
        self.__pinned_for: _types.BoolArray | None = None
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
        owners, rank = self.dof_layout.get_owners()
        global_ids = None
        if self.comm is not None:
            global_ids = self.dof_layout.get_global_ids()
        return System(owners, rank, global_ids)

    @cached_property
    def assembly(self) -> Assembly:
        """The assembly on `dof_layout`."""
        return Assembly(self.dof_layout)

    def free(self) -> None:
        """Destroys the solver kept by the system. Collective."""
        if "system" in self.__dict__:
            self.system.free()

    def check_monolithic(self) -> None:
        """Rejects what fields solved side by side cannot run yet; nothing for a field alone."""
        if len(self.problem_types) == 1:
            return
        names = ", ".join(self.problem_types)
        if not isinstance(self.simu.time_scheme, Elliptic):
            # each block would need its own time-scheme coefficients
            raise NotImplementedError(
                f"({names}) solved as one system supports the elliptic algorithm only, not {self.simu.time_scheme!r}."
            )
        if len(self.simu.list_bc_lagrange) > 0:
            raise NotImplementedError(
                f"({names}) solved as one system does not support Lagrange boundary conditions."
            )

    def __get_trial(self, x: _types.FloatArray) -> "UnknownValues":
        """The trial solution of the iterate `x`: the fields views into `x`, the others committed."""
        trial = self.simu._get_committed_unknown_values()
        for problem_type, dofs in self.dof_layout.slices.items():
            trial[problem_type] = x[dofs]
        return trial

    # ----------------------------------------------
    # Contributions
    # ----------------------------------------------

    def __integrate_contributions(
        self, trial: "UnknownValues | None" = None
    ) -> list[_Contribution]:
        """The fields' contributions integrated at `trial` (default committed)."""
        if trial is None:
            trial = self.simu._get_committed_unknown_values()
        self.needs_update = False
        return self.simu._get_list_contribution(self.problem_types, trial)

    def get_contributions(self) -> list[_Contribution]:
        """The fields' contributions at the committed state, kept when linear."""
        if self.is_nonlinear:
            return self.__integrate_contributions()
        if self.__list_contribution is None:
            self.__list_contribution = self.__integrate_contributions()
        return self.__list_contribution

    def request_update(self) -> None:
        """Marks the contributions stale, forgets them, A and the connected rows."""
        self.needs_update = True
        self.__term_rows = None
        self.__list_contribution = None
        self.__A = None

    def __get_load(self, list_contribution: list[_Contribution]) -> _types.FloatArray:
        """External load, Neumann + the F of `list_contribution`."""
        simu = self.simu
        dofs = self.dof_layout.concatenate_dofs(simu.get_bc_dofs_neumann)
        dofs_values = self.dof_layout.concatenate(simu.get_bc_values_neumann)

        load = np.zeros(self.dof_layout.num_dofs, dtype=float)
        np.add.at(load, np.asarray(dofs, dtype=int), dofs_values)
        load += self.assembly.get_load(list_contribution)
        return load

    def __assemble_vector(
        self, list_contribution: list[_Contribution], x: _types.FloatArray
    ) -> _types.FloatArray:
        """b of `A dx = b` at the iterate x: the external load at the evaluation point minus the internal forces of `list_contribution`."""
        simu = self.simu
        tic = Tic()

        u_tn, v_tn, a_tn = (
            simu._state.get_dofs_values(role, self.problem_types) for role in ROLES
        )
        fields = tuple(
            problem_type if problem_type is not None and problem_type.any() else None
            for problem_type in simu.time_scheme.evaluate_t(x, u_tn, v_tn, a_tn)
        )
        f_tnp1 = self.__get_load(list_contribution)
        f_tn = simu._get_committed_load(self.problem_types)
        load = simu.time_scheme.evaluate_load(f_tnp1 if f_tn is None else f_tn, f_tnp1)
        self._assembled_load = f_tnp1
        b = self.assembly.assemble_vector(list_contribution, load, fields)

        tic.tac("Matrix", f"b ({', '.join(self.problem_types)})", simu._verbosity)

        return b

    def __assemble_a(self, list_contribution, coefs) -> sparse.csr_matrix:
        """`assembly.assemble_matrix`, timed."""
        tic = Tic()
        A = self.assembly.assemble_matrix(list_contribution, coefs)
        tic.tac("Matrix", "Assemble A", self.simu._verbosity)
        return A

    def __assemble_matrix(self) -> sparse.csr_matrix:
        """A for the time scheme at the committed state; linear, kept while the contributions and coefs hold."""
        if self.is_nonlinear:
            return self.__assemble_a(
                self.get_contributions(), self.simu.time_scheme.coefs
            )
        coefs = self.simu.time_scheme.coefs
        if self.__A is None or coefs != self.__A_coefs:
            self.__A = self.__assemble_a(self.get_contributions(), coefs)
            self.__A_coefs = coefs
        return self.__A

    def assemble_system(
        self, x: _types.FloatArray | None = None
    ) -> tuple[sparse.csr_matrix, _types.FloatArray]:
        """A and b of `A dx = b` at the iterate x (default committed); linear, at x = 0 and `x` refused."""
        if self.is_nonlinear:
            trial = (
                self.simu._get_committed_unknown_values()
                if x is None
                else self.__get_trial(x)
            )
            list_contribution = self.__integrate_contributions(trial)
            A = self.__assemble_a(list_contribution, self.simu.time_scheme.coefs)
            x = self.dof_layout.concatenate(trial.__getitem__)
        else:
            if x is not None:
                raise ValueError("A linear problem's A and b do not depend on x.")
            list_contribution = self.get_contributions()
            if any(contribution.slot == "R" for contribution in list_contribution):
                # R is integrated at u_n, not at x = 0
                raise ValueError(
                    "A term declaring an internal force R needs a nonlinear strategy: call `set_solver_nonlinear_strategy`, or declare a force independent of u in the F slot."
                )
            A = self.__assemble_matrix()
            x = np.zeros(self.dof_layout.num_dofs)
        return A, self.__assemble_vector(list_contribution, x)

    def solve(self, backend: Backend) -> _types.FloatArray:
        """x of `A x = b`, one solve of a linear problem."""
        A, b = self.assemble_system()
        x, _ = self.system.solve(
            A,
            b,
            np.zeros(self.dof_layout.num_dofs),
            self.get_constraints(),
            backend,
            self.simu.mesh.comm,
        )
        return x

    def get_load(self) -> _types.FloatArray:
        """External load at the committed state, Neumann + the terms' F."""
        return self.__get_load(self.get_contributions())

    def get_product(
        self, fields: tuple[_types.FloatArray | None, ...]
    ) -> _types.FloatArray:
        """`K·u + C·v + M·a` of the committed contributions, `fields = (u, v, a)`, a None skipped; complete on owned rows only."""
        return self.assembly.get_product(self.get_contributions(), fields)

    # ----------------------------------------------
    # Solve
    # ----------------------------------------------

    def get_constraints(self, x: _types.FloatArray | None = None) -> Constraints:
        """The known dofs at the Dirichlet values, orphan and pinned ones at x (default 0), every one at x when the scheme solves for a; the Lagrange constraints."""
        simu = self.simu
        known_dofs = np.flatnonzero(~self.get_unknown_mask())
        target = np.zeros(self.dof_layout.num_dofs) if x is None else x.copy()
        if simu.time_scheme.unknown != "a":
            dofs = self.dof_layout.concatenate_dofs(simu.get_bc_dofs_dirichlet)
            dofs = np.asarray(dofs, dtype=int)
            target[dofs] = 0.0
            np.add.at(
                target, dofs, self.dof_layout.concatenate(simu.get_bc_values_dirichlet)
            )

        list_lagrange_constraints = tuple(
            LagrangeConstraint(
                condition.dofs,
                condition.lagrange_coefs.ravel(),
                float(condition.dofs_values[0]),
            )
            for condition in simu.list_bc_lagrange
            if condition.problem_type in self.problem_types
        )
        return Constraints(
            known_dofs, target[known_dofs], list_lagrange_constraints, simu._resolution
        )

    def __get_free_mask(self) -> _types.BoolArray:
        """Whether each dof is free: not Dirichlet, not orphan."""
        dofs = self.dof_layout.concatenate_dofs(self.simu.get_bc_dofs_dirichlet)
        free = np.ones(self.dof_layout.num_dofs, dtype=bool)
        free[np.asarray(dofs, dtype=int)] = False
        free[self.__get_orphan_dofs()] = False
        return free

    def get_unknown_mask(self) -> _types.BoolArray:
        """Whether each dof is solved for: free and not pinned. Collective on `mesh.comm`."""
        unknown = self.__get_free_mask()
        unknown[self.__get_pinned(unknown)[0]] = False
        return unknown

    def __get_orphan_dofs(self) -> _types.IntArray:
        """Dofs in no element and no Lagrange condition: known, 0 unless a Dirichlet value sets them, loads dropped."""
        return np.flatnonzero(~self.__get_connected_rows())

    def __get_connected_rows(self) -> _types.BoolArray:
        """Rows a K, C or M term fills on its groups, ghost elements included, and the Lagrange dofs; read from the committed terms, never integrated; a copy."""
        if self.__term_rows is None:
            simu = self.simu
            committed = simu._get_committed_unknown_values()
            term_rows = np.zeros(self.dof_layout.num_dofs, dtype=bool)
            terms = {
                problem_type: simu.get_terms(committed, problem_type)
                for problem_type in self.problem_types
            }
            matrix_rows: dict[Term, set[ProblemType]] = {}
            for term, slot, rows, _ in _get_slot_blocks(terms):
                if slot in _MATRICES:
                    matrix_rows.setdefault(term, set()).add(rows)
            for term, problem_types in matrix_rows.items():
                for (group_elem,) in term._get_problem_types_groups(simu, ()):
                    for rows in problem_types:
                        term_rows[self.assembly.get_dofs(rows, group_elem)] = True
            self.__term_rows = term_rows
        lagrange = self.dof_layout.concatenate_dofs(
            lambda problem_type: BoundaryCondition.get_dofs(
                problem_type,
                self.simu.list_bc_lagrange,  # type: ignore [arg-type]
            )
        )
        connected = self.__term_rows.copy()
        connected[np.asarray(lagrange, dtype=int)] = True
        return connected

    def warn_orphan_conditions(self) -> None:
        """Warns when a load or a Dirichlet condition touches an orphan dof. Collective on `mesh.comm`."""
        simu = self.simu
        orphans = self.__get_orphan_dofs()
        touched = 0
        if orphans.size > 0:
            conditions = [
                self.dof_layout.concatenate_dofs(bc_dofs)
                for bc_dofs in (simu.get_bc_dofs_neumann, simu.get_bc_dofs_dirichlet)
            ]
            orphans = np.intersect1d(orphans, simu.get_dofs(self.problem_types))
            touched = np.isin(orphans, np.concatenate(conditions)).sum()
        touched = mpi.reduce_sum(int(touched), simu.mesh.comm)
        if touched > 0:
            terminal.print_error(
                f"WARNING: {touched} dofs in no element carry a load or a Dirichlet condition: they stay at 0 (or the Dirichlet value), their loads dropped."
            )

    # ----------------------------------------------
    # Pinned dofs
    # ----------------------------------------------

    def __get_pinned(
        self, free: _types.BoolArray
    ) -> tuple[_types.IntArray, dict[ProblemType, _types.FloatArray]]:
        """Dofs pinning the fields left free up to a constant, and their zero-mean weights, kept until `free` changes. Collective on `mesh.comm`."""
        if len(self.problem_types) == 1:
            return np.empty(0, dtype=np.int64), {}
        stale = self.__pinned_for is None or not np.array_equal(free, self.__pinned_for)
        if mpi.reduce_max(stale, self.simu.mesh.comm):
            self.__pinned = self.__find_pinned(free)
            self.__pinned_for = free.copy()
        return self.__pinned

    def __find_pinned(
        self, free: _types.BoolArray
    ) -> tuple[_types.IntArray, dict[ProblemType, _types.FloatArray]]:
        """DOF at global node 0 of each scalar field without a diagonal block whose constant the other fields' free equations are blind to, ``‖A_rc[free] · 1‖ ≤ ε ‖A_rc[free]‖``, and the field's zero-mean weights."""
        simu = self.simu
        committed = simu._get_committed_unknown_values()
        terms = {
            problem_type: simu.get_terms(committed, problem_type)
            for problem_type in self.problem_types
        }
        diagonal = {
            rows
            for _, slot, rows, cols in _get_slot_blocks(terms)
            if slot in _MATRICES and rows == cols
        }
        A = self.__assemble_matrix()
        owned = self.dof_layout.get_owned_mask()
        pinned: list[int] = []
        weights = {}
        comm = simu.mesh.comm
        for problem_type, dofs in self.dof_layout.slices.items():
            if (
                simu.get_num_dofs_per_node(problem_type) != 1
                or problem_type in diagonal
            ):
                continue
            is_field = np.zeros(A.shape[0], dtype=bool)
            is_field[dofs] = True
            # rows complete only where owned under MPI
            A_rc = A[:, is_field][owned & free & ~is_field]
            constant = mpi.reduce_sum(
                np.sum((A_rc @ np.ones(A_rc.shape[1])) ** 2), comm
            )
            scale = mpi.reduce_sum(A_rc.multiply(A_rc).sum(), comm)
            if constant <= (1e-10) ** 2 * scale:
                space = simu._get_function_space(problem_type)
                node = space.get_dof_nodes(np.flatnonzero(space.global_nodes == 0))
                pinned.extend(dofs.start + space.get_dofs(node, 1))
                weights[problem_type] = self.__get_weights(problem_type)
        return np.asarray(pinned, dtype=np.int64), weights

    def __get_weights(self, problem_type: ProblemType) -> _types.FloatArray:
        """``∫ N_i dΩ`` of each node of a scalar field."""
        simu = self.simu
        space = simu._get_function_space(problem_type)
        weights = np.zeros(space.num_nodes)
        dim = simu.mesh.dim
        for group_elem, space_group in zip(
            simu.mesh.get_list_group_elem(dim), space.get_list_group_elem(dim)
        ):
            V_e = operators.linear.v(space_group)
            np.add.at(weights, space.get_assembly(group_elem, 1), V_e)
        return weights

    def shift_pinned(self, x: _types.FloatArray) -> None:
        """Shifts each pinned field to zero mean, ``∫ field dΩ = 0`` with weights ``∫ N_i dΩ``, in place in `x`. Collective on `mesh.comm`."""
        simu = self.simu
        comm = simu.mesh.comm
        slices = self.dof_layout.slices
        _, dict_weights = self.__get_pinned(self.__get_free_mask())
        for problem_type, weights in dict_weights.items():
            values = x[slices[problem_type]]
            owned = simu.get_dofs(problem_type)
            mean = mpi.reduce_sum(
                weights[owned] @ values[owned], comm
            ) / mpi.reduce_sum(weights[owned].sum(), comm)
            values -= mean
