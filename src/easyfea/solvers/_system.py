# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Linear system `A x = b` of one problem."""

import numpy as np
from scipy import sparse

from ..utilities import Tic, _types
from ..utilities import mpi

from ._backends import Backend, _PETScSolver
from ._constraints import Constraints, LagrangeConstraint, ResolType


class System:
    """`A x = b` over a vector's rows: numbering, dof exchange and kept PETSc solver, A passed in; `comm` is passed in, never stored."""

    def __init__(
        self,
        owners: _types.IntArray | None = None,
        rank: int = 0,
        global_ids: _types.IntArray | None = None,
    ) -> None:
        """`owners` and `global_ids` of the vector's rows, None when not partitioned."""
        self.__owners = owners
        self.__rank = rank
        self.__global_ids = global_ids
        self.__exchange: mpi.Exchange | None = None
        self.__known: _types.BoolArray | None = None
        self.rows: _types.IntArray = np.empty(0, dtype=int)
        """the owned unknowns, in PETSc order"""
        self.ids: _types.IntArray = np.empty(0, dtype=np.int64)
        """PETSc id of each dof, -1 for a known one"""
        self.row_ids: _types.IntArray = np.empty(0, dtype=np.int64)
        """`ids`, -1 at the ghost rows"""
        self._petsc = _PETScSolver()
        """PETSc's KSP and Mat, kept for the PETSc backend"""

    def __getstate__(self) -> dict:
        # PETSc objects and graph communicators do not pickle
        return {
            **self.__dict__,
            "_System__exchange": None,
            "_petsc": _PETScSolver(),
        }

    def get_exchange(self, comm) -> mpi.Exchange | None:
        """mpi.Exchange of the vector's rows, None unless shared; built on first use. Collective on `comm`."""
        if self.__exchange is None and self.__global_ids is not None:
            assert self.__owners is not None
            self.__exchange = mpi._build_exchange(
                self.__global_ids, self.__owners, comm
            )
        return self.__exchange

    def _scatter_forward(self, values: np.ndarray, comm) -> None:
        """Copies onto the ghost rows of a vector of the problem their owners' values. Collective on `comm`."""
        mpi._scatter_forward(values, self.get_exchange(comm))

    def set_known(self, known: _types.BoolArray, comm) -> None:
        """Numbers the owned unknowns rank after rank, the multipliers last; kept while `known` holds. Collective on `comm`."""
        changed = self.__known is None or not np.array_equal(known, self.__known)
        if not mpi.reduce_max(changed, comm):
            return
        owned = np.zeros(known.size, dtype=bool)
        size = known.size if self.__owners is None else self.__owners.size
        owned[:size][mpi._get_owned(self.__owners, self.__rank)] = True
        # the multipliers on the last rank
        owned[size:] = comm is None or self.__rank == comm.Get_size() - 1
        self.__known = known
        self.rows = np.flatnonzero(owned & ~known)
        ids = np.full(known.size, -1, dtype=np.int64)
        ids[self.rows] = mpi.exscan_sum(self.rows.size, comm) + np.arange(
            self.rows.size
        )
        self._scatter_forward(ids, comm)
        self.ids = ids
        self.row_ids = np.where(owned, ids, -1)

    @property
    def known(self) -> _types.BoolArray:
        """The known dofs `set_known` numbered around."""
        assert self.__known is not None
        return self.__known

    def norm(self, values: _types.FloatArray, comm) -> float:
        """2-norm of the owned rows of a vector of the problem, the same on every rank. Collective on `comm`."""
        return float(
            np.sqrt(mpi.sum_owned(values**2, self.__owners, self.__rank, comm))
        )

    def free(self) -> None:
        """Destroys the kept PETSc solver. Collective."""
        self._petsc.free()

    def solve(
        self,
        A: sparse.csr_matrix,
        b: _types.FloatArray,
        x: _types.FloatArray,
        constraints: Constraints,
        backend: Backend,
        comm,
    ) -> tuple[_types.FloatArray, float]:
        """dx of `A dx = b` at x, `x + dx` meeting the constraints, A and b grown by one row per Lagrange constraint; b's residual norm over the owned dof rows. Collective on `comm`."""
        tic = Tic()
        list_lagrange_constraints = constraints.list_lagrange_constraints
        size = x.size
        assert b.size == size
        if list_lagrange_constraints:
            shifted = [
                lagrange_constraint._replace(
                    value=float(
                        lagrange_constraint.value
                        - lagrange_constraint.coefs @ x[lagrange_constraint.dofs]
                    )
                )
                for lagrange_constraint in list_lagrange_constraints
            ]
            A, b = _apply_lagrange(A, b, shifted, comm)
        known_dofs = constraints.known_dofs
        known = np.zeros(b.size, dtype=bool)
        known[known_dofs] = True
        dx = np.zeros(b.size)
        dx[known_dofs] = constraints.known_values - x[known_dofs]
        # the known values of the ghosts from their owner
        self._scatter_forward(dx, comm)
        if constraints.resolution == ResolType.R3:
            A, b, known = _apply_penalty(A, b, dx, known)
        self.set_known(known, comm)

        backend.check_saddle_point(
            lambda: bool(list_lagrange_constraints) or self.__has_zero_diagonal(A, comm)
        )

        # no known dof moved: no lift
        residual = b - A @ dx if dx.any() else b.copy()
        # the multipliers past the dofs
        rhs_norm = _compute_residual_norm(residual[self.rows[self.rows < size]], comm)

        dx += backend.solve(A, residual, self, comm)
        self._scatter_forward(dx, comm)
        tic.tac("Solver", f"Solve ({type(backend).__name__})", False)
        return dx[:size], rhs_norm

    def __has_zero_diagonal(self, A: sparse.csr_matrix, comm) -> bool:
        """Whether a numbered row has no diagonal entry, on any rank (a saddle point); only owned rows are complete under MPI."""
        diagonal = A.diagonal()[self.rows]
        return mpi.reduce_sum(int(np.count_nonzero(diagonal == 0)), comm) > 0


def _apply_lagrange(
    A: sparse.csr_matrix,
    b: _types.FloatArray,
    list_lagrange_constraints: list[LagrangeConstraint],
    comm,
) -> tuple[sparse.csr_matrix, _types.FloatArray]:
    """A and b grown by one row per Lagrange constraint, A augmented, both scaled by `max|A|`."""
    if comm is not None:
        raise NotImplementedError(
            "Simulations using Lagrangian boundary conditions are not yet supported in MPI environments."
        )
    alpha = float(np.abs(A.data).max(initial=0.0))
    size = b.size
    size_augmented = size + len(list_lagrange_constraints)
    b = np.concatenate([b, np.zeros(len(list_lagrange_constraints))])
    rows, cols, values = [], [], []
    for i, lagrange_constraint in enumerate(list_lagrange_constraints, size):
        dofs = lagrange_constraint.dofs
        line = np.full(dofs.size, i)
        rows += [line, dofs]
        cols += [dofs, line]
        values += [alpha * lagrange_constraint.coefs] * 2
        b[i] = alpha * lagrange_constraint.value
    # A's entries kept, explicit zeros included: the same pattern, the same ordering
    coo = A.tocoo()
    augmented = sparse.csr_matrix(
        (
            np.concatenate([coo.data, *values]),
            (np.concatenate([coo.row, *rows]), np.concatenate([coo.col, *cols])),
        ),
        shape=(size_augmented, size_augmented),
    )
    return augmented, b


def _apply_penalty(
    A: sparse.csr_matrix,
    b: _types.FloatArray,
    x: _types.FloatArray,
    known: _types.BoolArray,
) -> tuple[sparse.csr_matrix, _types.FloatArray, _types.BoolArray]:
    """A's known rows dropped, 1.0 on their diagonal, b's set to x's: every dof unknown."""
    weights = known.astype(float)
    A = (sparse.diags(1.0 - weights) @ A + sparse.diags(weights)).tocsr()
    b = np.where(known, x, b)
    return A, b, np.zeros_like(known)


def _compute_residual_norm(residual: _types.FloatArray, comm) -> float:
    """2-norm of the ranks' rows of `residual`; raises on NaN/Inf. Collective on `comm`."""
    rhs_norm = float(np.sqrt(mpi.reduce_sum(np.linalg.norm(residual) ** 2, comm)))
    if not np.isfinite(rhs_norm):
        raise FloatingPointError("The residual has NaN or Inf entries.")
    return rhs_norm
