# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Backends solving `A x = b`: scipy, pypardiso and PETSc."""

import os
import sys
import warnings
from enum import Enum
from functools import cache
from types import ModuleType
import numpy as np
from scipy import sparse
import scipy.sparse.linalg as sla
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable

from ..utilities import _types

from ..utilities import mpi

if TYPE_CHECKING:
    from ._system import System

try:
    import pypardiso

    CAN_USE_PYPARDISO = True
except ModuleNotFoundError:
    CAN_USE_PYPARDISO = False


@cache
def _get_petsc() -> ModuleType | None:
    """Returns the initialized `petsc4py.PETSc` module, or None if petsc4py is unusable."""
    had_btl = "OMPI_MCA_btl" in os.environ
    try:
        import petsc4py

        # Single-process (no mpirun): avoid OpenMPI TCP BTL hangs on some setups.
        # Only while MPI starts: a later `mpirun` from this process must not inherit it
        if mpi.COMM is None:
            os.environ.setdefault("OMPI_MCA_btl", "self")

        # must precede `from petsc4py import PETSc`, which would initialize PETSc with an empty command line
        petsc4py.init(
            [sys.argv[0], "-options_left", "no", *sys.argv[1:]], comm=mpi.COMM
        )

        from petsc4py import PETSc

        return PETSc

    except ImportError:
        return None

    except Exception as error:
        # installed but unusable, e.g. MPI fails to start: say why, once (cached)
        warnings.warn(
            f"petsc4py is installed but PETSc failed to initialize: {error!r}"
        )
        return None

    finally:
        if not had_btl:
            os.environ.pop("OMPI_MCA_btl", None)


@cache
def _has_petsc_package(package: str) -> bool:
    """Whether petsc4py is usable and its PETSc build ships `package`."""
    petsc = _get_petsc()
    return petsc is not None and petsc.Sys.hasExternalPackage(package)


class SolverType(str, Enum):
    r"""Solver type used to solve the linear system :math:`\Arm \, \mathrm{x} = \brm`"""

    PYPARDISO = "PYPARDISO"
    """pypardiso.spsolve"""

    PETSC = "PETSC"

    SCIPY = "SCIPY"
    """scipy.sparse.linalg.spsolve"""
    LSQ_LINEAR = "LSQ_LINEAR"
    """scipy.optimize.lsq_linear"""
    CG = "CG"
    """scipy.sparse.linalg.cg"""
    BICG = "BICG"
    """scipy.sparse.linalg.bicg"""
    GMRES = "GMRES"
    """scipy.sparse.linalg.gmres"""
    LGMRES = "LGMRES"
    """scipy.sparse.linalg.lgmres"""

    def __str__(self):
        return self.value


class Backend(ABC):
    """Solves `A x = b` for a `System`; `x0` the guess of x (an increment under Newton), padded with 0 past it."""

    def __init__(self, type: SolverType, x0: _types.FloatArray | None = None) -> None:
        self.type = type
        self.x0 = np.zeros(0) if x0 is None else x0

    def __str__(self) -> str:
        return str(self.type)

    @abstractmethod
    def solve(
        self, A: sparse.csr_matrix, b: _types.FloatArray, system: "System", comm
    ) -> _types.FloatArray:
        """x of `A x = b` on the rows it solves, 0 elsewhere. Collective on `comm`."""

    def _is_factoring_saddle(self) -> bool:
        """Whether it factors a saddle point."""
        return False

    def _describe(self) -> str:
        """Its name in an error."""
        return str(self.type)

    def check_saddle_point(self, is_saddle: Callable[[], bool]) -> None:
        """Rejects a backend that cannot factor a saddle point when `is_saddle()`: a direct one only, PETSc's LU through an external package (Mumps or SuperLU_dist under MPI)."""
        if self._is_factoring_saddle() or not is_saddle():
            return
        accepted = (
            "petsc with preonly, lu and mumps or superlu_dist"
            if mpi.SIZE > 1
            else "pypardiso, scipy or petsc with preonly, lu and an external package (mumps)"
        )
        raise ValueError(
            f"A saddle point (a zero diagonal block or Lagrange multipliers) only a direct solver factors: use {accepted}, not {self._describe()}."
        )

    def _get_x0(self, size: int) -> _types.FloatArray:
        x0 = np.zeros(size)
        x0[: self.x0.size] = self.x0
        return x0


class _Serial(Backend):
    """A serial backend, on every unknown."""

    def solve(self, A, b, system, comm):
        rows = np.flatnonzero(~system.known)
        x = np.zeros(b.size)
        x[rows] = self._solve_axb(A[rows][:, rows], b[rows], self._get_x0(b.size)[rows])
        return x

    @abstractmethod
    def _solve_axb(
        self, A: sparse.csr_matrix, b: _types.FloatArray, x0: _types.FloatArray
    ) -> _types.FloatArray: ...


class _Direct(_Serial):
    """scipy's or pypardiso's spsolve."""

    def _solve_axb(self, A, b, x0):
        if self.type == SolverType.PYPARDISO and CAN_USE_PYPARDISO:
            return pypardiso.spsolve(A, b)
        if self.type == SolverType.SCIPY:
            return sla.spsolve(A, b)
        raise NotImplementedError(f"{self.type} is not implemented.")

    def _is_factoring_saddle(self):
        return mpi.SIZE == 1


class _Iterative(_Serial):
    """scipy's cg, bicg, gmres or lgmres."""

    def _solve_axb(self, A, b, x0):
        if self.type == SolverType.CG:
            x, _ = sla.cg(A, b, x0, maxiter=None)
        elif self.type == SolverType.BICG:
            x, _ = sla.bicg(A, b, x0, maxiter=None)
        elif self.type == SolverType.GMRES:
            x, _ = sla.gmres(A, b, x0, maxiter=None)
        else:
            x, _ = sla.lgmres(A, b, x0)
        return x


class _LsqLinear(_Serial):
    """scipy's lsq_linear within the bounds `lb`, `ub`."""

    def __init__(self, x0=None, lb=None, ub=None) -> None:
        super().__init__(SolverType.LSQ_LINEAR, x0)
        self.lb = [] if lb is None else lb
        self.ub = [] if ub is None else ub

    def _solve_axb(self, A, b, x0):
        lb, ub = self.lb, self.ub
        assert len(lb) == len(ub) != 0
        from scipy.optimize import lsq_linear

        return lsq_linear(
            A,
            b,
            bounds=(lb, ub),
            tol=1e-10,
            method="trf",
            verbose=0,
        )["x"]


class _PETSc(Backend):
    """PETSc's KSP with `(ksp, pc, factor)` options, kept by the system, on its owned unknowns."""

    def __init__(self, options: tuple[str, str, str], x0=None) -> None:
        super().__init__(SolverType.PETSC, x0)
        self.options = options

    def __str__(self) -> str:
        return ", ".join(self.options)

    def solve(self, A, b, system, comm):
        x = np.zeros(b.size)
        x[system.rows] = system._petsc.solve(
            A,
            b,
            self._get_x0(b.size),
            system.ids,
            system.row_ids,
            self.options,
            comm,
        )
        return x

    def _is_factoring_saddle(self):
        ksp_type, pc_type, factor = self.options
        external = (
            factor in ("mumps", "superlu_dist") if mpi.SIZE > 1 else factor != "petsc"
        )
        return ksp_type == "preonly" and pc_type == "lu" and external

    def _describe(self):
        ksp_type, pc_type, factor = self.options
        return f"petsc ({ksp_type}, {pc_type}, {factor})"


def get_backend(
    solver_type: SolverType | str,
    options: tuple[str, str, str] | None = None,
    lb: _types.AnyArray | _types.Numbers | None = None,
    ub: _types.AnyArray | _types.Numbers | None = None,
    x0: _types.FloatArray | None = None,
) -> Backend:
    """The backend of a solver type: PETSc's `(ksp, pc, factor)` `options`, lsq_linear's bounds `lb`, `ub`, an initial guess `x0`."""
    solver_type = SolverType(solver_type)
    if solver_type == SolverType.PETSC:
        assert options is not None, "petsc needs its (ksp, pc, factor) options"
        return _PETSc(options, x0)
    if solver_type == SolverType.LSQ_LINEAR:
        return _LsqLinear(x0, lb, ub)
    if solver_type in (SolverType.PYPARDISO, SolverType.SCIPY):
        return _Direct(solver_type, x0)
    return _Iterative(solver_type, x0)


class _PETScSolver:
    """PETSc's KSP and Mat, kept: laid out again on new options, numbering or pattern, refilled on new values. Collective."""

    def __init__(self) -> None:
        self.__ksp: Any = None
        self.__matrix: Any = None
        self.__layout: tuple = ()
        """`(options, ids, row_ids, indptr, indices)` the Mat was laid out on, never written into"""
        self.__data: _types.FloatArray | None = None
        """the values it was filled with, never written into"""

    def solve(
        self,
        A: sparse.csr_matrix,
        b: _types.FloatArray,
        x0: _types.FloatArray,
        ids: _types.IntArray,
        row_ids: _types.IntArray,
        options: tuple[str, str, str],
        comm,
    ) -> _types.FloatArray:
        """x at the rows `row_ids` numbers of `A x = b`; `ids` numbers the columns, -1 dropped. Collective on `comm`."""
        petsc = _get_petsc()
        assert petsc is not None, "petsc4py is not available"
        layout = (options, ids, row_ids, A.indptr, A.indices)
        relayout = self.__ksp is None or not _is_same(layout, self.__layout)
        refill = relayout or not _is_same((A.data,), (self.__data,))
        relayout, refill = mpi.reduce_sum(np.array([relayout, refill], dtype=int), comm)
        if relayout:
            # two factorisations never held at once
            self.free()
            self.__create(petsc, A, ids, row_ids, options, comm)
            self.__layout = layout
        if refill:
            self.__matrix.setValuesCOO(A.data)
            self.__data = A.data

        rows = np.flatnonzero(row_ids >= 0)
        x, rhs = self.__matrix.createVecs()
        rhs.array[:] = b[rows]
        x.array[:] = x0[rows]
        self.__ksp.solve(rhs, x)
        values = x.array.copy()
        x.destroy()
        rhs.destroy()
        if not self.__ksp.is_converged:
            ksp_type, pc_type, factor = options
            raise Exception(
                f"petsc did not converge with ksp:{ksp_type}, pc:{pc_type} and solver:{factor}."
            )
        return values

    def __create(
        self,
        petsc: ModuleType,
        A: sparse.csr_matrix,
        ids: _types.IntArray,
        row_ids: _types.IntArray,
        options: tuple[str, str, str],
        comm,
    ) -> None:
        """KSP and Mat laid out on A's pattern and the numbering, unfilled."""
        ksp_type, pc_type, factor = options
        comm = comm or petsc.COMM_SELF
        size = int(np.count_nonzero(row_ids >= 0))
        # -1 rows and columns are dropped: ghost rows, known dofs
        row_map = petsc.LGMap().create(row_ids.astype(petsc.IntType), comm=comm)
        column_map = petsc.LGMap().create(ids.astype(petsc.IntType), comm=comm)
        matrix = petsc.Mat().create(comm=comm)
        matrix.setType("aij")
        matrix.setSizes(((size, None), (size, None)))
        matrix.setLGMap(row_map, column_map)
        row_map.destroy()
        column_map.destroy()
        # copies: PETSc overwrites them
        rows_coo = np.repeat(
            np.arange(A.shape[0], dtype=petsc.IntType), np.diff(A.indptr)
        )
        matrix.setPreallocationCOOLocal(rows_coo, A.indices.astype(petsc.IntType))

        ksp = petsc.KSP().create(comm=comm)
        ksp.setOperators(matrix)
        ksp.setType(ksp_type)
        pc = ksp.getPC()
        pc.setType(pc_type)
        pc.setFactorSolverType(factor)
        petsc_options = petsc.Options()
        if factor == "mumps":
            if not petsc_options.hasName("mat_mumps_icntl_20"):
                # centralised right-hand side, see the warning; a no-op on one process
                petsc_options.setValue("mat_mumps_icntl_20", 0)
            elif (
                comm.Get_size() > 1 and petsc_options.getInt("mat_mumps_icntl_20") == 10
            ):
                warnings.warn(
                    "mat_mumps_icntl_20 10 (distributed right-hand side) gave wrong solutions with Mumps 5.8.2 and 5.9.1 over several processes: set it to 0.",
                    RuntimeWarning,
                )
        ksp.setFromOptions()
        self.__ksp, self.__matrix = ksp, matrix

    def free(self) -> None:
        """Destroys the KSP and Mat. Collective on their communicator."""
        if self.__ksp is None:
            return
        ksp, matrix = self.__ksp, self.__matrix
        self.__ksp = self.__matrix = None
        self.__layout, self.__data = (), None
        # flush any remaining petsc4py reference cycles as suggested here:
        # https://gitlab.com/petsc/petsc/-/work_items/1309
        petsc = _get_petsc()
        assert petsc is not None
        petsc.garbage_cleanup(ksp.getComm())
        ksp.destroy()
        matrix.destroy()


def _is_same(a: tuple, b: tuple) -> bool:
    """Whether two tuples of arrays and values are equal item by item; the same array object is equal."""
    return len(a) == len(b) and all(
        u is v or (np.array_equal(u, v) if isinstance(u, np.ndarray) else u == v)
        for u, v in zip(a, b)
    )
