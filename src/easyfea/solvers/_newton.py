# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Nonlinear strategies over a `_Problem`, through its `System`: Newton-Raphson."""

from typing import Protocol

from ..utilities import _params, _types
from ..utilities import mpi
from ._backends import Backend
from ._problem_protocol import _Problem


class NotConvergedError(AssertionError):
    """Newton ran out of iterations."""


class NonlinearStrategy(Protocol):
    """Solves a `_Problem` from `x0`: x and b's norm per iteration. Collective on `problem.comm`."""

    def __call__(
        self, problem: _Problem, backend: Backend, x0: _types.FloatArray
    ) -> tuple[_types.FloatArray, list[float]]: ...


class Newton:
    """Newton-Raphson, `x += dx` until b's norm, its ratio to the first or the owned `|dx|` is under its tolerance."""

    abs_tol = _params.IntervalooScalarParameter(0, 1)
    """tolerance on b's norm"""

    rel_tol = _params.IntervalooScalarParameter(0, 1)
    """tolerance on b's norm over the first"""

    inc_tol = _params.IntervalooScalarParameter(0, 1)
    """tolerance on the owned `|dx|`"""

    max_iter = _params.IntAboveParameter(1)
    """iterations before `NotConvergedError`"""

    def __init__(
        self,
        abs_tol: float = 1.0e-6,
        rel_tol: float = 1.0e-10,
        inc_tol: float = 1.0e-11,
        max_iter: int = 20,
        verbosity: bool = True,
    ) -> None:
        self.abs_tol = abs_tol
        self.rel_tol = rel_tol
        self.inc_tol = inc_tol
        self.max_iter = max_iter
        self.verbosity = verbosity

    def __call__(
        self, problem: _Problem, backend: Backend, x0: _types.FloatArray
    ) -> tuple[_types.FloatArray, list[float]]:
        system, comm = problem.system, problem.comm
        x = x0.copy()
        norms: list[float] = []
        for _ in range(self.max_iter):
            A, b = problem.assemble_system(x)
            dx, rhs_norm = system.solve(
                A,
                b,
                x,
                problem.get_constraints(x),
                backend,
                comm,
            )
            x += dx
            norms.append(rhs_norm)
            rel_norm = rhs_norm / norms[0] if norms[0] > 0 else 0.0
            if self.verbosity and mpi.RANK == 0:
                print(
                    f"At Newton iteration {len(norms)} relative norm is {rel_norm:14.12e}"
                )
            if (
                rhs_norm < self.abs_tol
                or rel_norm < self.rel_tol
                or system.norm(dx, comm) < self.inc_tol
            ):
                return x, norms
        raise NotConvergedError(f"Newton did not converge in {len(norms)} iterations.")
