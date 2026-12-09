# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The `_Problem` protocol: a system, its comm, A and b and constraints at an iterate."""

from typing import Any, Protocol

from scipy import sparse

from ..utilities import _types
from ._constraints import Constraints
from ._system import System


class _Problem(Protocol):
    """A problem to solve: its system, `comm` (None = no reduction), A and b at `x`, and the constraints at `x`."""

    @property
    def system(self) -> System: ...

    @property
    def comm(self) -> Any: ...

    def assemble_system(
        self, x: _types.FloatArray
    ) -> tuple[sparse.csr_matrix, _types.FloatArray]: ...

    def get_constraints(self, x: _types.FloatArray) -> Constraints: ...
