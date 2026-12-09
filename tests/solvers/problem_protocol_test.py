# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The `_Problem` protocol: what a problem must provide."""

import numpy as np
from scipy import sparse

from easyfea.solvers._constraints import Constraints
from easyfea.solvers._problem_protocol import _Problem
from easyfea.solvers._system import System


class _Identity:
    """The smallest problem: A = I, b = 1."""

    system = System()
    comm = None

    def assemble_system(self, x):
        return sparse.identity(x.size, format="csr"), np.ones(x.size)

    def get_constraints(self, x):
        return Constraints(np.empty(0, dtype=int), np.empty(0))


def test_problem_is_a_static_protocol_a_plain_class_satisfies():
    problem: _Problem = _Identity()
    A, b = problem.assemble_system(np.zeros(3))
    assert A.shape == (3, 3) and b.shape == (3,)
    assert problem.get_constraints(np.zeros(3)).known_dofs.size == 0
