# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""System: numbering of the unknowns, the solve with its constraints."""

import pickle

import numpy as np
import pytest
from scipy import sparse

from easyfea.solvers._backends import get_backend
from easyfea.solvers._constraints import Constraints, LagrangeConstraint, ResolType
from easyfea.solvers._system import System, _lagrange, _penalty, _residual_norm

# A = tridiag(-1, 2, -1) of size 4
A = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(4, 4), format="csr")
b = np.array([1.0, 0.0, 0.0, 1.0])
scipy_backend = get_backend("SCIPY")


def _no_constraint() -> Constraints:
    return Constraints(np.empty(0, dtype=int), np.empty(0))


def test_system_set_known_numbers_the_unknowns_in_order():
    system = System()
    system.set_known(np.array([True, False, False, True]), None)
    assert system.rows.tolist() == [1, 2]
    assert system.ids.tolist() == [-1, 0, 1, -1]
    assert system.known.tolist() == [True, False, False, True]


def test_system_norm_is_the_2_norm_without_partition():
    assert System().norm(np.array([3.0, 4.0]), None) == 5.0


def test_system_get_exchange_is_none_unless_shared():
    assert System().get_exchange(None) is None


def test_system_pickles_without_its_petsc_solver():
    restored = pickle.loads(pickle.dumps(System()))
    assert restored.rows.size == 0


def test_system_solve_solves_a_without_constraint():
    dx, rhs_norm = System().solve(
        A, b, np.zeros(4), _no_constraint(), scipy_backend, None
    )
    assert np.allclose(A @ dx, b)
    assert np.isclose(rhs_norm, np.linalg.norm(b))


def test_system_solve_returns_an_increment_meeting_the_known_values():
    constraints = Constraints(np.array([0]), np.array([2.0]))
    x = np.array([1.0, 0.0, 0.0, 0.0])
    dx, _ = System().solve(A, b, x, constraints, scipy_backend, None)
    assert np.isclose((x + dx)[0], 2.0)
    assert np.allclose((A @ dx)[1:], b[1:])


def test_system_solve_meets_a_lagrange_constraint():
    lagrange = LagrangeConstraint(np.array([1, 2]), np.array([1.0, 1.0]), 3.0)
    constraints = Constraints(np.array([0]), np.array([0.0]), (lagrange,))
    dx, _ = System().solve(A, b, np.zeros(4), constraints, scipy_backend, None)
    assert dx.size == 4
    assert np.isclose(dx[1] + dx[2], 3.0)


def test_system_solve_with_penalty_meets_the_known_values():
    constraints = Constraints(np.array([0]), np.array([1.0]), (), ResolType.R3)
    dx, _ = System().solve(A, b, np.zeros(4), constraints, scipy_backend, None)
    assert np.isclose(dx[0], 1.0)


def test_system_solve_rejects_an_iterative_backend_on_a_saddle_point():
    lagrange = LagrangeConstraint(np.array([1]), np.array([1.0]), 1.0)
    constraints = Constraints(np.empty(0, dtype=int), np.empty(0), (lagrange,))
    with pytest.raises(ValueError, match="saddle point"):
        System().solve(A, b, np.zeros(4), constraints, get_backend("CG"), None)


def test_lagrange_grows_a_and_b_by_one_row_per_constraint():
    lagrange = LagrangeConstraint(np.array([0, 1]), np.array([1.0, 2.0]), 4.0)
    big_A, big_b = _lagrange(A, b, [lagrange], None)
    alpha = 2.0
    assert big_A.shape == (5, 5)
    assert big_A[4, 0] == alpha * 1.0 and big_A[1, 4] == alpha * 2.0
    assert big_b[4] == alpha * 4.0


def test_lagrange_refuses_mpi():
    class Comm: ...

    with pytest.raises(NotImplementedError):
        _lagrange(A, b, [], Comm())


def test_penalty_replaces_known_rows_by_the_identity():
    known = np.array([True, False, False, False])
    new_A, new_b, new_known = _penalty(A, b, np.array([5.0, 0, 0, 0]), known)
    assert new_A[0].toarray().tolist() == [[1.0, 0.0, 0.0, 0.0]]
    assert new_b[0] == 5.0 and new_b[1] == b[1]
    assert not new_known.any()


def test_residual_norm_is_the_2_norm():
    assert _residual_norm(np.array([3.0, 4.0]), None) == 5.0


def test_residual_norm_raises_on_nan():
    with pytest.raises(FloatingPointError):
        _residual_norm(np.array([np.nan]), None)
