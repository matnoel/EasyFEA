# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""System: numbering of the unknowns, the solve with its constraints."""

import pickle

import numpy as np
import pytest
from scipy import sparse

from easyfea.utilities import mpi
from tests.simulations import _ranks
from easyfea.solvers._backends import get_backend
from easyfea.solvers._constraints import Constraints, LagrangeConstraint, ResolType
from easyfea.solvers._system import (
    System,
    _apply_lagrange,
    _apply_penalty,
    _compute_residual_norm,
)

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
    big_A, big_b = _apply_lagrange(A, b, [lagrange], None)
    alpha = 2.0
    assert big_A.shape == (5, 5)
    assert big_A[4, 0] == alpha * 1.0 and big_A[1, 4] == alpha * 2.0
    assert big_b[4] == alpha * 4.0


def test_lagrange_refuses_mpi():
    class Comm: ...

    with pytest.raises(NotImplementedError):
        _apply_lagrange(A, b, [], Comm())


def test_penalty_replaces_known_rows_by_the_identity():
    known = np.array([True, False, False, False])
    new_A, new_b, new_known = _apply_penalty(A, b, np.array([5.0, 0, 0, 0]), known)
    assert new_A[0].toarray().tolist() == [[1.0, 0.0, 0.0, 0.0]]
    assert new_b[0] == 5.0 and new_b[1] == b[1]
    assert not new_known.any()


def test_residual_norm_is_the_2_norm():
    assert _compute_residual_norm(np.array([3.0, 4.0]), None) == 5.0


def test_residual_norm_raises_on_nan():
    with pytest.raises(FloatingPointError):
        _compute_residual_norm(np.array([np.nan]), None)


# ----------------------------------------------
# Over the ranks, `make test-mpi`
# ----------------------------------------------


@pytest.mark.mpi
def test_system_get_exchange_over_the_ranks_copies_the_owners_rows_on_the_ghosts():
    mesh = _ranks.order_mesh(1)
    space = mesh._get_function_space()
    comm = mesh.comm
    owners = np.repeat(space._dof_owners, 2)
    ids = (space.global_nodes[space._dof_nodes][:, None] * 2 + [0, 1]).ravel()
    system = System(owners, comm.Get_rank(), ids)

    exchange = system.get_exchange(comm)

    assert exchange is not None and exchange.size == ids.size
    assert system.get_exchange(comm) is exchange
    values = np.where(owners == mpi.RANK, ids, -1).astype(float)
    system._scatter_forward(values, comm)
    assert np.array_equal(values[owners >= 0], ids[owners >= 0])
    assert (owners[owners >= 0] != mpi.RANK).any()


@pytest.mark.mpi
def test_system_get_exchange_over_the_ranks_is_none_without_global_ids():
    assert System().get_exchange(mpi.COMM) is None


# ----------------------------------------------
# The PETSc backend
# ----------------------------------------------

PETSC_LU = ("preonly", "lu", "petsc")


@pytest.fixture
def petsc_backend(petsc):
    return get_backend("PETSC", PETSC_LU)


def test_system_petsc_matches_scipy_without_constraint(petsc_backend):
    dx, rhs_norm = System().solve(
        A, b, np.zeros(4), _no_constraint(), petsc_backend, None
    )
    expected, _ = System().solve(
        A, b, np.zeros(4), _no_constraint(), scipy_backend, None
    )
    assert np.allclose(dx, expected)
    assert np.isclose(rhs_norm, np.linalg.norm(b))


def test_system_petsc_meets_the_known_values(petsc_backend):
    constraints = Constraints(np.array([0, 3]), np.array([2.0, -1.0]))
    x = np.array([1.0, 0.0, 0.0, 0.0])
    system = System()
    dx, _ = system.solve(A, b, x, constraints, petsc_backend, None)
    expected, _ = System().solve(A, b, x, constraints, scipy_backend, None)
    assert np.allclose(dx, expected)
    assert np.allclose((x + dx)[[0, 3]], [2.0, -1.0])
    assert system.rows.tolist() == [1, 2]


def test_system_petsc_refuses_a_saddle_point_its_own_lu_cannot_factor(petsc_backend):
    lagrange = LagrangeConstraint(np.array([1, 2]), np.array([1.0, 1.0]), 3.0)
    constraints = Constraints(np.array([0]), np.array([0.0]), (lagrange,))
    with pytest.raises(ValueError, match="saddle point"):
        System().solve(A, b, np.zeros(4), constraints, petsc_backend, None)


def test_system_petsc_meets_a_lagrange_constraint_through_mumps(petsc):
    backend = get_backend("PETSC", ("preonly", "lu", "mumps"))
    lagrange = LagrangeConstraint(np.array([1, 2]), np.array([1.0, 1.0]), 3.0)
    constraints = Constraints(np.array([0]), np.array([0.0]), (lagrange,))
    try:
        dx, _ = System().solve(A, b, np.zeros(4), constraints, backend, None)
    except Exception as error:  # this PETSc build has no mumps
        pytest.skip(f"PETSc without mumps: {error}")
    expected, _ = System().solve(A, b, np.zeros(4), constraints, scipy_backend, None)
    assert np.isclose(dx[1] + dx[2], 3.0)
    assert np.allclose(dx, expected)


def test_system_petsc_with_penalty_meets_the_known_values(petsc_backend):
    constraints = Constraints(np.array([0]), np.array([1.0]), (), ResolType.R3)
    dx, _ = System().solve(A, b, np.zeros(4), constraints, petsc_backend, None)
    assert np.isclose(dx[0], 1.0)


def test_system_petsc_keeps_its_solver_while_the_pattern_holds_and_refills_on_new_values(
    petsc_backend,
):
    system = System()
    constraints = Constraints(np.array([0]), np.array([0.0]))
    first, _ = system.solve(A, b, np.zeros(4), constraints, petsc_backend, None)
    ksp = system._petsc._PETScSolver__ksp

    # same A, new b: nothing laid out again
    second, _ = system.solve(A, 2 * b, np.zeros(4), constraints, petsc_backend, None)
    assert system._petsc._PETScSolver__ksp is ksp
    assert np.allclose(second, 2 * first)

    # same pattern, new values: the Mat is refilled
    A2 = A.copy() * 3.0
    third, _ = system.solve(A2, b, np.zeros(4), constraints, petsc_backend, None)
    assert system._petsc._PETScSolver__ksp is ksp
    assert np.allclose(third, first / 3.0)

    # another set of known dofs: laid out again
    other = Constraints(np.array([3]), np.array([0.0]))
    fourth, _ = system.solve(A, b, np.zeros(4), other, petsc_backend, None)
    assert system._petsc._PETScSolver__ksp is not ksp
    assert fourth[3] == 0.0
    assert np.allclose((A @ fourth)[:3], b[:3])


def test_system_free_destroys_the_petsc_solver_and_lets_it_be_rebuilt(petsc_backend):
    system = System()
    constraints = _no_constraint()
    system.solve(A, b, np.zeros(4), constraints, petsc_backend, None)
    assert system._petsc._PETScSolver__ksp is not None

    system.free()
    assert system._petsc._PETScSolver__ksp is None
    system.free()  # twice is harmless

    dx, _ = system.solve(A, b, np.zeros(4), constraints, petsc_backend, None)
    assert np.allclose(A @ dx, b)


def test_system_petsc_pickles_after_a_solve_without_the_solver(petsc_backend):
    system = System()
    system.solve(A, b, np.zeros(4), _no_constraint(), petsc_backend, None)
    restored = pickle.loads(pickle.dumps(system))
    assert restored._petsc._PETScSolver__ksp is None
    dx, _ = restored.solve(A, b, np.zeros(4), _no_constraint(), petsc_backend, None)
    assert np.allclose(A @ dx, b)


def test_system_petsc_raises_when_the_iteration_does_not_converge(petsc):
    backend = get_backend("PETSC", ("richardson", "none", "petsc"))
    stiff = sparse.diags([-10.0, 1.0, -10.0], [-1, 0, 1], shape=(4, 4), format="csr")
    with pytest.raises(Exception, match="did not converge"):
        System().solve(stiff, b, np.zeros(4), _no_constraint(), backend, None)
