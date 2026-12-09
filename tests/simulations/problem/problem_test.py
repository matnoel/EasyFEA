# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""`Problem`: the fields a simulation solves as one system, their A and b, known dofs and checks."""

import numpy as np
import pytest

from easyfea import models, simulations, time_schemes
from easyfea.fem import LagrangeCondition
from easyfea.solvers._constraints import ResolType
from easyfea.solvers._backends import get_backend

from .._fields import unit_square
from .._simus import he_at1_model, incompressible_square

U = simulations.PhaseField.U
D = simulations.PhaseField.D


def elastic():
    simu = simulations.Elastic(unit_square(), models.elastic.Isotropic(2))
    nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == 0)
    simu.add_dirichlet(nodes, [0, 0], ["x", "y"])
    return simu, simu._Simu__get_problem()


def phasefield():
    simu = simulations.PhaseField(unit_square(), he_at1_model())
    return simu, simu._Simu__get_problem((U, D))


def test_problem_rejects_a_field_given_twice():
    simu = simulations.PhaseField(unit_square(), he_at1_model())

    with pytest.raises(ValueError, match="twice"):
        simu._Simu__get_problem((U, U))


def test_problem_is_kept_by_the_simulation():
    simu, problem = elastic()

    assert simu._Simu__get_problem() is problem


def test_problem_comm_is_the_meshs():
    simu, problem = elastic()

    assert problem.comm is simu.mesh.comm


def test_problem_check_monolithic_accepts_coupled_fields_under_the_elliptic_scheme():
    _, problem = phasefield()

    problem.check_monolithic()


def test_problem_check_monolithic_refuses_coupled_fields_under_another_scheme():
    simu, problem = phasefield()
    simu._set_solver_time_scheme(time_schemes.Parabolic(0.1))

    with pytest.raises(NotImplementedError, match="elliptic"):
        problem.check_monolithic()


def test_problem_check_monolithic_accepts_a_field_alone_under_any_scheme():
    simu, problem = elastic()
    simu._set_solver_time_scheme(time_schemes.hyperbolic.Newmark(0.1))

    problem.check_monolithic()


def test_problem_unknown_mask_leaves_out_the_dirichlet_dofs():
    simu, problem = elastic()

    mask = problem.get_unknown_mask()

    nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == 0)
    assert mask.sum() == 2 * (simu.mesh.num_nodes - nodes.size)
    assert not mask[
        problem.dof_layout.concatenate_dofs(simu.get_bc_dofs_dirichlet)
    ].any()


def test_problem_constraints_pin_the_known_dofs_at_their_values():
    simu, problem = elastic()

    constraints = problem.get_constraints()

    assert constraints.known_dofs.size == (~problem.get_unknown_mask()).sum()
    assert not np.any(constraints.known_values)


def test_problem_linear_system_refuses_an_iterate():
    _, problem = elastic()

    with pytest.raises(ValueError, match="do not depend on x"):
        problem.assemble_system(np.zeros(problem.dof_layout.num_dofs))


def test_problem_assembles_a_square_system_of_the_layout_size():
    _, problem = elastic()
    n = problem.dof_layout.num_dofs

    A, b = problem.assemble_system()

    assert A.shape == (n, n)
    assert b.shape == (n,)


def test_problem_solve_of_a_clamped_unloaded_bar_is_zero():
    _, problem = elastic()

    x = problem.solve(get_backend("SCIPY"))

    assert np.abs(x).max() < 1e-12


def test_problem_solve_follows_a_pulled_dirichlet_value():
    simu, problem = elastic()
    nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == 1)
    simu.add_dirichlet(nodes, [0.1], ["x"])

    x = problem.solve(get_backend("SCIPY"))

    assert np.allclose(x[2 * nodes], 0.1)


def test_problem_load_sums_the_neumann_values():
    simu, problem = elastic()
    nodes = simu.mesh.get_nodes_where(lambda x, y, z: x == 1)
    simu.add_surface_load(nodes, [5.0], ["x"])

    load = problem.get_load()

    assert load[0::2].sum() == pytest.approx(5.0)
    assert not load[1::2].any()


def test_problem_request_update_marks_the_contributions_stale():
    _, problem = elastic()
    problem.get_contributions()
    assert not problem.needs_update

    problem.request_update()

    assert problem.needs_update


def test_problem_phasefield_unknown_mask_is_all_true():
    # damage has a diagonal block; displacement does too: nothing to pin
    _, problem = phasefield()

    unknown = problem.get_unknown_mask()

    assert unknown.all()


P = simulations.IncompressibleHyperelastic.P


def pinned_pressure():
    """u prescribed on the whole boundary: the pressure is free up to a constant."""
    simu = incompressible_square()
    boundary = simu.mesh.get_nodes_where(
        lambda x, y, z: (x == 0) | (x == 1) | (y == 0) | (y == 1)
    )
    simu.add_dirichlet(boundary, [0.01, 0.0], ["x", "y"])
    return simu, simu._Simu__get_problem(), boundary


def test_problem_nonlinear_assemble_system_at_the_iterate():
    _, problem, _ = pinned_pressure()
    assert problem.is_nonlinear
    n = problem.dof_layout.num_dofs
    x = np.zeros(n)
    x[: n // 2] = 1e-4 * np.arange(n // 2)

    A, b = problem.assemble_system(x)
    A0, b0 = problem.assemble_system()

    assert A.shape == (n, n) and b.shape == (n,)
    assert A0.shape == (n, n)
    assert not np.allclose(b, b0)
    # the default is the committed state, here x = 0
    assert np.allclose(b0, problem.assemble_system(np.zeros(n))[1])


def test_problem_nonlinear_constraints_follow_the_iterate_off_the_dirichlet_dofs():
    simu, problem, boundary = pinned_pressure()
    n = problem.dof_layout.num_dofs
    x = np.full(n, 7.0)

    constraints = problem.get_constraints(x)

    known = constraints.known_dofs
    dirichlet = np.asarray(
        problem.dof_layout.concatenate_dofs(simu.get_bc_dofs_dirichlet), dtype=int
    )
    values = dict(zip(known, constraints.known_values))
    assert np.array_equal(known, np.flatnonzero(~problem.get_unknown_mask()))
    assert all(values[d] in (0.0, 0.01) for d in dirichlet)  # Dirichlet values win
    assert np.array_equal(
        constraints.known_values[np.isin(known, dirichlet, invert=True)],
        np.full(known.size - dirichlet.size, 7.0),
    )  # the pinned dof is held at x


def test_problem_constraints_carry_the_lagrange_conditions_of_the_problem():
    simu, problem = elastic()
    assert problem.get_constraints().list_lagrange_constraints == ()
    nodes = simu.mesh.get_nodes_where(lambda x, y, z: (y == 1) & (x > 0))[:2]
    dofs = simu.get_nodes_dofs(nodes, ["x"])
    simu._add_bc_lagrange(
        LagrangeCondition(
            simu.problem_type,
            nodes,
            dofs,
            ["x"],
            np.array([0.5]),
            np.array([1.0, -1.0]),
        )
    )

    constraints = problem.get_constraints()

    (lagrange,) = constraints.list_lagrange_constraints
    assert np.array_equal(lagrange.dofs, dofs)
    assert np.array_equal(lagrange.coefs, [1.0, -1.0])
    assert lagrange.value == 0.5
    assert constraints.resolution == ResolType.R2


def test_problem_pinned_field_holds_one_dof_out_of_the_unknowns():
    simu, problem, _ = pinned_pressure()
    pressure = problem.dof_layout.slices[P]

    unknown = problem.get_unknown_mask()

    # the node 0 pressure is pinned, the other pressure dofs stay unknown
    assert unknown[pressure].sum() == pressure.stop - pressure.start - 1
    assert not unknown[pressure.start]


def test_problem_pinned_is_absent_when_the_field_is_felt_by_a_free_equation():
    simu = incompressible_square()
    simu.add_dirichlet(
        simu.mesh.get_nodes_where(lambda x, y, z: x == 0), [0.0, 0.0], ["x", "y"]
    )
    problem = simu._Simu__get_problem()
    pressure = problem.dof_layout.slices[P]

    assert problem.get_unknown_mask()[pressure].all()


def test_problem_shift_pinned_brings_the_pinned_field_to_zero_mean():
    _, problem, _ = pinned_pressure()
    pressure = problem.dof_layout.slices[P]
    x = np.zeros(problem.dof_layout.num_dofs)
    x[pressure] = 3.0 + np.arange(pressure.stop - pressure.start)
    other = x.copy()

    problem.shift_pinned(x)

    weights = problem._Problem__get_weights(P)
    assert weights @ x[pressure] == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(np.diff(x[pressure]), 1.0)  # a constant shift
    assert np.array_equal(x[: pressure.start], other[: pressure.start])


def test_problem_shift_pinned_leaves_an_unpinned_problem_alone():
    _, problem = elastic()
    x = np.arange(problem.dof_layout.num_dofs, dtype=float)
    before = x.copy()

    problem.shift_pinned(x)

    assert np.array_equal(x, before)
