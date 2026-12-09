# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""`Problem`: the fields a simulation solves as one system, their A and b, known dofs and checks."""

import numpy as np
import pytest

from easyfea import models, simulations, time_schemes
from easyfea.solvers._backends import get_backend

from .._fields import unit_square
from .._simus import he_at1_model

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
    assert not mask[problem.dof_layout.concatenate_dofs(simu.bc_dofs_dirichlet)].any()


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
