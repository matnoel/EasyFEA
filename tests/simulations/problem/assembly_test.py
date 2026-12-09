# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""`Assembly` sums a problem's contributions into A, the load and the products, on its dof layout."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from easyfea import models, simulations

from .._fields import unit_square


def elastic_problem():
    simu = simulations.Elastic(unit_square(), models.elastic.Isotropic(2))
    problem = simu._Simu__get_problem()
    return simu, problem, problem.get_contributions()


def test_assembly_num_dofs_is_the_layouts():
    simu, problem, _ = elastic_problem()

    assert problem.assembly.num_dofs == 2 * simu.mesh.num_nodes


def test_assembly_matrix_is_a_symmetric_read_only_csr():
    _, problem, contributions = elastic_problem()

    A = problem.assembly.assemble_matrix(contributions, (1.0, 0.0, 0.0))

    assert sparse.isspmatrix_csr(A)
    assert not A.data.flags.writeable
    assert abs(A - A.T).max() < 1e-9 * abs(A).max()


def test_assembly_stiffness_does_not_resist_a_translation():
    simu, problem, contributions = elastic_problem()
    A = problem.assembly.assemble_matrix(contributions, (1.0, 0.0, 0.0))
    translation = np.tile([1.0, 0.0], simu.mesh.num_nodes)

    assert np.abs(A @ translation).max() < 1e-9 * abs(A).max()


def test_assembly_matrix_scales_its_slots_by_their_coefs():
    _, problem, contributions = elastic_problem()
    assembly = problem.assembly

    K = assembly.get_operator(contributions, "K")
    M = assembly.get_operator(contributions, "M")
    A = assembly.assemble_matrix(contributions, (2.0, 0.0, 3.0))

    assert abs(A - (2.0 * K + 3.0 * M)).max() < 1e-9 * abs(A).max()
    assert abs(assembly.assemble_matrix(contributions, (0.0, 0.0, 0.0))).max() == 0.0


def test_assembly_matrix_of_no_contribution_is_empty():
    _, problem, _ = elastic_problem()

    A = problem.assembly.assemble_matrix([], (1.0, 1.0, 1.0))

    assert A.shape == (problem.assembly.num_dofs,) * 2
    assert A.nnz == 0


def test_assembly_load_is_zero_when_no_term_declares_one():
    _, problem, contributions = elastic_problem()

    assert not problem.assembly.get_load(contributions).any()


def test_assembly_product_with_u_is_the_stiffness_times_u():
    simu, problem, contributions = elastic_problem()
    assembly = problem.assembly
    u = np.random.default_rng(0).standard_normal(assembly.num_dofs)

    product = assembly.get_product(contributions, (u, None, None))

    K = assembly.get_operator(contributions, "K")
    assert np.abs(product - K @ u).max() < 1e-9 * np.abs(K @ u).max()


def test_assembly_vector_adds_the_negative_product_to_the_load():
    _, problem, contributions = elastic_problem()
    assembly = problem.assembly
    rng = np.random.default_rng(1)
    u, load = rng.standard_normal((2, assembly.num_dofs))

    b = assembly.assemble_vector(contributions, load, (u, None, None))

    product = assembly.get_product(contributions, (u, None, None))
    assert np.abs(b - (load - product)).max() < 1e-9 * np.abs(product).max()


def test_assembly_dofs_are_kept_and_read_only():
    simu, problem, contributions = elastic_problem()
    group = contributions[0].group
    problem_type = simu.problem_type

    dofs = problem.assembly.get_dofs(problem_type, group)

    assert dofs is problem.assembly.get_dofs(problem_type, group)
    assert not dofs.flags.writeable


def test_assembly_rejects_a_complex_array():
    _, problem, contributions = elastic_problem()
    complex_contribution = dataclasses.replace(
        contributions[0], array=contributions[0].array * 1j
    )

    with pytest.raises(TypeError):
        problem.assembly.assemble_matrix([complex_contribution], (1.0, 0.0, 0.0))


def test_assembly_vector_takes_the_residual_of_a_term_declaring_one_not_its_product():
    """A term returning an R feeds b with `-coef·R` and its K is left out of `x_e·field`, but still counts in the product."""
    _, problem, contributions = elastic_problem()
    assembly = problem.assembly
    stiffness = contributions[0]
    residual = np.random.default_rng(2).standard_normal(stiffness.array.shape[:2])
    with_residual = dataclasses.replace(stiffness, has_residual=True)
    r_slot = dataclasses.replace(
        stiffness,
        slot="R",
        array=residual,
        coef=2.0,
        block=(stiffness.block[0], stiffness.block[0]),
        has_residual=True,
    )
    u = np.random.default_rng(3).standard_normal(assembly.num_dofs)
    load = np.ones(assembly.num_dofs)

    b = assembly.assemble_vector([with_residual, r_slot], load, (u, None, None))

    expected = load.copy()
    dofs = assembly.get_dofs(r_slot.block[0], r_slot.group)
    np.add.at(expected, dofs.ravel(), -2.0 * residual.ravel())
    assert np.allclose(b, expected)  # no -K·u: the term gave its residual
    product = assembly.get_product([with_residual, r_slot], (u, None, None))
    K = assembly.get_operator([with_residual], "K")
    assert np.allclose(product, K @ u)  # the product skips the R slot, keeps the K


def test_assembly_load_ignores_the_residual_slot():
    _, problem, contributions = elastic_problem()
    stiffness = contributions[0]
    r_slot = dataclasses.replace(
        stiffness,
        slot="R",
        array=np.ones(stiffness.array.shape[:2]),
        block=(stiffness.block[0], stiffness.block[0]),
    )

    assert not problem.assembly.get_load([r_slot]).any()


def test_assembly_refuses_a_map_beyond_the_int32_csr_slots(monkeypatch):
    """Patching the int32 bound to 1 makes any element entry overflow it."""
    _, problem, contributions = elastic_problem()
    real_iinfo = np.iinfo
    monkeypatch.setattr(
        np,
        "iinfo",
        lambda dtype: (
            SimpleNamespace(max=1) if dtype is np.int32 else real_iinfo(dtype)
        ),
    )

    with pytest.raises(OverflowError, match="int32"):
        problem.assembly.assemble_matrix(contributions, (1.0, 0.0, 0.0))
