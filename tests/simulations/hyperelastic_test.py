# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from easyfea import ElemType, Mesh, models, simulations, time_schemes
from easyfea.simulations._utils import _concatenate
from easyfea.fem import FeArray, Kinematics, MatrixType, operators
from easyfea.geoms import Domain
from easyfea.simulations import integrate_terms

from tests._builders import element_mesh
from tests._numerics import rel_error
from ._simus import dofs_of_iso, inject_uneven_stretch, measure
from ._fields import (
    BAR_MESHES,
    GRAD,
    STRAIN_NAMES,
    STRESS_NAMES,
    assert_same_results,
    bar_mesh,
    component,
    inject_affine,
    result_e,
    unit_slab,
    unit_square,
)
from . import _ranks

L, H = 120.0, 13.0
LMBDA, MU = 1e5, 8e4
STRAIN = 1e-4


def _clamped_block(material=None) -> simulations.Hyperelastic:
    """4 QUAD4 in a row, clamped at x=0."""
    domain = Domain((0, 0), (20.0, 5.0), 5.0)
    mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    nodes_clamped = mesh.get_nodes_where(lambda x, y, z: x == 0)
    if material is None:
        material = models.hyperelastic.NeoHookean(2, K=5.0e4)
    simu = simulations.Hyperelastic(mesh, material, abs_tol=1e-4)
    simu.add_dirichlet(nodes_clamped, [0, 0], simu.get_unknowns())
    return simu


def _svk_bar(mesh: Mesh, strain: float = STRAIN) -> simulations.Hyperelastic:
    """Saint-Venant-Kirchhoff bar stretched along x alone (ux = strain·x), injected: never solved."""
    material = models.hyperelastic.SaintVenantKirchhoff(mesh.dim, LMBDA, MU)
    simu = simulations.Hyperelastic(mesh, material)
    u = np.zeros((mesh.num_nodes, mesh.dim))
    u[:, 0] = strain * mesh.coord[:, 0]
    simu._set_dofs_values(simu.problem_type, u.ravel())
    return simu


def _exx(strain: float) -> float:
    """Green-Lagrange Exx of that stretch, its only non-zero component."""
    return strain + strain**2 / 2


# ----------------------------------------------
# Hyperelastic
# ----------------------------------------------


def test_hyperelastic_autodiff_law_assembles_like_the_shipped_one():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    jnp = jax.numpy
    K, K1, K2 = 200.0, 30.0, 8.0

    def ciarlet_geymonat(C):
        I1, I3 = jnp.trace(C), jnp.linalg.det(C)
        I2 = (I1**2 - jnp.trace(C @ C)) / 2
        J1, J2, J = I1 * I3 ** (-1 / 3), I2 * I3 ** (-2 / 3), jnp.sqrt(I3)
        return K1 * (J1 - 3) + K2 * (J2 - 3) + K * (J - 1 - jnp.log(J))

    domain = Domain((0, 0), (1, 1), mesh_size=0.5)
    mesh = domain.create_mesh_extrusion([], [0, 0, 1], [2], ElemType.HEXA8)
    u = 0.05 * np.sin(mesh.coord).ravel()

    def assembled(material) -> tuple[np.ndarray, np.ndarray]:
        simu = simulations.Hyperelastic(mesh, material)
        K, b = simu._assemble_solver_system(x={simu.problem_type: u})
        return K.toarray(), b

    K_autodiff, F_autodiff = assembled(
        models.hyperelastic.AutoDiff(3, ciarlet_geymonat)
    )
    K_shipped, F_shipped = assembled(
        models.hyperelastic.CiarletGeymonat(3, K1=K1, K2=K2, K=K)
    )

    assert rel_error(K_autodiff, K_shipped) < 1e-10
    assert rel_error(F_autodiff, F_shipped) < 1e-10


def test_hyperelastic_matrix_type_sets_the_rule_results_are_sampled_at():
    simu = _svk_bar(bar_mesh("TRI3"))
    simu.assemble()
    assert not simu.needs_update
    assert simu.matrix_type == MatrixType.RIGI

    simu.matrix_type = MatrixType.MASS

    assert simu.needs_update
    Exx = component(simu._compute_green_lagrange(), simu.mesh, 0, MatrixType.MASS)
    assert rel_error(Exx, _exx(STRAIN)) < 1e-10


def test_hyperelastic_material_is_the_given_model():
    material = models.hyperelastic.NeoHookean(2, K=1e3)

    assert _clamped_block(material).material is material


def test_hyperelastic_material_eta_enters_the_residual_once():
    """Turning viscosity off changes nothing else in the assembly, so the difference of the two ``f_e`` is the viscous residual alone."""
    eta = 100.0
    rng = np.random.default_rng(4)
    domain = Domain((0, 0), (60.0, 10.0), 10.0)
    mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    material = models.hyperelastic.NeoHookean(2, K=5.0e4)
    material.eta = eta
    simu = simulations.Hyperelastic(mesh, material)
    simu.set_solver_hyperbolic_algorithm(0.05, time_schemes.hyperbolic.Midpoint)

    # any configuration with a non-zero velocity will do; equilibrium is not needed
    problem_type = simu.problem_type
    n = mesh.num_nodes * 2
    simu._set_dofs_values(
        problem_type,
        rng.standard_normal(n) * 0.05,
        rng.standard_normal(n) * 0.5,
        rng.standard_normal(n) * 0.5,
    )
    x = {problem_type: rng.standard_normal(n) * 0.05}

    group_elem = mesh.group_elem

    def f_e() -> np.ndarray:
        list_contribution = integrate_terms(
            simu, simu.get_terms(x, problem_type), problem_type
        )
        return sum(
            contribution.get_scaled()
            for contribution in list_contribution
            if contribution.slot in "FR" and contribution.group is group_elem
        )

    F_visco = f_e()
    material.eta = 0.0
    F_plain = f_e()
    material.eta = eta

    u_t, v_t, _ = simu._get_trial_fields_at_t(problem_type, x)
    kinematics = Kinematics(group_elem, u_t, MatrixType.RIGI)
    _, R_e, _ = operators.nonlinear.kelvin_voigt_damping(material, kinematics, v_t)

    assert np.abs(R_e).max() > 0
    assert rel_error(F_plain - F_visco, R_e) < 1e-10


def _dynamic() -> tuple[simulations.Hyperelastic, np.ndarray]:
    """A Newmark simulation with u, 2u and 3u injected; returns it and u."""
    simu = _clamped_block()
    simu.set_solver_hyperbolic_algorithm(0.1)
    u = np.linspace(0, 1, simu.mesh.num_nodes * 2)
    simu._set_dofs_values(simu.problem_type, u, 2 * u, 3 * u)
    return simu, u


def test_hyperelastic_displacement_is_the_dof_vector():
    simu, u = _dynamic()

    assert np.array_equal(simu.displacement, u)


def test_hyperelastic_speed_is_the_velocity_dof_vector():
    simu, u = _dynamic()

    assert np.array_equal(simu.speed, 2 * u)


def test_hyperelastic_accel_is_the_acceleration_dof_vector():
    simu, u = _dynamic()

    assert np.array_equal(simu.accel, 3 * u)


def test_hyperelastic__compute_strain_energy_of_a_svk_stretch_is_half_lmbda_2mu_exx2_v(
    subtests,
):
    """W, written in the invariants of C, cancels O(lmbda) terms down to lmbda·eps²: stretched 1 % for a 1e-10 floor."""
    strain = 1e-2
    for mesh_name in ("TRI3", "HEXA8+PRISM6"):
        with subtests.test(mesh=mesh_name):
            mesh = bar_mesh(mesh_name)
            simu = _svk_bar(mesh, strain)
            volume = measure(mesh)
            expected = (LMBDA + 2 * MU) * _exx(strain) ** 2 / 2 * volume

            W_e = _concatenate(simu._compute_strain_energy())

            assert rel_error(simu.get_result("strain_energy"), expected) < 1e-10
            assert W_e.shape == (mesh.num_elements,)
            assert rel_error(W_e.sum(), expected) < 1e-10


def test_hyperelastic__compute_jacobian_of_a_stretch_is_the_volume_ratio(subtests):
    strain = 1e-2
    for mesh_name in ("TRI3", "HEXA8+PRISM6"):
        with subtests.test(mesh=mesh_name):
            mesh = bar_mesh(mesh_name)
            simu = _svk_bar(mesh, strain)

            J_e = _concatenate(simu._compute_jacobian())

            assert J_e.shape == (mesh.num_elements,)
            assert np.abs(J_e - (1 + strain)).max() < 1e-12
            assert (
                np.abs(
                    _concatenate(simu._compute_jacobian(MatrixType.MASS)) - J_e
                ).max()
                < 1e-12
            )
    with subtests.test(mesh="P2 on TRI3"):
        mesh = bar_mesh("TRI3")._with_function_space(HYPERELASTIC, 2)
        material = models.hyperelastic.SaintVenantKirchhoff(2, LMBDA, MU)
        simu = simulations.Hyperelastic(mesh, material)
        coord = simu._get_function_space().coord
        u = np.zeros((coord.shape[0], 2))
        u[:, 0] = strain * coord[:, 0]
        simu._set_dofs_values(simu.problem_type, u.ravel())

        assert (
            np.abs(_concatenate(simu._compute_jacobian()) - (1 + strain)).max() < 1e-12
        )


def test_hyperelastic__compute_green_lagrange_of_a_svk_stretch_is_per_group(subtests):
    for mesh_name in BAR_MESHES:
        with subtests.test(mesh=mesh_name):
            mesh = bar_mesh(mesh_name)
            simu = _svk_bar(mesh)

            Exx = component(simu._compute_green_lagrange(), mesh, 0)

            assert rel_error(Exx, _exx(STRAIN)) < 1e-10


def test_hyperelastic__compute_second_piola_kirchhoff_of_a_svk_stretch_is_lmbda_tre_2mu_e(
    subtests,
):
    Exx = _exx(STRAIN)
    for mesh_name in BAR_MESHES:
        with subtests.test(mesh=mesh_name):
            mesh = bar_mesh(mesh_name)
            simu = _svk_bar(mesh)

            stress = simu._compute_second_piola_kirchhoff()

            Sxx = component(stress, mesh, 0)
            Syy = component(stress, mesh, 1)
            assert rel_error(Sxx, (LMBDA + 2 * MU) * Exx) < 1e-10
            assert rel_error(Syy, LMBDA * Exx) < 1e-10


def test_hyperelastic__compute_second_piola_kirchhoff_adds_the_active_stress():
    """At rest only the active stress tau·T⊗T remains, along the fiber x."""
    tau = 3.0
    mesh = bar_mesh("TRI3")
    material = models.hyperelastic.SaintVenantKirchhoff(2, LMBDA, MU)
    nq = mesh.group_elem.get_quadrature(MatrixType.RIGI).num_quadrature_points
    fibers = np.zeros((mesh.num_elements, nq, 3))
    fibers[..., 0] = 1.0
    material.set_active_stress_vec(FeArray.asfearray(fibers))
    material.active_stress = tau
    simu = simulations.Hyperelastic(mesh, material)

    stress = simu._compute_second_piola_kirchhoff()

    assert rel_error(component(stress, mesh, 0), tau) < 1e-14
    assert np.abs(component(stress, mesh, 1)).max() == 0


# ----------------------------------------------------------------------------
# function spaces: the field's space against the geometry
# ----------------------------------------------------------------------------

HYPERELASTIC = simulations.Hyperelastic.problem_type


def _stretched_box(elem_type: ElemType, order: int | None = None):
    """NeoHookean unit box of 2 × 2 × 2 cells stretched unevenly along x, injected: never solved, P`order` u if given."""
    mesh = element_mesh(3, elem_type, layers=2)
    if order is not None:
        mesh = mesh._with_function_space(HYPERELASTIC, order)
    simu = simulations.Hyperelastic(mesh, models.hyperelastic.NeoHookean(3, K=1.0))
    inject_uneven_stretch(simu, 0.05)
    return simu


def test_hyperelastic_p2_on_tetra4_is_the_straight_tetra10():
    simu = _stretched_box(ElemType.TETRA4, 2)
    iso = _stretched_box(ElemType.TETRA10)
    dofs = dofs_of_iso(simu, iso)

    K, K_iso = simu.assemble()[0], iso.assemble()[0][dofs][:, dofs]

    assert rel_error(K.toarray(), K_iso.toarray()) < 1e-12
    svm = simu.get_result("Svm", at_nodes=False)
    assert rel_error(svm, iso.get_result("Svm", at_nodes=False)) < 1e-12
    assert (
        rel_error(simu.get_result("strain_energy"), iso.get_result("strain_energy"))
        < 1e-12
    )


def test_hyperelastic_k_per_element_reaches_the_assembly(subtests):
    domain = Domain((0, 0), (2, 1), 1)
    mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    u = 0.1 * mesh.coord[:, :2].ravel() ** 2

    def tangent(K: float | np.ndarray) -> np.ndarray:
        simu = simulations.Hyperelastic(mesh, models.hyperelastic.NeoHookean(2, K))
        return simu._assemble_solver_system(x={simu.problem_type: u})[0].toarray()

    with subtests.test("a uniform array is the scalar"):
        assert np.array_equal(tangent(np.array([3.0, 3.0])), tangent(3.0))
    with subtests.test("linear in each element's K"):
        expected = 3.0 * tangent(np.array([1.0, 0.0]))
        expected += 5.0 * tangent(np.array([0.0, 1.0]))
        assert rel_error(tangent(np.array([3.0, 5.0])), expected) < 1e-14
    with subtests.test("two different elements"):
        assert rel_error(tangent(np.array([3.0, 5.0])), tangent(3.0)) > 0.1


# ----------------------------------------------
# 2D results: zz, vm and whole tensors from the 6-component state
# ----------------------------------------------


def _affine_hyperelastic(mesh: Mesh, law) -> simulations.Hyperelastic:
    simu = simulations.Hyperelastic(mesh, law(mesh.dim))
    inject_affine(simu, simu.problem_type, 10 * GRAD)
    return simu


def test_hyperelastic_2d_plane_strain_results_are_the_3d_ones(subtests):
    laws = {
        "SaintVenantKirchhoff": lambda dim: models.hyperelastic.SaintVenantKirchhoff(
            dim, 1.2, 0.8
        ),
        "NeoHookean": lambda dim: models.hyperelastic.NeoHookean(dim, 0.8),
    }
    for name, law in laws.items():
        with subtests.test(name):
            simu_2d = _affine_hyperelastic(unit_square(), law)
            simu_3d = _affine_hyperelastic(unit_slab(), law)

            assert np.abs(result_e(simu_2d, "Szz")).max() > 0
            assert_same_results(simu_2d, simu_3d, ("piola_kirchhoff", *STRESS_NAMES))
            assert_same_results(simu_2d, simu_3d, ("green_lagrange", *STRAIN_NAMES))


# ----------------------------------------------
# Over the ranks, `make test-mpi`
# ----------------------------------------------


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
def test_hyperelastic_solve_over_the_ranks_matches_the_serial_solve():
    _ranks.check_solve("newton")
    _ranks.check_gather("newton")
