# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import os
from typing import Callable

import numpy as np
import pytest

from easyfea import ElemType, Mesh, models, simulations
from easyfea.simulations._utils import _concatenate
from easyfea.solvers import Newton

from tests._numerics import nearest_rows, rel_error
from ._simus import he_at1_model, measure
from . import _reference
from ._fields import (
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

E, v = 210e3, 0.3
GC, L0 = 2.7, 0.1
DAMAGE = 0.3
"""Uniform damage of the affine states."""
STRAIN = 0.02  # past the AT1 threshold, so both regularizations damage


def _simu(
    mesh: Mesh,
    split: str = "BOURDIN",
    regularization: str = "AT2",
    d: float = 0.0,
    strain: float = STRAIN,
) -> simulations.PhaseField:
    """A bar pulled by `strain`, its exact displacement and a uniform damage `d` injected: never solved."""
    material = models.elastic.Isotropic(mesh.dim, E, v, plane_stress=True)
    pfm = models.PhaseField(
        material,
        split,
        regularization,
        GC,
        L0,
    )
    simu = simulations.PhaseField(mesh, pfm)
    coord = mesh._get_function_space(simu.U).get_mesh().coord
    length = coord[:, 0].max()
    u = _reference.bar_displacement(
        coord,
        length,
        strain * length,
        v,
        mesh.dim,
    )
    simu._set_dofs_values(simu.U, u.ravel())
    simu._set_dofs_values(
        simu.D, np.full(mesh._get_function_space(simu.D).num_nodes, d)
    )
    return simu


def test_phase_field_bounded_damage_refuses_a_nonlinear_strategy(make_mesh_2d):
    mesh = _quad4(make_mesh_2d)
    simu = _simu(mesh)
    simu.phase_field_model.solver = models.PhaseField.SolverType.BOUND_CONSTRAIN
    simu.set_solver_nonlinear_strategy(Newton())

    with pytest.raises(NotImplementedError, match="bounds"):
        simu.solve()


@pytest.mark.mpi
def test_phase_field_refuses_bound_constrain_over_the_ranks(make_mesh_2d):
    pytest.importorskip("petsc4py")
    mesh = _quad4(make_mesh_2d)
    simu = _simu(mesh)
    simu.phase_field_model.solver = models.PhaseField.SolverType.BOUND_CONSTRAIN
    nodes_clamped = mesh.get_nodes_where(lambda x, y, z: x == 0)
    simu.add_dirichlet(nodes_clamped, [0, 0], ["x", "y"])

    with pytest.raises(NotImplementedError, match="BOUND_CONSTRAIN"):
        simu.solve()


def _quad4(make_mesh_2d) -> Mesh:
    return make_mesh_2d(elem_type=ElemType.QUAD4, is_organised=True)


def test_phase_field_uniform_history_drives_a_uniform_damage(subtests, make_mesh_2d):
    """Unsplit, the history is E·eps²/2; d = f / r then balances the damage system, its gradient term vanishing."""
    mesh = _quad4(make_mesh_2d)
    psip = E * STRAIN**2 / 2
    for regularization in models.PhaseField.ReguType:
        with subtests.test(regularization=str(regularization)):
            simu = _simu(mesh, regularization=regularization)
            Kd, _, _, Fd = simu.assemble(simu.D)

            d = _reference.homogeneous_damage(psip, GC, L0, regularization)
            residual = Kd @ np.full(mesh.num_nodes, d) - Fd

            history = simu.get_result("psip", at_nodes=False)
            assert rel_error(history, psip) < 1e-12
            assert rel_error(residual, 0.0, scale=np.abs(Fd).max()) < 1e-12


def test_phase_field_rejects_a_model_that_is_not_a_phase_field(make_mesh_2d):
    with pytest.raises(AssertionError, match="phase field"):
        simulations.PhaseField(make_mesh_2d(), models.elastic.Isotropic(2))


def test_phase_field_uz_is_the_z_displacement(make_mesh_3d):
    mesh = make_mesh_3d(elem_type=ElemType.HEXA8, is_organised=True)
    simu = _simu(mesh, strain=1e-4)

    uz = simu.get_result("uz")

    assert rel_error(uz, -v * 1e-4 * mesh.coord[:, 2]) < 1e-12


def test_phase_field_displacement_is_the_elastic_dof_vector(make_mesh_2d):
    mesh = _quad4(make_mesh_2d)
    simu = _simu(mesh)

    ux = simu.displacement.reshape(mesh.num_nodes, 2)[:, 0]

    assert rel_error(ux, STRAIN * mesh.coord[:, 0]) < 1e-12
    assert np.array_equal(simu.get_result("ux"), ux)


def test_phase_field_damage_is_the_nodal_damage(make_mesh_2d):
    simu = _simu(_quad4(make_mesh_2d), d=0.3)

    assert simu.damage.shape == (simu.mesh.num_nodes,)
    assert np.all(simu.damage == 0.3)
    assert np.array_equal(simu.get_result("damage"), simu.damage)


def test_phase_field_save_iter_before_any_solve_saves_no_convergence(make_mesh_2d):
    simu = _simu(_quad4(make_mesh_2d), d=0.3)

    simu.save_iter()

    results = simu._get_dict_results(0)
    assert np.all(results["damage"] == 0.3)
    assert (
        results["num_staggered_iterations"],
        results["conv_iter"],
        results["time_iter"],
    ) == (0, 0, 0)


def test_phase_field_phase_field_model_is_the_given_model(make_mesh_2d):
    pfm = he_at1_model()

    assert simulations.PhaseField(make_mesh_2d(), pfm).phase_field_model is pfm


CHANGES = {
    "E": lambda pfm: setattr(pfm.material, "E", 2 * pfm.material.E),
    "v": lambda pfm: setattr(pfm.material, "v", 0.1),
    "split": lambda pfm: setattr(pfm, "split", "MIEHE"),
    "regularization": lambda pfm: setattr(pfm, "regularization", "AT2"),
    "Gc": lambda pfm: setattr(pfm, "Gc", 10),
    "l0": lambda pfm: setattr(pfm, "l0", 1),
    "solver": lambda pfm: setattr(pfm, "solver", pfm.SolverType.BOUND_CONSTRAIN),
    "A": lambda pfm: setattr(pfm, "A", np.eye(2) * 3),
}


def test_phase_field_phase_field_model_change_flags_reassembly(
    subtests, make_mesh_2d, assert_change_flags_reassembly
):
    mesh = make_mesh_2d()
    for name, change in CHANGES.items():
        with subtests.test(change=name):
            pfm = he_at1_model()
            simu = simulations.PhaseField(mesh, pfm)

            assert_change_flags_reassembly(simu, lambda: change(pfm))


def test_phase_field_needs_update_until_both_problems_are_assembled(make_mesh_2d):
    simu = simulations.PhaseField(make_mesh_2d(), he_at1_model())

    simu.assemble("displacement")
    assert simu.needs_update
    simu.assemble("damage")
    assert not simu.needs_update


def test_phase_field_detect_damage_compares_the_nodes_to_the_threshold(make_mesh_2d):
    simu = _simu(_quad4(make_mesh_2d), d=0.4)
    nodes = simu.mesh.nodes[:3]

    assert simu.detect_damage(nodes, threshold=0.2)
    assert not simu.detect_damage(nodes)
    assert not simu.detect_damage(np.array([], dtype=int), threshold=0.0)


def test_phase_field__compute_psi_elas_of_an_unsplit_bar_is_the_degraded_energy(
    make_mesh_2d,
):
    mesh = _quad4(make_mesh_2d)
    d = 0.3
    simu = _simu(mesh, d=d)
    psi = E * STRAIN**2 / 2

    assert (
        rel_error(simu._compute_psi_elas(), (1 - d) ** 2 * psi * measure(mesh)) < 1e-9
    )


def test_phase_field__compute_psi_crack_of_a_uniform_damage_has_no_gradient_term(
    make_mesh_2d,
):
    """1/2 dᵀ Kd d, whose reaction is Gc/l0 + 2 psi+ for AT2."""
    mesh = _quad4(make_mesh_2d)
    d = 0.3
    simu = _simu(mesh, d=d)
    r = GC / L0 + E * STRAIN**2

    assert rel_error(simu._compute_psi_crack(), r * d**2 / 2 * measure(mesh)) < 1e-12


def _one_order(mesh: Mesh, order: int) -> Mesh:
    """u and d at `order` on `mesh`."""
    U, D = simulations.PhaseField.U, simulations.PhaseField.D
    return mesh._with_function_space(U, order)._with_function_space(D, order)


def test_phase_field_on_spaces_of_one_order_matches_the_bar(subtests, make_mesh_2d):
    d = 0.3
    psi = E * STRAIN**2 / 2
    r = GC / L0 + E * STRAIN**2
    for name, elem_type, order in (
        ("Q2 on QUAD4", ElemType.QUAD4, 2),
        ("Q1 on QUAD9", ElemType.QUAD9, 1),
    ):
        with subtests.test(name):
            mesh = make_mesh_2d(elem_type=elem_type, is_organised=True)
            mesh = _one_order(mesh, order)
            simu = _simu(mesh, d=d)
            area = measure(mesh)

            Sxx = simu.get_result("Sxx", at_nodes=False)
            damage = simu.get_result("damage")

            assert rel_error(Sxx, (1 - d) ** 2 * E * STRAIN) < 1e-9
            assert damage.shape == (mesh.num_nodes,)
            assert rel_error(damage, d) < 1e-12
            assert rel_error(simu._compute_psi_elas(), (1 - d) ** 2 * psi * area) < 1e-9
            assert rel_error(simu._compute_psi_crack(), r * d**2 / 2 * area) < 1e-12
            assert simu.detect_damage(mesh.nodes, threshold=0.2)


def test_phase_field_q2_on_quad4_is_the_straight_quad9(make_mesh_2d):
    """u and d varying in space: the damage system matches node by node."""

    def varying(mesh: Mesh) -> simulations.PhaseField:
        simu = _simu(mesh)
        x, y, _ = mesh._get_function_space(simu.U).get_mesh().coord.T
        X, Y = x / x.max(), y / y.max()
        u = STRAIN * np.column_stack([x * (1 + Y), -v * y * X])
        simu._set_dofs_values(simu.U, u.ravel())
        simu._set_dofs_values(simu.D, 0.3 * X)
        return simu

    simu = varying(_one_order(_quad4(make_mesh_2d), 2))
    iso = varying(make_mesh_2d(elem_type=ElemType.QUAD9, is_organised=True))
    coord = simu.mesh._get_function_space(simu.D).get_mesh().coord
    rows = nearest_rows(coord, iso.mesh.coord)

    Kd, _, _, Fd = simu.assemble(simu.D)
    Kd_iso, _, _, Fd_iso = iso.assemble(iso.D)

    assert rel_error(Kd.toarray(), Kd_iso[rows][:, rows].toarray()) < 1e-12
    assert rel_error(Fd, Fd_iso[rows]) < 1e-12
    assert rel_error(simu._compute_psi_elas(), iso._compute_psi_elas()) < 1e-12
    assert rel_error(simu._compute_psi_crack(), iso._compute_psi_crack()) < 1e-12
    Sxx, Sxx_iso = (s.get_result("Sxx", at_nodes=False) for s in (simu, iso))
    assert rel_error(Sxx, Sxx_iso) < 1e-12


def test_phase_field_solve_raises_when_u_and_d_differ_in_order(make_mesh_2d):
    mesh = _quad4(make_mesh_2d)._with_function_space(simulations.PhaseField.U, 2)
    simu = _simu(mesh)

    with pytest.raises(ValueError, match="one order"):
        simu.solve()


def test_phase_field__compute_psi_ext_is_the_work_of_the_given_forces(make_mesh_2d):
    simu = _simu(_quad4(make_mesh_2d))
    f = np.linspace(-1, 1, simu.displacement.size)

    assert np.isclose(simu._compute_psi_ext(f), simu.displacement @ f, rtol=1e-14)
    assert simu._compute_psi_ext(np.zeros_like(f)) == 0
    with pytest.raises(AssertionError, match="f_n"):
        simu._compute_psi_ext(f[:-1])


def test_phase_field__compute_epsilon_is_per_group_and_matches_the_bar():
    mesh = bar_mesh("QUAD4+TRI3")
    simu = _simu(mesh, "AMOR", strain=1e-4)

    Exx = component(simu._compute_epsilon(), mesh, 0)

    assert rel_error(Exx, 1e-4) < 1e-10


def test_phase_field__compute_sigma_is_per_group_and_uniaxial():
    mesh = bar_mesh("QUAD4+TRI3")
    simu = _simu(mesh, "AMOR", strain=1e-4)

    stress = simu._compute_sigma()

    assert rel_error(component(stress, mesh, 0), E * 1e-4) < 1e-10
    assert rel_error(component(stress, mesh, 1), 0.0, scale=E * 1e-4) < 1e-10


def test_phase_field__compute_sigma_of_a_uniaxial_3d_strain_is_finite_with_miehe(
    make_mesh_3d,
):
    mesh = make_mesh_3d(elem_type=ElemType.HEXA8, is_organised=True)
    simu = _simu(mesh, "MIEHE", d=0.3)

    assert np.isfinite(_concatenate(simu._compute_sigma())).all()


def test_phase_field_folder_names_the_run_after_its_options(tmp_path):
    folder = str(tmp_path / "PhaseField")

    path = simulations.PhaseField.get_folder(
        folder,
        "Steel",
        "MIEHE",
        "AT2",
        "CP",
        1e-3,
        "HISTORY_DAMAGE",
        test=True,
        optim_mesh=True,
        close_crack=True,
        num_l0=100,
        theta=30.0,
    )

    name = "Steel_MIEHE_AT2_CP_closeCrack_optimMesh_HISTORY_DAMAGE_conv0.001"
    assert path == os.path.join(folder, "Test", f"{name} theta=30.0 nL=100")
    assert os.path.isdir(folder)


def test_phase_field_folder_omits_the_defaults(tmp_path):
    path = simulations.PhaseField.get_folder(
        str(tmp_path),
        "",
        "HE",
        "AT1",
        "",
        1.0,
        "HISTORY",
        test=False,
        num_l0=2.5,
    )

    assert path == os.path.join(str(tmp_path), "HE_AT1 nL=2.50")


UNLOADED = [1, 3, 2, 1]
"""Bar end displacements at its bottom, in units of `L0`: loaded then unloaded, so that the history field outlives psi+."""


def _pulled_steps(
    simu: simulations.PhaseField,
    loads: list[float],
    save: Callable[[int], bool] = lambda step: True,
    between: Callable[[simulations.PhaseField], object] = lambda simu: None,
) -> None:
    """Pulls the bar end to each of `loads`, twice as far at its top, converged on d alone; calls `between` after each solve and saves the steps `save` picks."""
    mesh = simu.mesh
    length, height = mesh.coord[:, :2].max(0)
    nodes_pulled = mesh.get_nodes_where(lambda x, y, z: x == length)
    for step, ud in enumerate(loads):
        simu.reset_bc()
        _reference.add_bar_supports(simu)
        simu.add_dirichlet(
            nodes_pulled, [lambda x, y, z: ud * L0 * (1 + y / height)], ["x"]
        )
        simu.solve(tol_conv=1e-6, conv_option=0)
        between(simu)
        if save(step):
            simu.save_iter()


def _two_groups() -> simulations.PhaseField:
    material = models.elastic.Isotropic(2, E, v, plane_stress=True)
    pfm = models.PhaseField(material, "BOURDIN", "AT2", GC, L0)
    return simulations.PhaseField(bar_mesh("QUAD4+TRI3"), pfm)


def test_phase_field_history_of_every_group_survives_unloading_and_set_iter():
    simu = _two_groups()
    _pulled_steps(simu, UNLOADED)
    history = [simu.get_result("psip", at_nodes=False, iter=i) for i in range(4)]

    assert len(simu.mesh.get_list_group_elem()) == 2
    assert np.all(history[0] > 0)
    assert np.all(history[1] >= history[0]) and np.any(history[1] > history[0])
    assert np.array_equal(history[2], history[1])
    assert np.array_equal(history[3], history[1])


def test_phase_field_saving_every_step_or_once_gives_the_same_damage():
    every_step, once = _two_groups(), _two_groups()

    _pulled_steps(every_step, UNLOADED)
    _pulled_steps(once, UNLOADED, save=lambda step: step == len(UNLOADED) - 1)

    assert np.array_equal(once.damage, every_step.damage)


def test_phase_field_result_psip_between_steps_leaves_the_next_step_alone():
    looked, unlooked = _two_groups(), _two_groups()

    _pulled_steps(looked, UNLOADED, between=lambda simu: simu.get_result("psip"))
    _pulled_steps(unlooked, UNLOADED)

    assert np.array_equal(looked.damage, unlooked.damage)


# ----------------------------------------------
# 2D results: zz, vm and whole tensors from the 6-component state
# ----------------------------------------------


def _affine_phasefield(
    mesh: Mesh, split: str, d: float = DAMAGE
) -> simulations.PhaseField:
    material = models.elastic.Isotropic(mesh.dim, E, v, plane_stress=False)
    pfm = models.PhaseField(
        material,
        split,
        "AT2",
        GC,
        L0,
    )
    simu = simulations.PhaseField(mesh, pfm)
    inject_affine(simu, simu.U)
    simu._set_dofs_values(
        simu.D, np.full(mesh._get_function_space(simu.D).num_nodes, d)
    )
    return simu


def test_phase_field_2d_plane_strain_results_are_the_3d_ones(subtests):
    for split in ("BOURDIN", "MIEHE", "ZHANG", "STRESS"):
        with subtests.test(split):
            simu_2d = _affine_phasefield(unit_square(), split)
            simu_3d = _affine_phasefield(unit_slab(), split)

            assert_same_results(simu_2d, simu_3d, ("stress", *STRESS_NAMES))
            assert_same_results(simu_2d, simu_3d, ("strain", *STRAIN_NAMES))


def test_phase_field_miehe_plane_strain_szz_degrades_the_positive_trace():
    simu = _affine_phasefield(unit_square(), "MIEHE")
    lmbda = simu.phase_field_model.material.get_lambda()
    g = (1 - DAMAGE) ** 2

    trace = result_e(simu, "Exx") + result_e(simu, "Eyy")
    expected = lmbda * (g * np.maximum(trace, 0) + np.minimum(trace, 0))

    assert np.allclose(result_e(simu, "Szz"), expected, rtol=1e-12)


def test_phase_field_plane_stress_ezz_is_the_undamaged_poisson_contraction(subtests):
    for split in ("BOURDIN", "ZHANG"):
        with subtests.test(split):
            simu = _affine_phasefield(unit_square(), split)
            simu.phase_field_model.material.plane_stress = True

            trace = result_e(simu, "Exx") + result_e(simu, "Eyy")

            assert np.allclose(result_e(simu, "Ezz"), -v / (1 - v) * trace, rtol=1e-12)


def test_phase_field_offers_zz_only_where_the_split_defines_it(subtests):
    cases = {
        ("AMOR", False): ("Svm", "Szz", "stress"),
        ("HE", False): ("Svm", "Szz", "stress"),
        ("ANISOT_STRAIN", False): ("Svm", "Szz", "stress"),
        ("ANISOT_STRESS", False): ("Svm", "Szz", "stress"),
        ("MIEHE", True): ("Evm", "Ezz", "strain"),
        ("STRESS", True): ("Evm", "Ezz", "strain"),
    }
    for (split, plane_stress), missing in cases.items():
        with subtests.test(split=split, plane_stress=plane_stress):
            simu = _affine_phasefield(unit_square(), split)
            simu.phase_field_model.material.plane_stress = plane_stress

            available = simu.get_results_available()

            assert set(missing).isdisjoint(available)
            assert {"Sxx", "Syy", "Sxy", "Exx", "Eyy", "Exy"} <= set(available)
            assert np.isfinite(result_e(simu, "Sxx")).all()
            with pytest.raises(ValueError, match="is not a result"):
                simu.get_result(missing[0])
            element_fields = simu.get_results_node_fields_element_fields(True)[1]
            assert set(missing).isdisjoint(element_fields)


# ----------------------------------------------
# Over the ranks, `make test-mpi`
# ----------------------------------------------


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
def test_phase_field_solve_over_the_ranks_matches_the_serial_solve():
    _ranks.check_solve("phasefield")
    _ranks.check_gather("phasefield")


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
def test_phase_field_solve_over_the_ranks_leaves_the_ghost_rows_equal_to_their_owners():
    _ranks.check_ghost_rows("phasefield")
