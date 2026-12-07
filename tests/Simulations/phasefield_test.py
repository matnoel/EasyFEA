# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import os
from typing import Callable

import numpy as np
import pytest

from EasyFEA import ElemType, Mesh, models, Simulations
from EasyFEA.Solvers import Newton

from _numerics import nearest_rows, rel_error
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
    split: str = "Bourdin",
    regularization: str = "AT2",
    d: float = 0.0,
    strain: float = STRAIN,
) -> Simulations.PhaseField:
    """A bar pulled by `strain`, its exact displacement and a uniform damage `d` injected: never solved."""
    material = models.elastic.Isotropic(mesh.dim, E, v, plane_stress=True)
    pfm = models.PhaseField(
        material,
        split,
        regularization,
        GC,
        L0,
    )
    simu = Simulations.PhaseField(mesh, pfm)
    coord = mesh._get_function_space(simu.U).get_mesh().coord
    length = coord[:, 0].max()
    u = _reference.bar_displacement(
        coord,
        length,
        strain * length,
        v,
        mesh.dim,
    )
    simu._Set_dofsValues(simu.U, u.ravel())
    simu._Set_dofsValues(simu.D, np.full(mesh._get_function_space(simu.D).num_nodes, d))
    return simu


def test_PhaseField_bounded_damage_refuses_a_nonlinear_strategy(make_mesh_2D):
    mesh = _quad4(make_mesh_2D)
    simu = _simu(mesh)
    simu.phaseFieldModel.solver = models.PhaseField.SolverType.BoundConstrain
    simu.Solver_Set_Nonlinear_Strategy(Newton())

    with pytest.raises(NotImplementedError, match="bounds"):
        simu.Solve()


@pytest.mark.mpi
def test_PhaseField_refuses_BoundConstrain_over_the_ranks(make_mesh_2D):
    pytest.importorskip("petsc4py")
    mesh = _quad4(make_mesh_2D)
    simu = _simu(mesh)
    simu.phaseFieldModel.solver = models.PhaseField.SolverType.BoundConstrain
    nodesClamped = mesh.nodes_conditions(lambda x, y, z: x == 0)
    simu.add_dirichlet(nodesClamped, [0, 0], ["x", "y"])

    with pytest.raises(NotImplementedError, match="BoundConstrain"):
        simu.Solve()


def _quad4(make_mesh_2D) -> Mesh:
    return make_mesh_2D(elemType=ElemType.QUAD4, isOrganised=True)


def test_PhaseField_uniform_history_drives_a_uniform_damage(subtests, make_mesh_2D):
    """Unsplit, the history is E·eps²/2; d = f / r then balances the damage system, its gradient term vanishing."""
    mesh = _quad4(make_mesh_2D)
    psiP = E * STRAIN**2 / 2
    for regularization in models.PhaseField.ReguType:
        with subtests.test(regularization=str(regularization)):
            simu = _simu(mesh, regularization=regularization)
            Kd, _, _, Fd = simu.Assembly(simu.D)

            d = _reference.homogeneous_damage(psiP, GC, L0, regularization)
            residual = Kd @ np.full(mesh.num_nodes, d) - Fd

            history = simu.Result("psiP", nodeValues=False)
            assert rel_error(history, psiP) < 1e-12
            assert rel_error(residual, 0.0, scale=np.abs(Fd).max()) < 1e-12


def test_PhaseField_rejects_a_model_that_is_not_a_phase_field(make_mesh_2D):
    with pytest.raises(AssertionError, match="phase field"):
        Simulations.PhaseField(make_mesh_2D(), models.elastic.Isotropic(2))


def test_PhaseField_uz_is_the_z_displacement(make_mesh_3D):
    mesh = make_mesh_3D(elemType=ElemType.HEXA8, isOrganised=True)
    simu = _simu(mesh, strain=1e-4)

    uz = simu.Result("uz")

    assert rel_error(uz, -v * 1e-4 * mesh.coord[:, 2]) < 1e-12


def test_PhaseField_displacement_is_the_elastic_dof_vector(make_mesh_2D):
    mesh = _quad4(make_mesh_2D)
    simu = _simu(mesh)

    ux = simu.displacement.reshape(mesh.num_nodes, 2)[:, 0]

    assert rel_error(ux, STRAIN * mesh.coord[:, 0]) < 1e-12
    assert np.array_equal(simu.Result("ux"), ux)


def test_PhaseField_damage_is_the_nodal_damage(make_mesh_2D):
    simu = _simu(_quad4(make_mesh_2D), d=0.3)

    assert simu.damage.shape == (simu.mesh.num_nodes,)
    assert np.all(simu.damage == 0.3)
    assert np.array_equal(simu.Result("damage"), simu.damage)


def test_PhaseField_Save_Iter_before_any_solve_saves_no_convergence(make_mesh_2D):
    simu = _simu(_quad4(make_mesh_2D), d=0.3)

    simu.Save_Iter()

    results = simu.Get_results(0)
    assert np.all(results["damage"] == 0.3)
    assert (results["Niter"], results["convIter"], results["timeIter"]) == (0, 0, 0)


def test_PhaseField_phaseFieldModel_is_the_given_model(make_mesh_2D):
    pfm = he_at1_model()

    assert Simulations.PhaseField(make_mesh_2D(), pfm).phaseFieldModel is pfm


CHANGES = {
    "E": lambda pfm: setattr(pfm.material, "E", 2 * pfm.material.E),
    "v": lambda pfm: setattr(pfm.material, "v", 0.1),
    "split": lambda pfm: setattr(pfm, "split", "Miehe"),
    "regularization": lambda pfm: setattr(pfm, "regularization", "AT2"),
    "Gc": lambda pfm: setattr(pfm, "Gc", 10),
    "l0": lambda pfm: setattr(pfm, "l0", 1),
    "solver": lambda pfm: setattr(pfm, "solver", pfm.SolverType.BoundConstrain),
    "A": lambda pfm: setattr(pfm, "A", np.eye(2) * 3),
}


def test_PhaseField_phaseFieldModel_change_flags_reassembly(
    subtests, make_mesh_2D, assert_change_flags_reassembly
):
    mesh = make_mesh_2D()
    for name, change in CHANGES.items():
        with subtests.test(change=name):
            pfm = he_at1_model()
            simu = Simulations.PhaseField(mesh, pfm)

            assert_change_flags_reassembly(simu, lambda: change(pfm))


def test_PhaseField_needUpdate_until_both_problems_are_assembled(make_mesh_2D):
    simu = Simulations.PhaseField(make_mesh_2D(), he_at1_model())

    simu.Assembly("displacement")
    assert simu.needs_update
    simu.Assembly("damage")
    assert not simu.needs_update


def test_PhaseField_Detect_Damage_compares_the_nodes_to_the_threshold(make_mesh_2D):
    simu = _simu(_quad4(make_mesh_2D), d=0.4)
    nodes = simu.mesh.nodes[:3]

    assert simu.Detect_Damage(nodes, threshold=0.2)
    assert not simu.Detect_Damage(nodes)
    assert not simu.Detect_Damage(np.array([], dtype=int), threshold=0.0)


def test_PhaseField__Calc_Psi_Elas_of_an_unsplit_bar_is_the_degraded_energy(
    make_mesh_2D,
):
    mesh = _quad4(make_mesh_2D)
    d = 0.3
    simu = _simu(mesh, d=d)
    psi = E * STRAIN**2 / 2

    assert rel_error(simu._Calc_Psi_Elas(), (1 - d) ** 2 * psi * measure(mesh)) < 1e-9


def test_PhaseField__Calc_Psi_Crack_of_a_uniform_damage_has_no_gradient_term(
    make_mesh_2D,
):
    """1/2 dᵀ Kd d, whose reaction is Gc/l0 + 2 psi+ for AT2."""
    mesh = _quad4(make_mesh_2D)
    d = 0.3
    simu = _simu(mesh, d=d)
    r = GC / L0 + E * STRAIN**2

    assert rel_error(simu._Calc_Psi_Crack(), r * d**2 / 2 * measure(mesh)) < 1e-12


def _one_order(mesh: Mesh, order: int) -> Mesh:
    """u and d at `order` on `mesh`."""
    U, D = Simulations.PhaseField.U, Simulations.PhaseField.D
    return mesh._with_function_space(U, order)._with_function_space(D, order)


def test_PhaseField_on_spaces_of_one_order_matches_the_bar(subtests, make_mesh_2D):
    d = 0.3
    psi = E * STRAIN**2 / 2
    r = GC / L0 + E * STRAIN**2
    for name, elemType, order in (
        ("Q2 on QUAD4", ElemType.QUAD4, 2),
        ("Q1 on QUAD9", ElemType.QUAD9, 1),
    ):
        with subtests.test(name):
            mesh = make_mesh_2D(elemType=elemType, isOrganised=True)
            mesh = _one_order(mesh, order)
            simu = _simu(mesh, d=d)
            area = measure(mesh)

            Sxx = simu.Result("Sxx", nodeValues=False)
            damage = simu.Result("damage")

            assert rel_error(Sxx, (1 - d) ** 2 * E * STRAIN) < 1e-9
            assert damage.shape == (mesh.num_nodes,)
            assert rel_error(damage, d) < 1e-12
            assert rel_error(simu._Calc_Psi_Elas(), (1 - d) ** 2 * psi * area) < 1e-9
            assert rel_error(simu._Calc_Psi_Crack(), r * d**2 / 2 * area) < 1e-12
            assert simu.Detect_Damage(mesh.nodes, threshold=0.2)


def test_PhaseField_Q2_on_QUAD4_is_the_straight_QUAD9(make_mesh_2D):
    """u and d varying in space: the damage system matches node by node."""

    def varying(mesh: Mesh) -> Simulations.PhaseField:
        simu = _simu(mesh)
        x, y, _ = mesh._get_function_space(simu.U).get_mesh().coord.T
        X, Y = x / x.max(), y / y.max()
        u = STRAIN * np.column_stack([x * (1 + Y), -v * y * X])
        simu._Set_dofsValues(simu.U, u.ravel())
        simu._Set_dofsValues(simu.D, 0.3 * X)
        return simu

    simu = varying(_one_order(_quad4(make_mesh_2D), 2))
    iso = varying(make_mesh_2D(elemType=ElemType.QUAD9, isOrganised=True))
    coord = simu.mesh._get_function_space(simu.D).get_mesh().coord
    rows = nearest_rows(coord, iso.mesh.coord)

    Kd, _, _, Fd = simu.Assembly(simu.D)
    Kd_iso, _, _, Fd_iso = iso.Assembly(iso.D)

    assert rel_error(Kd.toarray(), Kd_iso[rows][:, rows].toarray()) < 1e-12
    assert rel_error(Fd, Fd_iso[rows]) < 1e-12
    assert rel_error(simu._Calc_Psi_Elas(), iso._Calc_Psi_Elas()) < 1e-12
    assert rel_error(simu._Calc_Psi_Crack(), iso._Calc_Psi_Crack()) < 1e-12
    Sxx, Sxx_iso = (s.Result("Sxx", nodeValues=False) for s in (simu, iso))
    assert rel_error(Sxx, Sxx_iso) < 1e-12


def test_PhaseField_Solve_raises_when_u_and_d_differ_in_order(make_mesh_2D):
    mesh = _quad4(make_mesh_2D)._with_function_space(Simulations.PhaseField.U, 2)
    simu = _simu(mesh)

    with pytest.raises(ValueError, match="one order"):
        simu.Solve()


def test_PhaseField__Calc_Psi_Ext_is_the_work_of_the_given_forces(make_mesh_2D):
    simu = _simu(_quad4(make_mesh_2D))
    f = np.linspace(-1, 1, simu.displacement.size)

    assert np.isclose(simu._Calc_Psi_Ext(f), simu.displacement @ f, rtol=1e-14)
    assert simu._Calc_Psi_Ext(np.zeros_like(f)) == 0
    with pytest.raises(AssertionError, match="f_n"):
        simu._Calc_Psi_Ext(f[:-1])


def test_PhaseField__Calc_Epsilon_is_per_group_and_matches_the_bar():
    mesh = bar_mesh("QUAD4+TRI3")
    simu = _simu(mesh, "Amor", strain=1e-4)

    Exx = component(simu._Calc_Epsilon(), mesh, 0)

    assert rel_error(Exx, 1e-4) < 1e-10


def test_PhaseField__Calc_Sigma_is_per_group_and_uniaxial():
    mesh = bar_mesh("QUAD4+TRI3")
    simu = _simu(mesh, "Amor", strain=1e-4)

    stress = simu._Calc_Sigma()

    assert rel_error(component(stress, mesh, 0), E * 1e-4) < 1e-10
    assert rel_error(component(stress, mesh, 1), 0.0, scale=E * 1e-4) < 1e-10


def test_PhaseField__Calc_Sigma_of_a_uniaxial_3d_strain_is_finite_with_miehe(
    make_mesh_3D,
):
    mesh = make_mesh_3D(elemType=ElemType.HEXA8, isOrganised=True)
    simu = _simu(mesh, "Miehe", d=0.3)

    assert np.isfinite(np.asarray(simu._Calc_Sigma())).all()


def test_PhaseField_Folder_names_the_run_after_its_options(tmp_path):
    folder = str(tmp_path / "PhaseField")

    path = Simulations.PhaseField.folder(
        folder,
        "Steel",
        "Miehe",
        "AT2",
        "CP",
        1e-3,
        "HistoryDamage",
        test=True,
        optimMesh=True,
        closeCrack=True,
        nL=100,
        theta=30.0,
    )

    name = "Steel_Miehe_AT2_CP_closeCrack_optimMesh_HistoryDamage_conv0.001"
    assert path == os.path.join(folder, "Test", f"{name} theta=30.0 nL=100")
    assert os.path.isdir(folder)


def test_PhaseField_Folder_omits_the_defaults(tmp_path):
    path = Simulations.PhaseField.folder(
        str(tmp_path),
        "",
        "He",
        "AT1",
        "",
        1.0,
        "History",
        test=False,
        nL=2.5,
    )

    assert path == os.path.join(str(tmp_path), "He_AT1 nL=2.50")


UNLOADED = [1, 3, 2, 1]
"""Bar end displacements at its bottom, in units of `L0`: loaded then unloaded, so that the history field outlives psi+."""


def _pulled_steps(
    simu: Simulations.PhaseField,
    loads: list[float],
    save: Callable[[int], bool] = lambda step: True,
    between: Callable[[Simulations.PhaseField], object] = lambda simu: None,
) -> None:
    """Pulls the bar end to each of `loads`, twice as far at its top, converged on d alone; calls `between` after each solve and saves the steps `save` picks."""
    mesh = simu.mesh
    length, height = mesh.coord[:, :2].max(0)
    nodesPulled = mesh.nodes_conditions(lambda x, y, z: x == length)
    for step, ud in enumerate(loads):
        simu.Bc_Init()
        _reference.add_bar_supports(simu)
        simu.add_dirichlet(
            nodesPulled, [lambda x, y, z: ud * L0 * (1 + y / height)], ["x"]
        )
        simu.Solve(tolConv=1e-6, convOption=0)
        between(simu)
        if save(step):
            simu.Save_Iter()


def _two_groups() -> Simulations.PhaseField:
    material = models.elastic.Isotropic(2, E, v, plane_stress=True)
    pfm = models.PhaseField(material, "Bourdin", "AT2", GC, L0)
    return Simulations.PhaseField(bar_mesh("QUAD4+TRI3"), pfm)


def test_PhaseField_history_of_every_group_survives_unloading_and_Set_Iter():
    simu = _two_groups()
    _pulled_steps(simu, UNLOADED)
    history = [simu.Result("psiP", nodeValues=False, iter=i) for i in range(4)]

    assert len(simu.mesh.get_list_group_elem()) == 2
    assert np.all(history[0] > 0)
    assert np.all(history[1] >= history[0]) and np.any(history[1] > history[0])
    assert np.array_equal(history[2], history[1])
    assert np.array_equal(history[3], history[1])


def test_PhaseField_saving_every_step_or_once_gives_the_same_damage():
    everyStep, once = _two_groups(), _two_groups()

    _pulled_steps(everyStep, UNLOADED)
    _pulled_steps(once, UNLOADED, save=lambda step: step == len(UNLOADED) - 1)

    assert np.array_equal(once.damage, everyStep.damage)


def test_PhaseField_Result_psiP_between_steps_leaves_the_next_step_alone():
    looked, unlooked = _two_groups(), _two_groups()

    _pulled_steps(looked, UNLOADED, between=lambda simu: simu.Result("psiP"))
    _pulled_steps(unlooked, UNLOADED)

    assert np.array_equal(looked.damage, unlooked.damage)


# ----------------------------------------------
# 2D results: zz, vm and whole tensors from the 6-component state
# ----------------------------------------------


def _affine_phasefield(
    mesh: Mesh, split: str, d: float = DAMAGE
) -> Simulations.PhaseField:
    material = models.elastic.Isotropic(mesh.dim, E, v, plane_stress=False)
    pfm = models.PhaseField(
        material,
        split,
        "AT2",
        GC,
        L0,
    )
    simu = Simulations.PhaseField(mesh, pfm)
    inject_affine(simu, simu.U)
    simu._Set_dofsValues(simu.D, np.full(mesh._get_function_space(simu.D).num_nodes, d))
    return simu


def test_PhaseField_2D_plane_strain_results_are_the_3D_ones(subtests):
    for split in ("Bourdin", "Miehe", "Zhang", "Stress"):
        with subtests.test(split):
            simu2D = _affine_phasefield(unit_square(), split)
            simu3D = _affine_phasefield(unit_slab(), split)

            assert_same_results(simu2D, simu3D, ("Stress", *STRESS_NAMES))
            assert_same_results(simu2D, simu3D, ("Strain", *STRAIN_NAMES))


def test_PhaseField_Miehe_plane_strain_Szz_degrades_the_positive_trace():
    simu = _affine_phasefield(unit_square(), "Miehe")
    lmbda = simu.phaseFieldModel.material.get_lambda()
    g = (1 - DAMAGE) ** 2

    trace = result_e(simu, "Exx") + result_e(simu, "Eyy")
    expected = lmbda * (g * np.maximum(trace, 0) + np.minimum(trace, 0))

    assert np.allclose(result_e(simu, "Szz"), expected, rtol=1e-12)


def test_PhaseField_plane_stress_Ezz_is_the_undamaged_poisson_contraction(subtests):
    for split in ("Bourdin", "Zhang"):
        with subtests.test(split):
            simu = _affine_phasefield(unit_square(), split)
            simu.phaseFieldModel.material.plane_stress = True

            trace = result_e(simu, "Exx") + result_e(simu, "Eyy")

            assert np.allclose(result_e(simu, "Ezz"), -v / (1 - v) * trace, rtol=1e-12)


def test_PhaseField_offers_zz_only_where_the_split_defines_it(subtests):
    cases = {
        ("Amor", False): ("Svm", "Szz", "Stress"),
        ("He", False): ("Svm", "Szz", "Stress"),
        ("AnisotStrain", False): ("Svm", "Szz", "Stress"),
        ("AnisotStress", False): ("Svm", "Szz", "Stress"),
        ("Miehe", True): ("Evm", "Ezz", "Strain"),
        ("Stress", True): ("Evm", "Ezz", "Strain"),
    }
    for (split, planeStress), missing in cases.items():
        with subtests.test(split=split, planeStress=planeStress):
            simu = _affine_phasefield(unit_square(), split)
            simu.phaseFieldModel.material.plane_stress = planeStress

            available = simu.Results_Available()

            assert set(missing).isdisjoint(available)
            assert {"Sxx", "Syy", "Sxy", "Exx", "Eyy", "Exy"} <= set(available)
            assert np.isfinite(result_e(simu, "Sxx")).all()
            with pytest.raises(ValueError, match="is not a result"):
                simu.Result(missing[0])
            elementFields = simu.Results_nodeFields_elementFields(True)[1]
            assert set(missing).isdisjoint(elementFields)


# ----------------------------------------------
# Over the ranks, `make test-mpi`
# ----------------------------------------------


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
def test_PhaseField_Solve_over_the_ranks_matches_the_serial_solve():
    _ranks.check_solve("phasefield")
    _ranks.check_gather("phasefield")


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
def test_PhaseField_Solve_over_the_ranks_leaves_the_ghost_rows_equal_to_their_owners():
    _ranks.check_ghost_rows("phasefield")
