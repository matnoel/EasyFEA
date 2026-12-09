# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import Callable

import numpy as np
import pytest

from easyfea import ElemType, Mesh, models, simulations, time_schemes
from easyfea.geoms import Circle

from tests._numerics import mandel, rel_error
from . import _reference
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
from ._simus import dofs_of_iso, inject_uneven_stretch, measure, pulled_bar
from . import _ranks

E, v = 210e3, 0.3
UD = 1e-3
L, H = 120.0, 13.0


def _quad4_bar(make_mesh_2d) -> Mesh:
    return make_mesh_2d(elem_type=ElemType.QUAD4, is_organised=True)


def _pulled_bar(mesh: Mesh) -> simulations.Elastic:
    """`pulled_bar` stretched by UD at x = L."""
    return pulled_bar(mesh, [E * UD / mesh.coord[:, 0].max()])


def test_elastic_stiffness_holds_the_rigid_motions(make_mesh_2d):
    mesh = _quad4_bar(make_mesh_2d)
    simu = simulations.Elastic(mesh, models.elastic.Isotropic(2, E, v))
    x, y = mesh.coord[:, 0], mesh.coord[:, 1]
    rigid = {
        "x": np.column_stack([np.ones_like(x), 0 * x]),
        "y": np.column_stack([0 * x, np.ones_like(x)]),
        "rotation": np.column_stack([-y, x]),
    }

    K = simu.assemble()[0]

    scale = abs(K).max() * np.abs(mesh.coord).max()
    for u in rigid.values():
        assert rel_error(K @ u.ravel(), 0.0, scale=scale) < 1e-12


def test_elastic_stiffness_stores_half_e_eps2_v_in_a_pulled_bar(make_mesh_2d):
    simu = _pulled_bar(_quad4_bar(make_mesh_2d))
    length = simu.mesh.coord[:, 0].max()
    K = simu.assemble()[0]

    energy = simu.displacement @ K @ simu.displacement / 2

    expected = E * (UD / length) ** 2 / 2 * measure(simu.mesh)
    assert rel_error(energy, expected) < 1e-12


def test_elastic_rejects_a_model_that_is_not_elastic(make_mesh_2d):
    with pytest.raises(AssertionError, match="elastic model"):
        simulations.Elastic(make_mesh_2d(), models.Thermal(1.0))


def test_elastic_displacement_of_the_pulled_bar_gives_its_exact_stress(make_mesh_2d):
    mesh = _quad4_bar(make_mesh_2d)
    simu = _pulled_bar(mesh)
    length = mesh.coord[:, 0].max()

    Sxx = simu.get_result("Sxx", at_nodes=False)
    Syy = simu.get_result("Syy", at_nodes=False)

    ux = simu.displacement.reshape(mesh.num_nodes, 2)[:, 0]
    assert np.array_equal(ux, UD / length * mesh.coord[:, 0])
    assert rel_error(Sxx, _reference.bar_stress(E, length, UD)) < 1e-12
    assert rel_error(Syy, 0.0, scale=E * UD) < 1e-12


def _dynamic(make_mesh_2d) -> tuple[simulations.Elastic, np.ndarray]:
    """A Newmark simulation with u, 2u and 3u injected; returns it and u."""
    mesh = _quad4_bar(make_mesh_2d)
    simu = simulations.Elastic(mesh, models.elastic.Isotropic(2, E, v))
    simu.set_solver_hyperbolic_algorithm(0.1)
    u = np.linspace(0, 1, mesh.num_nodes * 2)
    simu._set_dofs_values(simu.problem_type, u, 2 * u, 3 * u)
    return simu, u


def test_elastic_speed_is_the_velocity_dof_vector(make_mesh_2d):
    simu, u = _dynamic(make_mesh_2d)

    assert np.array_equal(simu.speed, 2 * u)


def test_elastic_accel_is_the_acceleration_dof_vector(make_mesh_2d):
    simu, u = _dynamic(make_mesh_2d)

    assert np.array_equal(simu.accel, 3 * u)


def test_elastic_material_is_the_given_model(make_mesh_2d):
    material = models.elastic.Isotropic(2)

    simu = simulations.Elastic(make_mesh_2d(), material)

    assert simu.material is material


def _isotropic() -> models.elastic.Isotropic:
    return models.elastic.Isotropic(2)


def _transversely_isotropic() -> models.elastic.TransverselyIsotropic:
    return models.elastic.TransverselyIsotropic(
        2,
        El=10,
        Et=10,
        Gl=10,
        vl=0.1,
        vt=0.1,
    )


def _anisotropic() -> models.elastic.Anisotropic:
    P = models.get_pmat(np.array([0.0, 1.0]), np.array([-1.0, 0.0]))
    C = models.apply_pmat(P, _transversely_isotropic().C)
    return models.elastic.Anisotropic(2, C, False)


def _toggle_plane_stress(material) -> None:
    material.plane_stress = not material.plane_stress


CHANGES: dict[str, tuple[Callable, Callable]] = {
    "isotropic E": (_isotropic, lambda m: setattr(m, "E", 2 * m.E)),
    "isotropic v": (_isotropic, lambda m: setattr(m, "v", 0.2)),
    "isotropic plane_stress": (_isotropic, _toggle_plane_stress),
    "transversely isotropic El": (
        _transversely_isotropic,
        lambda m: setattr(m, "El", 2 * m.El),
    ),
    "transversely isotropic Et": (
        _transversely_isotropic,
        lambda m: setattr(m, "Et", 2 * m.Et),
    ),
    "transversely isotropic Gl": (
        _transversely_isotropic,
        lambda m: setattr(m, "Gl", 2 * m.Gl),
    ),
    "transversely isotropic vl": (
        _transversely_isotropic,
        lambda m: setattr(m, "vl", 0.2),
    ),
    "transversely isotropic vt": (
        _transversely_isotropic,
        lambda m: setattr(m, "vt", 0.4),
    ),
    "transversely isotropic plane_stress": (
        _transversely_isotropic,
        _toggle_plane_stress,
    ),
    "anisotropic C": (
        _anisotropic,
        lambda m: m.set_c(_isotropic().C, False),
    ),
}


def test_elastic_material_change_flags_reassembly(
    subtests, make_mesh_2d, assert_change_flags_reassembly
):
    mesh = make_mesh_2d()
    for name, (make, change) in CHANGES.items():
        with subtests.test(change=name):
            material = make()
            simu = simulations.Elastic(mesh, material)

            assert_change_flags_reassembly(simu, lambda: change(material))


INVALID = {
    "negative E": ("E", -10),
    "v above 0.5": ("v", 10),
    "plane_stress not a bool": ("plane_stress", 10),
}


def test_elastic_material_rejected_change_does_not_flag_reassembly(
    subtests, make_mesh_2d
):
    mesh = make_mesh_2d()
    for case, (name, value) in INVALID.items():
        with subtests.test(change=case):
            material = _isotropic()
            simu = simulations.Elastic(mesh, material)
            simu.assemble()
            assert not simu.needs_update

            with pytest.raises(AssertionError):
                setattr(material, name, value)

            assert not simu.needs_update


def test_elastic_set_rayleigh_damping_coefs_builds_c_from_k_and_m(make_mesh_2d):
    simu = simulations.Elastic(make_mesh_2d(), models.elastic.Isotropic(2))
    simu.rho = 7.8
    K, C, M, _ = simu.assemble()
    assert not C.data.any()

    simu.set_rayleigh_damping_coefs(coef_m=0.3, coef_k=2e-3)
    K, C, M, _ = simu.assemble()

    expected = 2e-3 * K + 0.3 * M
    assert rel_error(C.toarray(), expected.toarray()) < 1e-14


def test_elastic__compute_strain_energy_of_a_pulled_bar_is_half_e_eps2_v(
    make_mesh_2d,
):
    mesh = _quad4_bar(make_mesh_2d)
    simu = _pulled_bar(mesh)
    length = mesh.coord[:, 0].max()
    expected = E * (UD / length) ** 2 / 2 * measure(mesh)

    W_e = simu.get_result("strain_energy_e", at_nodes=False)

    assert rel_error(simu.get_result("strain_energy"), expected) < 1e-10
    assert W_e.shape == (mesh.num_elements,)
    assert rel_error(W_e.sum(), expected) < 1e-10


def test_elastic__compute_epsilon_is_per_group_and_uniaxial(subtests):
    for mesh_name in BAR_MESHES:
        with subtests.test(mesh=mesh_name):
            mesh = bar_mesh(mesh_name)
            simu = _pulled_bar(mesh)

            strain = simu._compute_epsilon()

            assert rel_error(component(strain, mesh, 0), UD / L) < 1e-10
            assert rel_error(component(strain, mesh, 1), -v * UD / L) < 1e-10
            assert rel_error(component(strain, mesh, -1), 0.0, scale=UD / L) < 1e-10


def test_elastic__compute_sigma_is_per_group_and_uniaxial(subtests):
    for mesh_name in BAR_MESHES:
        with subtests.test(mesh=mesh_name):
            mesh = bar_mesh(mesh_name)
            simu = _pulled_bar(mesh)

            stress = simu._compute_sigma()

            Sxx = E * UD / L
            assert rel_error(component(stress, mesh, 0), Sxx) < 1e-10
            assert rel_error(component(stress, mesh, 1), 0.0, scale=Sxx) < 1e-10


def test_elastic_results_get_iteration_summary_reports_the_energy_and_extremes(
    make_mesh_3d,
):
    simu = _pulled_bar(make_mesh_3d(elem_type=ElemType.HEXA8, is_organised=True))

    summary = simu.get_results_iteration_summary()

    assert f"W def = {simu.get_result('strain_energy'):.2f}" in summary
    assert f"Ux max = {UD:.2e}" in summary
    assert "Uz max" in summary


def test_elastic_results_node_fields_element_fields_adds_speed_and_accel_when_dynamic(
    make_mesh_2d,
):
    simu = simulations.Elastic(make_mesh_2d(), models.elastic.Isotropic(2))
    static = simu.get_results_node_fields_element_fields(details=True)

    simu.set_solver_hyperbolic_algorithm(0.1, time_schemes.hyperbolic.Midpoint)

    assert static == (["displacement"], ["Svm", "stress", "strain"])
    assert simu.get_results_node_fields_element_fields()[0] == [
        "displacement",
        "speed",
        "accel",
    ]


# ----------------------------------------------------------------------------
# function spaces: the field's space against the geometry
# ----------------------------------------------------------------------------

ELASTIC = simulations.Elastic.problem_type
G = np.array([[1e-3, 2e-3, 0.0], [0.0, -1e-3, 3e-3], [1e-3, 0.0, 2e-3]])
"""An affine displacement u = G x for the patch tests."""


def _cylinder(elem_type: ElemType) -> Mesh:
    """Unit radius, height 0.5: curved sides on a quadratic geometry."""
    circle = Circle((0, 0), 2.0, 0.6)
    return circle.create_mesh_extrusion([], (0, 0, 0.5), [2], elem_type)


def _stretched(mesh: Mesh) -> simulations.Elastic:
    """Stretched unevenly along x, injected: never solved."""
    simu = simulations.Elastic(mesh, models.elastic.Isotropic(3, E=1.0, v=0.3))
    inject_uneven_stretch(simu, 0.02)
    return simu


def _patch_error(mesh: Mesh, is_boundary: Callable) -> float:
    """Relative residual of u = G x on the DOFs off the nodes `is_boundary` selects."""
    simu = simulations.Elastic(mesh, models.elastic.Isotropic(3, E=1.0, v=0.3))
    space = mesh._get_function_space(ELASTIC)
    nodes_boundary = mesh.get_nodes_where(is_boundary, problem_type=ELASTIC)
    dofs_boundary = simu.get_nodes_dofs(nodes_boundary, ["x", "y", "z"], ELASTIC)
    u = (space.get_mesh().coord @ G.T).ravel()
    K = simu.assemble()[0]
    free = np.setdiff1d(np.arange(u.size), dofs_boundary)
    assert free.size > 0
    return np.abs(K[free] @ u).max() / (np.abs(K).max() * np.abs(u).max())


def _on_box(x, y, z):
    return (x == 0) | (x == 1) | (y == 0) | (y == 1) | (z == 0) | (z == 1)


def _on_cylinder(x, y, z):
    return np.isclose(np.hypot(x, y), 1.0, atol=1e-8) | (z == 0) | (z == 0.5)


def test_elastic_p2_on_tetra4_is_the_straight_tetra10(unit_box):
    simu = _stretched(unit_box(ElemType.TETRA4)._with_function_space(ELASTIC, 2))
    iso = _stretched(unit_box(ElemType.TETRA10))
    dofs = dofs_of_iso(simu, iso)

    K, K_iso = simu.assemble()[0], iso.assemble()[0][dofs][:, dofs]

    assert rel_error(K.toarray(), K_iso.toarray()) < 1e-12
    svm = simu.get_result("Svm", at_nodes=False)
    assert rel_error(svm, iso.get_result("Svm", at_nodes=False)) < 1e-12


def test_elastic_p1_on_a_straight_tetra10_is_the_tetra4(unit_box):
    simu = _stretched(unit_box(ElemType.TETRA10)._with_function_space(ELASTIC, 1))
    iso = _stretched(unit_box(ElemType.TETRA4))
    dofs = dofs_of_iso(simu, iso)

    K, K_iso = simu.assemble()[0], iso.assemble()[0][dofs][:, dofs]

    # the partner TETRA4 group integrates as the TETRA4 mesh does
    assert np.array_equal(K.toarray(), K_iso.toarray())


def test_elastic_patch_test_holds_iso_and_p2_on_tetra4(unit_box, subtests):
    for name, mesh, is_boundary in [
        ("TETRA4", unit_box(ElemType.TETRA4), _on_box),
        (
            "P2 on TETRA4",
            unit_box(ElemType.TETRA4)._with_function_space(ELASTIC, 2),
            _on_box,
        ),
        ("curved TETRA10", _cylinder(ElemType.TETRA10), _on_cylinder),
    ]:
        with subtests.test(name):
            assert _patch_error(mesh, is_boundary) < 1e-10


# ----------------------------------------------
# 2D results: zz, vm and whole tensors from the 6-component state
# ----------------------------------------------


def _affine_elastic(mesh: Mesh, material) -> simulations.Elastic:
    simu = simulations.Elastic(mesh, material)
    inject_affine(simu, simu.problem_type)
    return simu


def _rotated_transversely_isotropic(dim: int, plane_stress: bool = False):
    return models.elastic.TransverselyIsotropic(
        dim,
        El=30e3,
        Et=10e3,
        Gl=5e3,
        vl=0.25,
        vt=0.35,
        axis_l=(np.cos(0.4), np.sin(0.4), 0),
        axis_t=(-np.sin(0.4), np.cos(0.4), 0),
        plane_stress=plane_stress,
    )


def test_elastic_2d_plane_strain_results_are_the_3d_ones(subtests):
    cases = {
        "Isotropic": lambda dim: models.elastic.Isotropic(
            dim, E, v, plane_stress=False
        ),
        "rotated TransverselyIsotropic": _rotated_transversely_isotropic,
    }
    for name, material in cases.items():
        with subtests.test(name):
            simu_2d = _affine_elastic(unit_square(), material(2))
            simu_3d = _affine_elastic(unit_slab(), material(3))

            assert_same_results(simu_2d, simu_3d, ("stress", *STRESS_NAMES))
            assert_same_results(simu_2d, simu_3d, ("strain", *STRAIN_NAMES))


def test_elastic_isotropic_plane_strain_szz_is_v_times_the_in_plane_trace():
    simu = _affine_elastic(
        unit_square(), models.elastic.Isotropic(2, E, v, plane_stress=False)
    )

    expected = v * (result_e(simu, "Sxx") + result_e(simu, "Syy"))

    assert np.allclose(result_e(simu, "Szz"), expected, rtol=1e-12)
    assert np.abs(result_e(simu, "Ezz")).max() == 0


def test_elastic_isotropic_plane_stress_ezz_is_the_poisson_contraction():
    simu = _affine_elastic(
        unit_square(), models.elastic.Isotropic(2, E, v, plane_stress=True)
    )
    Exx, Eyy, Ezz, Exy = (result_e(simu, name) for name in ("Exx", "Eyy", "Ezz", "Exy"))

    assert np.allclose(Ezz, -v / (1 - v) * (Exx + Eyy), rtol=1e-12)
    assert np.abs(result_e(simu, "Szz")).max() == 0
    evm = np.sqrt(
        0.5 * ((Exx - Eyy) ** 2 + (Eyy - Ezz) ** 2 + (Ezz - Exx) ** 2 + 6 * Exy**2)
    )
    assert np.allclose(result_e(simu, "Evm"), evm, rtol=1e-12)


def test_elastic_rotated_orthotropic_plane_stress_has_no_out_of_plane_stress():
    simu = _affine_elastic(
        unit_square(), _rotated_transversely_isotropic(2, plane_stress=True)
    )

    stress = result_e(simu, "stress").reshape(simu.mesh.num_elements, 6)

    assert np.abs(stress[:, 2:5]).max() <= 1e-12 * np.abs(stress).max()


def test_elastic_2d_only_c_offers_no_out_of_plane_stress():
    C = _rotated_transversely_isotropic(2).C
    simu = _affine_elastic(unit_square(), models.elastic.Anisotropic(2, C, False))

    available = simu.get_results_available()
    summary = simu.get_results_iteration_summary()

    assert {"Svm", "Szz", "stress"}.isdisjoint(available)
    assert {"Sxx", "Syy", "Sxy", "Ezz", "Evm", "strain"} <= set(available)
    with pytest.raises(ValueError, match="'Svm' is not a result"):
        simu.get_result("Svm")
    assert np.allclose(
        result_e(simu, "Sxx"),
        C[0] @ mandel(GRAD),
    )
    assert simu.get_results_node_fields_element_fields(True)[1] == ["strain"]
    assert "Svm" not in summary and "Evm max" in summary


# ----------------------------------------------
# Over the ranks, `make test-mpi`
# ----------------------------------------------


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
@pytest.mark.parametrize("case", ["elastic", "newmark"])
def test_elastic_solve_over_the_ranks_matches_the_serial_solve(case):
    _ranks.check_solve(case)
    _ranks.check_gather(case)


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
def test_elastic_solve_over_the_ranks_leaves_the_ghost_rows_equal_to_their_owners():
    _ranks.check_ghost_rows("newmark")
