# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""A wrong tangent only slows Newton, never shows as a wrong answer: each one is checked against finite differences of the residual it linearizes."""

import functools

import numpy as np
import pytest

from easyfea.fem import ElemType, MatrixType, FeArray, Kinematics, operators
from easyfea.geoms import Circle

# the operators integrate a hyperelastic law, and laws live in models (rule 7 exception)
from easyfea.models.hyperelastic import NeoHookean

from tests._builders import element_mesh
from tests._numerics import (
    G3,
    H3,
    affine,
    assert_operator_tangent_matches_fd,
    assert_tangent_matches_fd,
    element_dot,
    mandel,
    rel_error,
)
from ._reference import (
    assembled,
    assert_restricts,
    p2_faces,
    up_groups,
)

NonLinear = operators.nonlinear

TYPES = {2: ElemType.TRI3, 3: ElemType.TETRA4}


def _fields(dim: int, elem_type: ElemType, seed: int = 0, layers: int = 1):
    """(group_elem, u_n, u_{n+1}): two random configurations a small step apart."""
    mesh = element_mesh(dim, elem_type, layers)
    rng = np.random.default_rng(seed)
    u_n = rng.standard_normal(mesh.num_nodes * dim) * 0.02
    u_np1 = u_n + rng.standard_normal(mesh.num_nodes * dim) * 0.02
    return mesh.group_elem, u_n, u_np1


def _kinematics(group_elem, u) -> Kinematics:
    return Kinematics(group_elem, u, MatrixType.RIGI)


FIBER = (1.0, 2.0, 2.0)


def _material(group_elem, eta: float = 0.0, tau: float = 0.0) -> NeoHookean:
    """Neo-Hookean, viscous under `eta`, active along `FIBER` under `tau`."""
    material = NeoHookean(group_elem.dim, K=1.0)
    material.eta = eta
    if tau:
        nq = group_elem.get_quadrature(MatrixType.RIGI).num_quadrature_points
        fiber_e_q = np.broadcast_to(FIBER, (group_elem.num_elements, nq, 3))
        material.set_active_stress_vec(FeArray.asfearray(fiber_e_q))
        material.active_stress = tau
    return material


# ----------------------------------------------------------------------------
# second_piola_kirchhoff_stress_tensor
# ----------------------------------------------------------------------------


def test_second_piola_kirchhoff_stress_tensor_tangent_matches_finite_differences(
    subtests,
):
    for dim, elem_type in TYPES.items():
        with subtests.test(elem_type=str(elem_type)):
            group_elem, u, _ = _fields(dim, elem_type)
            mat = _material(group_elem)

            def spk(u_):
                return NonLinear.second_piola_kirchhoff_stress_tensor(
                    mat, _kinematics(group_elem, u_)
                )

            assert_operator_tangent_matches_fd(spk, u, group_elem)


def test_second_piola_kirchhoff_stress_tensor_tangent_is_symmetric(subtests):
    """A hyperelastic tangent without follower loads is symmetric."""
    for dim, elem_type in TYPES.items():
        with subtests.test(elem_type=str(elem_type)):
            group_elem, u, _ = _fields(dim, elem_type)

            K, _ = NonLinear.second_piola_kirchhoff_stress_tensor(
                _material(group_elem), _kinematics(group_elem, u)
            )

            assert rel_error(K, K.transpose(0, 2, 1)) < 1e-10


def test_second_piola_kirchhoff_stress_tensor_residual_does_the_virtual_work_of_s(
    subtests,
):
    """u = G x: R · δu = area · S : sym(Fᵀ H) for δu = H x."""
    for dim, elem_type in TYPES.items():
        with subtests.test(elem_type=str(elem_type)):
            group_elem = element_mesh(dim, elem_type).group_elem
            kinematics = _kinematics(
                group_elem, affine(group_elem.coord, G3[:dim, :dim])
            )
            mat = _material(group_elem)

            _, R = NonLinear.second_piola_kirchhoff_stress_tensor(mat, kinematics)

            F = np.eye(3)
            F[:dim, :dim] += G3[:dim, :dim]
            H = np.zeros((3, 3))
            H[:dim, :dim] = H3[:dim, :dim]
            dE = mandel(F.T @ H, dim)
            S = np.asarray(mat.compute_dWde(kinematics))[0, 0]
            assert (
                rel_error(
                    element_dot(
                        group_elem, R, affine(group_elem.coord, H3[:dim, :dim])
                    ),
                    S @ np.asarray(dE),
                )
                < 1e-10
            )


# ----------------------------------------------------------------------------
# active_stress_tensor
# ----------------------------------------------------------------------------


def test_active_stress_tensor_tangent_matches_finite_differences(subtests):
    for dim, elem_type in TYPES.items():
        with subtests.test(elem_type=str(elem_type)):
            group_elem, u, _ = _fields(dim, elem_type, seed=6)
            mat = _material(group_elem, tau=0.5)

            def active(u_):
                return NonLinear.active_stress_tensor(mat, _kinematics(group_elem, u_))

            assert_operator_tangent_matches_fd(active, u, group_elem)


def test_active_stress_tensor_residual_at_rest_does_the_fiber_work(subtests):
    """u = 0: R · δu = area · τ T̂ · sym(H) T̂ for δu = H x."""
    for dim, elem_type in TYPES.items():
        with subtests.test(elem_type=str(elem_type)):
            group_elem = element_mesh(dim, elem_type).group_elem
            tau = 0.5
            mat = _material(group_elem, tau=tau)

            _, R = NonLinear.active_stress_tensor(
                mat, _kinematics(group_elem, np.zeros(group_elem.num_nodes * dim))
            )

            T = np.array(FIBER) / 3
            T[dim:] = 0
            H = np.zeros((3, 3))
            H[:dim, :dim] = H3[:dim, :dim]
            assert (
                rel_error(
                    element_dot(
                        group_elem, R, affine(group_elem.coord, H3[:dim, :dim])
                    ),
                    tau * T @ H @ T,
                )
                < 1e-12
            )


def test_active_stress_tensor_without_active_stress_returns_nothing():
    group_elem = element_mesh(3, ElemType.HEXA8).group_elem
    kinematics = _kinematics(group_elem, np.zeros(group_elem.num_nodes * 3))

    assert NonLinear.active_stress_tensor(_material(group_elem), kinematics) == (
        None,
        None,
    )


# ----------------------------------------------------------------------------
# kelvin_voigt_damping
# ----------------------------------------------------------------------------


def test_kelvin_voigt_damping_tangent_matches_finite_differences(subtests):
    """Kgeo = ∂R/∂u at fixed velocity."""
    for dim, elem_type in TYPES.items():
        with subtests.test(elem_type=str(elem_type)):
            group_elem, u, v = _fields(dim, elem_type, seed=0)
            mat = _material(group_elem, eta=0.7)

            def damping(u_):
                return NonLinear.kelvin_voigt_damping(
                    mat, _kinematics(group_elem, u_), v
                )

            assert_operator_tangent_matches_fd(damping, u, group_elem)


def test_kelvin_voigt_damping_damping_matrix_is_symmetric_positive(subtests):
    """C = η ∫ BᵀB."""
    for dim, elem_type in TYPES.items():
        with subtests.test(elem_type=str(elem_type)):
            group_elem, u, v = _fields(dim, elem_type, seed=6)

            _, _, C = NonLinear.kelvin_voigt_damping(
                _material(group_elem, eta=0.7), _kinematics(group_elem, u), v
            )

            assert rel_error(C, C.transpose(0, 2, 1)) < 1e-12
            assert np.linalg.eigvalsh(C).min() > -1e-9 * np.abs(C).max()


def test_kelvin_voigt_damping_inactive_returns_nothing(subtests):
    group_elem = element_mesh(2, ElemType.QUAD4).group_elem
    u = np.zeros(group_elem.num_nodes * 2)
    kinematics = _kinematics(group_elem, u)
    for name, eta, v in [("no viscosity", 0.0, u.copy()), ("no velocity", 0.7, None)]:
        with subtests.test(name):
            mat = _material(group_elem, eta=eta)

            assert NonLinear.kelvin_voigt_damping(mat, kinematics, v) == (None,) * 3


# ----------------------------------------------------------------------------
# following_pressure
# ----------------------------------------------------------------------------


@pytest.fixture
def faces():
    """Surface group of a unit cube, its displacement, and its z = 1 face elements."""
    mesh = element_mesh(3, ElemType.TETRA4, layers=2)
    group_elem = mesh.get_list_group_elem(2)[0]
    top = group_elem.get_elements_nodes(mesh.get_nodes_where(lambda x, y, z: z == 1))
    u = np.random.default_rng(4).standard_normal(mesh.num_nodes * 3) * 0.02
    return group_elem, u, top


def test_following_pressure_tangent_matches_finite_differences(faces):
    group_elem, u, _ = faces

    def pressure(u_):
        return NonLinear.following_pressure(group_elem, u_, 2.0)

    assert_operator_tangent_matches_fd(pressure, u, group_elem)


def test_following_pressure_on_a_closed_surface_has_no_resultant(faces):
    group_elem, u, _ = faces

    _, R = NonLinear.following_pressure(group_elem, u, 2.0)

    assert np.abs(R.reshape(group_elem.num_elements, -1, 3).sum((0, 1))).max() < 1e-12


def test_following_pressure_on_a_face_pushes_pressure_times_area(faces):
    group_elem, _, top = faces
    u = np.zeros(group_elem.num_nodes * 3)

    _, R = NonLinear.following_pressure(group_elem, u, 2.0, top)

    resultant = R.reshape(group_elem.num_elements, -1, 3).sum((0, 1))
    assert rel_error(np.abs(resultant), np.array([0, 0, 2.0])) < 1e-12
    others = np.setdiff1d(np.arange(group_elem.num_elements), top)
    assert not np.any(R[others])


def test_following_pressure_without_pressure_or_elements_is_zero(faces):
    group_elem, u, _ = faces

    for K, R in [
        NonLinear.following_pressure(group_elem, u, 0.0),
        NonLinear.following_pressure(group_elem, u, 2.0, np.array([], dtype=int)),
    ]:
        assert not np.any(K) and not np.any(R)


def test_following_pressure_with_p2_u_on_tri3_tangent_matches_finite_differences():
    group_elem, _, _ = p2_faces()
    u = np.random.default_rng(4).standard_normal(group_elem.num_nodes * 3) * 0.02

    def pressure(u_):
        return NonLinear.following_pressure(group_elem, u_, 2.0)

    assert_operator_tangent_matches_fd(pressure, u, group_elem, tol=1e-7)


def test_following_pressure_on_a_curved_tri6_tangent_matches_finite_differences():
    circle = Circle((0, 0), 2.0, 0.6)
    mesh = circle.create_mesh_extrusion([], (0, 0, 0.5), [2], ElemType.TETRA10)
    group_elem = mesh.get_list_group_elem(2)[0]
    u = np.random.default_rng(4).standard_normal(mesh.num_nodes * 3) * 0.02

    def pressure(u_):
        return NonLinear.following_pressure(group_elem, u_, 2.0)

    assert_operator_tangent_matches_fd(pressure, u, group_elem, tol=1e-7)


def test_following_pressure_with_p2_u_on_a_closed_surface_has_no_resultant():
    group_elem, _, _ = p2_faces()
    u = np.random.default_rng(4).standard_normal(group_elem.num_nodes * 3) * 0.02

    _, R = NonLinear.following_pressure(group_elem, u, 2.0)

    assert np.abs(R.reshape(group_elem.num_elements, -1, 3).sum((0, 1))).max() < 1e-12


def test_following_pressure_with_p2_u_on_tri3_is_the_straight_tri6():
    group_elem, iso_elem, dofs = p2_faces()
    u_iso = np.random.default_rng(4).standard_normal(iso_elem.num_nodes * 3) * 0.02
    size = iso_elem.num_nodes * 3

    K, R = NonLinear.following_pressure(group_elem, u_iso[dofs], 2.0)
    K_iso, R_iso = NonLinear.following_pressure(iso_elem, u_iso, 2.0)

    R_iso = assembled(iso_elem, R_iso, size)[dofs]
    K_iso = assembled(iso_elem, K_iso, size)[dofs][:, dofs]
    assert rel_error(assembled(group_elem, R, size), R_iso) < 1e-12
    assert rel_error(assembled(group_elem, K, size), K_iso) < 1e-12


# ----------------------------------------------------------------------------
# penalty_contact
# ----------------------------------------------------------------------------

NORMAL = np.array([0.1, 1.0, 0.0]) / np.linalg.norm([0.1, 1.0])
OBSTACLE = np.array([0.0, 0.05, 0.0])
"""a plane through OBSTACLE with outward normal NORMAL: the bottom edge sits in it"""


@pytest.fixture
def edges():
    mesh = element_mesh(2, ElemType.TRI3, layers=2)
    group_elem = mesh.get_list_group_elem(1)[0]
    u = np.random.default_rng(8).standard_normal(mesh.num_nodes * 2) * 1e-3
    return group_elem, u


def _gap(group_elem, u) -> tuple[FeArray, FeArray]:
    """Signed distance of the displaced quadrature points to the plane, and its normal."""
    x_e_q = np.asarray(group_elem.get_quadrature_coordinates(MatrixType.MASS))
    u_e_q = np.asarray(group_elem.interpolate_at_quadrature_points(u, MatrixType.MASS))
    x_e_q[..., :2] += u_e_q
    gap_e_q = (x_e_q - OBSTACLE) @ NORMAL
    normal_e_q = np.broadcast_to(NORMAL, x_e_q.shape)
    return FeArray.asfearray(gap_e_q), FeArray.asfearray(normal_e_q)


def _contact(group_elem, u, penalty=100.0, elements=None):
    return NonLinear.penalty_contact(
        group_elem, penalty, *_gap(group_elem, u), elements
    )


def test_penalty_contact_tangent_matches_finite_differences(edges):
    group_elem, u = edges

    assert_operator_tangent_matches_fd(
        lambda u_: _contact(group_elem, u_), u, group_elem
    )


def test_penalty_contact_pushes_only_where_it_penetrates(edges):
    group_elem, u = edges
    gap_e_q, _ = _gap(group_elem, u)
    penetrating = np.any(np.asarray(gap_e_q) < 0, axis=1)

    _, R = _contact(group_elem, u)

    assert penetrating.any() and not penetrating.all()
    assert not np.any(R[~penetrating])
    # internal force against the outward push: each element's resultant R · n < 0
    resultants = R[penetrating].reshape(-1, group_elem.num_nodes_per_element, 2).sum(1)
    assert np.all(resultants @ NORMAL[:2] < 0)


def test_penalty_contact_without_penalty_or_elements_is_zero(edges):
    group_elem, u = edges

    for K, R in [
        _contact(group_elem, u, penalty=0.0),
        _contact(group_elem, u, elements=np.array([], dtype=int)),
    ]:
        assert not np.any(K) and not np.any(R)


def test_penalty_contact_restricted_to_elements(edges):
    group_elem, u = edges
    _, R = _contact(group_elem, u)
    hit = np.flatnonzero(np.any(R, axis=1))

    assert_restricts(
        lambda elements: _contact(group_elem, u, elements=elements)[1], hit[:1]
    )


# ----------------------------------------------
# mixed_incompressibility
# ----------------------------------------------

UP_PAIRS = {
    "TRI6": (2, ElemType.TRI6, None),
    "QUAD9": (2, ElemType.QUAD9, None),
    "TETRA10": (3, ElemType.TETRA10, None),
    "HEXA27": (3, ElemType.HEXA27, None),
    "PRISM18": (3, ElemType.PRISM18, None),
    "P2 on TETRA4": (3, ElemType.TETRA4, 2),
}
"""Taylor–Hood pairs, (dim, elem_type, order of u over a linear elem_type)."""

UP_RULE = MatrixType.order(4)


def _incompressibility(u_group, p_group, assembly_p, u, p):
    p_n = np.zeros(p_group.num_nodes)
    p_n[p_group.connect] = p[assembly_p]
    return NonLinear.mixed_incompressibility(
        Kinematics(u_group, u, UP_RULE), p_group, p_n
    )


def test_mixed_incompressibility_blocks_match_fd(subtests):
    for name, (dim, elem_type, order) in UP_PAIRS.items():
        with subtests.test(name):
            u_group, p_group, assembly_u, assembly_p = up_groups(dim, elem_type, order)
            rng = np.random.default_rng(0)
            u = rng.standard_normal(assembly_u.max() + 1) * 0.02
            p = rng.standard_normal(assembly_p.max() + 1)

            evaluate = functools.partial(
                _incompressibility, u_group, p_group, assembly_p
            )
            K_uu, _, K_up, K_pu, _ = evaluate(u, p)

            assert_tangent_matches_fd(
                lambda u_: evaluate(u_, p)[1],
                u,
                K_uu,
                assembly_u,
                tol=1e-7,
            )
            assert_tangent_matches_fd(
                lambda p_: evaluate(u, p_)[1],
                p,
                K_up,
                assembly_p,
                tol=1e-7,
            )
            assert_tangent_matches_fd(
                lambda u_: evaluate(u_, p)[4],
                u,
                K_pu,
                assembly_u,
                tol=1e-7,
            )
            assert np.array_equal(K_pu, K_up.transpose(0, 2, 1))


def test_mixed_incompressibility_of_a_uniform_pressure_resists_a_dilation():
    # at u = 0, S_p = −p I: p > 0 does −p·tr(G)·volume of work on u = G x
    u_group, p_group, assembly_u, assembly_p = up_groups(3, ElemType.TETRA10)
    u = np.zeros(assembly_u.max() + 1)
    p = np.full(assembly_p.max() + 1, 2.0)

    R_u = _incompressibility(
        u_group,
        p_group,
        assembly_p,
        u,
        p,
    )[1]

    work = element_dot(u_group, R_u, affine(u_group.coord, G3))
    assert rel_error(work, -2.0 * np.trace(G3)) < 1e-12


def test_mixed_incompressibility_residual_is_the_volume_lost():
    u_group, p_group, assembly_u, assembly_p = up_groups(3, ElemType.HEXA27)
    eps = 0.01
    u = affine(u_group.coord, eps * np.eye(3))
    p = np.zeros(assembly_p.max() + 1)

    R_p = _incompressibility(
        u_group,
        p_group,
        assembly_p,
        u,
        p,
    )[4]

    assert rel_error(R_p.sum(), 1 - (1 + eps) ** 3) < 1e-12


def test_mixed_incompressibility_rejects_a_rule_p_does_not_share():
    u_group, p_group, assembly_u, _ = up_groups(3, ElemType.TETRA10)
    kinematics = Kinematics(u_group, np.zeros(assembly_u.max() + 1), MatrixType.RIGI)

    with pytest.raises(ValueError, match="order"):
        NonLinear.mixed_incompressibility(
            kinematics, p_group, np.zeros(p_group.num_nodes)
        )
