# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Every strain measure of an affine displacement u = G x is exact at every quadrature point: F = I + G."""

import pytest
import numpy as np

from easyfea.fem import ElemType, MatrixType, Mesh, Kinematics
from easyfea.geoms import Domain, Line

from tests._numerics import G3, H3, affine, mandel, rel_error, unmandel

T1 = np.array([1.0, 2.0, 2.0]) / 3
T2 = np.array([2.0, -2.0, 1.0]) / 3


def _mesh(dim: int) -> Mesh:
    if dim == 1:
        line = Line((0, 0), (2, 0), 0.5)
        return line.create_mesh_1d(ElemType.SEG3)
    contour = Domain((0, 0), (2, 1), 0.5)
    if dim == 2:
        return contour.create_mesh_2d([], ElemType.QUAD8, is_organised=True)
    return contour.create_mesh_extrusion(
        [], (0, 0, 1), [2], ElemType.HEXA20, is_organised=True
    )


def _pad(A: np.ndarray, dim: int, diagonal: float = 0.0) -> np.ndarray:
    """`A[:dim, :dim]` in a 3 × 3 whose other diagonal entries are `diagonal`."""
    padded = diagonal * np.eye(3)
    padded[:dim, :dim] = A[:dim, :dim]
    return padded


def _mandel_matrix(dim: int, func) -> np.ndarray:
    """Matrix of the linear map `func` on symmetric 3 × 3 tensors, in Kelvin–Mandel components."""
    n = {1: 1, 2: 3, 3: 6}[dim]
    basis = []
    for i in range(n):
        e = np.zeros(n)
        e[i] = 1
        basis.append(unmandel(e))
    return np.array([mandel(func(B), dim) for B in basis]).T


class Case:
    """Kinematics of u = G x on a `dim` mesh, with its closed-form F and C."""

    def __init__(self, dim: int):
        self.dim = dim
        self.mesh = _mesh(dim)
        self.kinematics = Kinematics(
            self.mesh.group_elem, affine(self.mesh.coord, G3[:dim, :dim])
        )
        self.G = _pad(G3, dim)
        self.F = np.eye(3) + self.G
        self.C = self.F.T @ self.F

    def assert_everywhere(self, values, expected) -> None:
        values = np.asarray(values)
        expected = np.broadcast_to(expected, values.shape)
        assert rel_error(values, expected, scale=1.0) < 1e-10


@pytest.fixture(scope="module")
def cases() -> list[Case]:
    """One case per dimension."""
    return [Case(dim) for dim in [1, 2, 3]]


# ----------------------------------------------------------------------------
# construction
# ----------------------------------------------------------------------------


def test_kinematics_rejects_a_displacement_of_the_wrong_size():
    mesh = _mesh(2)

    with pytest.raises(AssertionError):
        Kinematics(mesh.group_elem, np.zeros(2 * mesh.num_nodes + 1))


def test_kinematics__check_format_needs_a_group_of_elements():
    mesh = _mesh(2)

    Kinematics._check_format(mesh.group_elem, np.zeros(2 * mesh.num_nodes))
    with pytest.raises(AssertionError):
        Kinematics._check_format(mesh, np.zeros(2 * mesh.num_nodes))  # type: ignore [arg-type]


def test_kinematics_group_elem_is_the_given_group(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            assert case.kinematics.group_elem is case.mesh.group_elem


def test_kinematics_displacement_is_the_given_field(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            assert np.array_equal(
                case.kinematics.displacement,
                affine(case.mesh.coord, G3[: case.dim, : case.dim]),
            )


def test_kinematics_get_parameter_holds_the_value_at_the_integration_points(
    cases: list[Case], subtests
):
    for case in cases:
        ne = case.mesh.num_elements
        nq = case.mesh.group_elem.get_quadrature(MatrixType.RIGI).num_quadrature_points
        get = case.kinematics.get_parameter
        with subtests.test("a scalar stays a float", dim=case.dim):
            assert get(2.0) == 2.0 and isinstance(get(2.0), float)
        with subtests.test("per element", dim=case.dim):
            values = get(np.arange(ne, dtype=float))
            assert values.shape == (ne, nq)
            assert np.array_equal(values[:, -1], np.arange(ne))
        with subtests.test("a constant tensor", dim=case.dim):
            values = get(np.eye(3), tensor_shape=(3, 3))
            assert values.shape == (ne, nq, 3, 3)
        with subtests.test("any other shape raises", dim=case.dim):
            with pytest.raises(ValueError):
                get(np.zeros(ne + 1))


def test_kinematics_matrix_type_is_read_only(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            assert case.kinematics.matrix_type == MatrixType.RIGI
            with pytest.raises(AttributeError):
                case.kinematics.matrix_type = MatrixType.MASS  # type: ignore[misc]


def test_kinematics_displacement_e_q_repeats_the_element_dofs_and_is_not_cached(
    cases: list[Case], subtests
):
    for case in cases:
        with subtests.test(dim=case.dim):
            kinematics = case.kinematics
            group_elem = kinematics.group_elem
            nq = group_elem.get_quadrature(kinematics.matrix_type).num_quadrature_points

            u_e_q = kinematics.displacement_e_q

            assert u_e_q.shape == (
                group_elem.num_elements,
                nq,
                group_elem.num_nodes_per_element * case.dim,
            )
            u_e = kinematics.displacement[group_elem.get_assembly(case.dim)]
            assert np.array_equal(np.asarray(u_e_q)[:, -1], u_e)
            assert kinematics.displacement_e_q is not u_e_q


def test_kinematics__get_dims_reads_the_displacement_dimension(
    cases: list[Case], subtests
):
    for case in cases:
        with subtests.test(dim=case.dim):
            group_elem = case.mesh.group_elem
            nq = group_elem.get_quadrature(MatrixType.RIGI).num_quadrature_points

            assert case.kinematics._get_dims() == (
                group_elem.num_elements,
                nq,
                case.dim,
            )


def test_kinematics_dim_is_the_displacement_dimension(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            assert case.kinematics.dim == case.dim


# ----------------------------------------------------------------------------
# strain measures
# ----------------------------------------------------------------------------


def test_kinematics_compute_grad_u_is_the_gradient_padded_to_3x3(
    cases: list[Case], subtests
):
    for case in cases:
        with subtests.test(dim=case.dim):
            case.assert_everywhere(case.kinematics.compute_grad_u(), case.G)


def test_kinematics_compute_grad_u_is_computed_once(monkeypatch):
    mesh = _mesh(2)
    group_elem = mesh.group_elem
    kinematics = Kinematics(group_elem, affine(mesh.coord, G3[:2, :2]))
    calls = []
    original = group_elem.get_gradient

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(group_elem, "get_gradient", counting)

    grad_u = kinematics.compute_grad_u()
    kinematics.compute_jacobian_matrix()
    kinematics.compute_green_lagrange()

    assert kinematics.compute_grad_u() is grad_u
    assert len(calls) == 1


def test_kinematics_compute_f_is_identity_plus_the_gradient(
    cases: list[Case], subtests
):
    for case in cases:
        with subtests.test(dim=case.dim):
            case.assert_everywhere(case.kinematics.compute_jacobian_matrix(), case.F)


def test_kinematics_compute_jacobian_is_the_determinant_of_f(
    cases: list[Case], subtests
):
    for case in cases:
        with subtests.test(dim=case.dim):
            case.assert_everywhere(
                case.kinematics.compute_jacobian(), np.linalg.det(case.F)
            )


def test_kinematics_compute_c_is_ftf(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            case.assert_everywhere(case.kinematics.compute_c(), case.C)


def test_kinematics__compute_c_lists_the_components_row_by_row(
    cases: list[Case], subtests
):
    for case in cases:
        with subtests.test(dim=case.dim):
            components = case.kinematics._compute_c()

            assert len(components) == 9
            for component, expected in zip(components, case.C.ravel()):
                case.assert_everywhere(component, expected)


def test_kinematics_compute_green_lagrange_is_half_c_minus_i(
    cases: list[Case], subtests
):
    for case in cases:
        with subtests.test(dim=case.dim):
            E = case.kinematics.compute_green_lagrange()

            case.assert_everywhere(E, (case.C - np.eye(3)) / 2)


def test_kinematics_compute_epsilon_is_the_mandel_symmetric_gradient(
    cases: list[Case], subtests
):
    for case in cases:
        with subtests.test(dim=case.dim):
            if case.dim == 1:
                pytest.skip("no B operator in 1D")

            epsilon = case.kinematics.compute_epsilon()

            case.assert_everywhere(epsilon, mandel(case.G, case.dim))
            assert case.kinematics.compute_epsilon() is epsilon


def test_kinematics_compute_epsilon_3d_pads_the_strain(cases: list[Case], subtests):
    for case in cases[1:]:
        with subtests.test(dim=case.dim):
            epsilon = case.kinematics.compute_epsilon_3d()

            assert epsilon.shape[-1] == 6
            case.assert_everywhere(epsilon, mandel(case.G, 3))


def test_kinematics_compute_edot_vec_is_sym_ft_gradv(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            if case.dim == 1:
                pytest.skip("De is 2D or 3D")
            H = _pad(H3, case.dim)
            velocity = affine(case.mesh.coord, H3[: case.dim, : case.dim])

            Edot = case.kinematics.compute_edot_vec(velocity)

            case.assert_everywhere(Edot, mandel(case.F.T @ H, case.dim))


def test_kinematics_compute_de_maps_flat_gradv_to_sym_ft_gradv(
    cases: list[Case], subtests
):
    for case in cases:
        with subtests.test(dim=case.dim):
            if case.dim == 1:
                pytest.skip("De is 2D or 3D")
            dim = case.dim
            H = _pad(H3, dim)

            De = case.kinematics.compute_de()

            values = np.asarray(De) @ H[:dim, :dim].ravel()
            case.assert_everywhere(values, mandel(case.F.T @ H, dim))


def test_kinematics_compute_deta_maps_flat_graddu_to_sym_gradvt_graddu(
    cases: list[Case], subtests
):
    """∂Ė/∂(∇u)·∇δu = sym(∇vᵀ ∇δu) at fixed velocity."""
    for case in cases:
        with subtests.test(dim=case.dim):
            if case.dim == 1:
                pytest.skip("Deta is 2D or 3D")
            dim = case.dim
            H = _pad(H3, dim)
            K = _pad(G3.T, dim)

            Deta = case.kinematics.compute_deta(affine(case.mesh.coord, H3[:dim, :dim]))

            values = np.asarray(Deta) @ K[:dim, :dim].ravel()
            case.assert_everywhere(values, mandel(H.T @ K, dim))


# ----------------------------------------------------------------------------
# isotropic invariants
# ----------------------------------------------------------------------------


def _cofactor(C: np.ndarray) -> np.ndarray:
    return np.linalg.det(C) * np.linalg.inv(C).T


def test_kinematics_compute_i1_is_the_trace_of_c(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            case.assert_everywhere(case.kinematics.compute_i1(), np.trace(case.C))


def test_kinematics_compute_di1_dc_is_the_identity(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            case.assert_everywhere(
                case.kinematics.compute_dI1dC(), mandel(np.eye(3), case.dim)
            )


def test_kinematics_compute_d2i1_dc_is_zero(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            d2I1dC = case.kinematics.compute_d2I1dC()

            assert d2I1dC.shape[-1] == {1: 1, 2: 3, 3: 6}[case.dim]
            assert not np.any(d2I1dC)


def test_kinematics_compute_i2_is_the_second_invariant(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            C = case.C
            I2 = (np.trace(C) ** 2 - np.trace(C @ C)) / 2

            case.assert_everywhere(case.kinematics.compute_i2(), I2)


def test_kinematics_compute_di2_dc_is_i1_i_minus_c(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            C = case.C

            dI2dC = case.kinematics.compute_dI2dC()

            case.assert_everywhere(dI2dC, mandel(np.trace(C) * np.eye(3) - C, case.dim))


def test_kinematics_compute_d2i2_dc_differentiates_i1_i_minus_c(
    cases: list[Case], subtests
):
    for case in cases:
        with subtests.test(dim=case.dim):
            expected = _mandel_matrix(
                case.dim, lambda dC: np.trace(dC) * np.eye(3) - dC
            )

            case.assert_everywhere(case.kinematics.compute_d2I2dC(), expected)


def test_kinematics_compute_i3_is_the_determinant_of_c(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            case.assert_everywhere(case.kinematics.compute_i3(), np.linalg.det(case.C))


def test_kinematics_compute_di3_dc_is_the_cofactor_of_c(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            case.assert_everywhere(
                case.kinematics.compute_dI3dC(), mandel(_cofactor(case.C), case.dim)
            )


def test_kinematics_compute_d2i3_dc_differentiates_the_cofactor(
    cases: list[Case], subtests
):
    """The cofactor is quadratic in C: a central difference is exact."""
    for case in cases:
        with subtests.test(dim=case.dim):
            C, h = case.C, 1e-3

            def dcof(dC: np.ndarray) -> np.ndarray:
                return (_cofactor(C + h * dC) - _cofactor(C - h * dC)) / (2 * h)

            expected = _mandel_matrix(case.dim, dcof)

            case.assert_everywhere(case.kinematics.compute_d2I3dC(), expected)


# ----------------------------------------------------------------------------
# anisotropic invariants
# ----------------------------------------------------------------------------


def _in_dim(T: np.ndarray, dim: int) -> np.ndarray:
    """T with its components above `dim` zeroed."""
    T = T.copy()
    T[dim:] = 0
    return T


def test_kinematics__get_normalized_components_zeroes_the_components_above_dim(
    cases: list[Case], subtests
):
    for case in cases:
        with subtests.test(dim=case.dim):
            components = case.kinematics._get_normalized_components(T1)

            for component, expected in zip(components, _in_dim(T1, case.dim)):
                case.assert_everywhere(component, expected)


def test_kinematics__compute_anisotropic_invariants_is_t1_c_t2(
    cases: list[Case], subtests
):
    for case in cases:
        with subtests.test(dim=case.dim):
            t1, t2 = _in_dim(T1, case.dim), _in_dim(T2, case.dim)

            value = case.kinematics._compute_anisotropic_invariants(T1, T2)

            case.assert_everywhere(value, t1 @ case.C @ t2)


def test_kinematics__compute_anisotropic_invariants_first_derivatives_is_sym_t1_t2(
    cases: list[Case], subtests
):
    for case in cases:
        with subtests.test(dim=case.dim):
            t1, t2 = _in_dim(T1, case.dim), _in_dim(T2, case.dim)

            values = case.kinematics._compute_anisotropic_invariants_first_derivatives(
                T1, T2
            )

            case.assert_everywhere(values, mandel(np.outer(t1, t2), case.dim))


def test_kinematics_compute_i4_is_t_c_t(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            t = _in_dim(T1, case.dim)

            case.assert_everywhere(case.kinematics.compute_i4(T1), t @ case.C @ t)


def test_kinematics_compute_i4_takes_a_direction_per_element(
    cases: list[Case], subtests
):
    for case in cases:
        with subtests.test(dim=case.dim):
            ne = case.mesh.group_elem.num_elements
            t = _in_dim(T1, case.dim)

            I4 = case.kinematics.compute_i4(np.tile(T1, (ne, 1)))

            case.assert_everywhere(I4, t @ case.C @ t)


def test_kinematics_compute_i4_rejects_a_direction_sampled_at_another_rule():
    mesh = _mesh(3)
    kinematics = Kinematics(
        mesh.group_elem, np.zeros(3 * mesh.num_nodes), MatrixType.RIGI
    )
    T = mesh.group_elem.interpolate_at_quadrature_points(
        np.tile(T1, mesh.num_nodes), MatrixType.order(1)
    )

    with pytest.raises(ValueError, match="integration rule"):
        kinematics.compute_i4(T)


def test_kinematics_compute_di4_dc_is_t_outer_t(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            t = _in_dim(T1, case.dim)

            case.assert_everywhere(
                case.kinematics.compute_dI4dC(T1), mandel(np.outer(t, t), case.dim)
            )


def test_kinematics_compute_d2i4_dc_is_zero(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            assert not np.any(case.kinematics.compute_d2I4dC())


def test_kinematics_compute_i6_is_t_c_t(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            t = _in_dim(T2, case.dim)

            case.assert_everywhere(case.kinematics.compute_i6(T2), t @ case.C @ t)


def test_kinematics_compute_di6_dc_is_t_outer_t(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            t = _in_dim(T2, case.dim)

            case.assert_everywhere(
                case.kinematics.compute_dI6dC(T2), mandel(np.outer(t, t), case.dim)
            )


def test_kinematics_compute_d2i6_dc_is_zero(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            assert not np.any(case.kinematics.compute_d2I6dC())


def test_kinematics_compute_i8_is_t1_c_t2(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            t1, t2 = _in_dim(T1, case.dim), _in_dim(T2, case.dim)

            case.assert_everywhere(case.kinematics.compute_i8(T1, T2), t1 @ case.C @ t2)


def test_kinematics_compute_di8_dc_is_sym_t1_outer_t2(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            t1, t2 = _in_dim(T1, case.dim), _in_dim(T2, case.dim)

            dI8dC = case.kinematics.compute_dI8dC(T1, T2)

            case.assert_everywhere(dI8dC, mandel(np.outer(t1, t2), case.dim))


def test_kinematics_compute_d2i8_dc_is_zero(cases: list[Case], subtests):
    for case in cases:
        with subtests.test(dim=case.dim):
            assert not np.any(case.kinematics.compute_d2I8dC())


def test_kinematics_refuses_a_size_no_displacement_has(subtests):
    """Values per node: beams on lines, 2 or 3 on a face, 3 in a volume."""
    for dim, accepted, refused in (
        (1, (1, 2, 3, 6), (4, 5)),
        (2, (2, 3), (1, 4, 6)),
        (3, (3,), (1, 2, 4, 6)),
    ):
        group_elem = _mesh(dim).group_elem
        for dpn in accepted:
            with subtests.test(dim=dim, num_dofs_per_node=dpn):
                Kinematics(group_elem, np.zeros(group_elem.num_nodes * dpn))
        for dpn in refused:
            with subtests.test(dim=dim, num_dofs_per_node=dpn):
                with pytest.raises(AssertionError, match="displacement field"):
                    Kinematics(group_elem, np.zeros(group_elem.num_nodes * dpn))
