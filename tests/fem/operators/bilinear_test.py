# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Energies of affine fields are exact: uᵀ K u = measure · (closed-form energy density)."""

import functools

import numpy as np

from easyfea.fem import ElemType, operators
from easyfea.geoms import Domain

from tests._numerics import (
    G3,
    affine,
    isotropic_stiffness,
    mandel,
    quadratic_form,
    rel_error,
)
from .._reference import MEASURES, MeshOf
from ._reference import assembled, assert_restricts, p2_faces

Bilinear = operators.bilinear

TYPES = [ElemType.TRI3, ElemType.TETRA4]


# ----------------------------------------------------------------------------
# continuum
# ----------------------------------------------------------------------------


def test_grad_u_grad_v_energy_of_an_affine_field(mesh_of: MeshOf, subtests):
    """f = a·x: fᵀ K f = coef · |a|² · measure, and constants are in the kernel."""
    for elem_type in TYPES:
        with subtests.test(elem_type=str(elem_type)):
            mesh = mesh_of(elem_type)
            group_elem = mesh.group_elem
            a = np.array([1.0, -2.0, 0.5])[: group_elem.dim]

            K_e = Bilinear.grad_u_grad_v(group_elem, 3.0)

            f = affine(mesh.coord, a)
            expected = 3.0 * a @ a * MEASURES[group_elem.dim]
            assert rel_error(quadratic_form(group_elem, K_e, f), expected) < 1e-10
            assert np.abs(K_e.sum(-1)).max() < 1e-10 * np.abs(K_e).max()


def test_grad_u_grad_v_restricted_to_elements(mesh_of: MeshOf, subtests):
    for elem_type in TYPES:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = mesh_of(elem_type).group_elem
            elements = np.array([0, group_elem.num_elements - 1])

            assert_restricts(
                lambda e: Bilinear.grad_u_grad_v(group_elem, elements=e), elements
            )


def test_uv_mass_sums_to_ndpn_times_the_measure(mesh_of: MeshOf, subtests):
    for elem_type in TYPES:
        for dpn in [1, 3]:
            with subtests.test(elem_type=str(elem_type), num_dofs_per_node=dpn):
                group_elem = mesh_of(elem_type).group_elem

                M_e = Bilinear.uv(group_elem, 2.0, dpn)

                assert M_e.shape[-1] == group_elem.num_nodes_per_element * dpn
                expected = 2.0 * dpn * MEASURES[group_elem.dim]
                assert rel_error(M_e.sum(), expected) < 1e-12


def test_uv_per_element_coefficient_and_restriction(mesh_of: MeshOf, subtests):
    for elem_type in TYPES:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = mesh_of(elem_type).group_elem
            coef_e = np.arange(group_elem.num_elements, dtype=float)
            elements = np.arange(0, group_elem.num_elements, 3)

            M_e = Bilinear.uv(group_elem, coef_e, elements=elements)

            element_volumes = group_elem.integrate_over_elements()
            expected = coef_e[elements] * element_volumes[elements]
            assert rel_error(M_e.sum((1, 2))[elements], expected) < 1e-12
            assert not np.any(np.delete(M_e, elements, axis=0))


def test_uv_and_grad_u_grad_v_ndpn_repeats_the_scalar_block(mesh_of: MeshOf, subtests):
    """dpn = 3: the scalar block on each component, zero between components."""
    group_elem = mesh_of(ElemType.TETRA4).group_elem
    for operator in [Bilinear.uv, Bilinear.grad_u_grad_v]:
        with subtests.test(operator=operator.__name__):
            scalar = operator(group_elem)
            vector = operator(group_elem, num_dofs_per_node=3)
            for c in range(3):
                for d in range(3):
                    expected = scalar if c == d else np.zeros_like(scalar)
                    assert np.array_equal(vector[:, c::3, d::3], expected)


def test_uv_mass_of_an_affine_field_on_quadratic_elements(mesh_of: MeshOf, subtests):
    """f = x − 2y + z/2: fᵀ M f = ∫ f² dΩ."""
    for elem_type in [ElemType.TETRA10, ElemType.HEXA27, ElemType.PRISM18]:
        with subtests.test(elem_type=str(elem_type)):
            mesh = mesh_of(elem_type)
            group_elem = mesh.group_elem
            f = affine(mesh.coord, [1.0, -2.0, 0.5])

            M_e = Bilinear.uv(group_elem)

            expected = group_elem.integrate_over_elements(
                lambda x, y, z: (x - 2 * y + 0.5 * z) ** 2
            ).sum()
            assert rel_error(quadratic_form(group_elem, M_e, f), expected) < 1e-12


def test_linearized_elasticity_energy_of_an_affine_displacement(
    mesh_of: MeshOf, subtests
):
    """u = G x: uᵀ K u = measure · ε : C : ε."""
    for elem_type in TYPES:
        with subtests.test(elem_type=str(elem_type)):
            mesh = mesh_of(elem_type)
            group_elem = mesh.group_elem
            dim = group_elem.dim
            G = G3[:dim, :dim]
            C = isotropic_stiffness(dim)
            u = affine(mesh.coord, G)

            K_e = Bilinear.linearized_elasticity(group_elem, C)

            eps = mandel(G)
            energy = quadratic_form(group_elem, K_e, u)
            assert rel_error(energy, MEASURES[dim] * eps @ C @ eps) < 1e-10


def test_linearized_elasticity_restricted_to_elements(mesh_of: MeshOf, subtests):
    for elem_type in TYPES:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = mesh_of(elem_type).group_elem
            C = isotropic_stiffness(group_elem.dim)

            assert_restricts(
                lambda e: Bilinear.linearized_elasticity(group_elem, C, e),
                np.array([0]),
            )


def test_mass_along_normal_weighs_only_the_normal_component():
    """A flat face in the xy plane: u = e_z carries the area, u = e_x nothing."""
    contour = Domain((0, 0), (2, 1), 0.5)
    mesh = contour.create_mesh_2d([], ElemType.TRI3, is_organised=True)
    group_elem = mesh.group_elem
    ez = np.tile([0.0, 0, 1], mesh.num_nodes)
    ex = np.tile([1.0, 0, 0], mesh.num_nodes)

    K_e = Bilinear.mass_along_normal(group_elem, 3.0)

    assert rel_error(quadratic_form(group_elem, K_e, ez), 3.0 * 2.0) < 1e-12
    assert quadratic_form(group_elem, K_e, ex) == 0
    assert_restricts(
        lambda e: Bilinear.mass_along_normal(group_elem, 3.0, e), np.array([0])
    )


def test_uv_and_mass_along_normal_with_p2_u_on_tri3_are_the_straight_tri6(subtests):
    group_elem, iso_elem, dofs = p2_faces()
    size = iso_elem.num_nodes * 3

    for name, operator in [
        ("UV", functools.partial(Bilinear.uv, coef=3.0, num_dofs_per_node=3)),
        ("MassAlongNormal", functools.partial(Bilinear.mass_along_normal, coef=3.0)),
    ]:
        with subtests.test(name):
            K = assembled(group_elem, operator(group_elem), size)
            K_iso = assembled(iso_elem, operator(iso_elem), size)[dofs][:, dofs]
            assert rel_error(K, K_iso) < 1e-12


def test_grad_u_a_grad_v_energy_of_an_affine_field(mesh_of: MeshOf, subtests):
    """f = a·x: fᵀ K f = coef · aᵀ A a · measure."""
    A3 = np.array([[2.0, 0.5, 0.1], [0.5, 1.0, 0.2], [0.1, 0.2, 3.0]])
    for elem_type in TYPES:
        with subtests.test(elem_type=str(elem_type)):
            mesh = mesh_of(elem_type)
            group_elem = mesh.group_elem
            dim = group_elem.dim
            a = np.array([1.0, -2.0, 0.5])[:dim]
            A = A3[:dim, :dim]

            K_e = Bilinear.grad_u_a_grad_v(group_elem, A, 2.0)

            f = affine(mesh.coord, a)
            expected = 2.0 * a @ A @ a * MEASURES[dim]
            assert rel_error(quadratic_form(group_elem, K_e, f), expected) < 1e-10
