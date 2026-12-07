# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Energies of affine fields are exact: uᵀ K u = measure · (closed-form energy density)."""

import functools

import numpy as np

from EasyFEA.FEM import ElemType, Operators
from EasyFEA.geoms import Domain

from _numerics import G3, affine, isotropic_stiffness, mandel, quadratic_form, rel_error
from .._reference import MEASURES, MeshOf
from ._reference import assembled, assert_restricts, p2_faces

Bilinear = Operators.Bilinear

TYPES = [ElemType.TRI3, ElemType.TETRA4]


# ----------------------------------------------------------------------------
# continuum
# ----------------------------------------------------------------------------


def test_GradUGradV_energy_of_an_affine_field(mesh_of: MeshOf, subtests):
    """f = a·x: fᵀ K f = coef · |a|² · measure, and constants are in the kernel."""
    for elemType in TYPES:
        with subtests.test(elemType=str(elemType)):
            mesh = mesh_of(elemType)
            groupElem = mesh.groupElem
            a = np.array([1.0, -2.0, 0.5])[: groupElem.dim]

            K_e = Bilinear.GradUGradV(groupElem, 3.0)

            f = affine(mesh.coord, a)
            expected = 3.0 * a @ a * MEASURES[groupElem.dim]
            assert rel_error(quadratic_form(groupElem, K_e, f), expected) < 1e-10
            assert np.abs(K_e.sum(-1)).max() < 1e-10 * np.abs(K_e).max()


def test_GradUGradV_restricted_to_elements(mesh_of: MeshOf, subtests):
    for elemType in TYPES:
        with subtests.test(elemType=str(elemType)):
            groupElem = mesh_of(elemType).groupElem
            elements = np.array([0, groupElem.Ne - 1])

            assert_restricts(
                lambda e: Bilinear.GradUGradV(groupElem, elements=e), elements
            )


def test_UV_mass_sums_to_dof_n_times_the_measure(mesh_of: MeshOf, subtests):
    for elemType in TYPES:
        for dof_n in [1, 3]:
            with subtests.test(elemType=str(elemType), dof_n=dof_n):
                groupElem = mesh_of(elemType).groupElem

                M_e = Bilinear.UV(groupElem, 2.0, dof_n)

                assert M_e.shape[-1] == groupElem.nPe * dof_n
                expected = 2.0 * dof_n * MEASURES[groupElem.dim]
                assert rel_error(M_e.sum(), expected) < 1e-12


def test_UV_per_element_coefficient_and_restriction(mesh_of: MeshOf, subtests):
    for elemType in TYPES:
        with subtests.test(elemType=str(elemType)):
            groupElem = mesh_of(elemType).groupElem
            coef_e = np.arange(groupElem.Ne, dtype=float)
            elements = np.arange(0, groupElem.Ne, 3)

            M_e = Bilinear.UV(groupElem, coef_e, elements=elements)

            volume_e = groupElem.Integrate_e()
            expected = coef_e[elements] * volume_e[elements]
            assert rel_error(M_e.sum((1, 2))[elements], expected) < 1e-12
            assert not np.any(np.delete(M_e, elements, axis=0))


def test_UV_and_GradUGradV_dof_n_repeats_the_scalar_block(mesh_of: MeshOf, subtests):
    """dof_n = 3: the scalar block on each component, zero between components."""
    groupElem = mesh_of(ElemType.TETRA4).groupElem
    for operator in [Bilinear.UV, Bilinear.GradUGradV]:
        with subtests.test(operator=operator.__name__):
            scalar = operator(groupElem)
            vector = operator(groupElem, dof_n=3)
            for c in range(3):
                for d in range(3):
                    expected = scalar if c == d else np.zeros_like(scalar)
                    assert np.array_equal(vector[:, c::3, d::3], expected)


def test_UV_mass_of_an_affine_field_on_quadratic_elements(mesh_of: MeshOf, subtests):
    """f = x − 2y + z/2: fᵀ M f = ∫ f² dΩ."""
    for elemType in [ElemType.TETRA10, ElemType.HEXA27, ElemType.PRISM18]:
        with subtests.test(elemType=str(elemType)):
            mesh = mesh_of(elemType)
            groupElem = mesh.groupElem
            f = affine(mesh.coord, [1.0, -2.0, 0.5])

            M_e = Bilinear.UV(groupElem)

            expected = groupElem.Integrate_e(
                lambda x, y, z: (x - 2 * y + 0.5 * z) ** 2
            ).sum()
            assert rel_error(quadratic_form(groupElem, M_e, f), expected) < 1e-12


def test_LinearizedElasticity_energy_of_an_affine_displacement(
    mesh_of: MeshOf, subtests
):
    """u = G x: uᵀ K u = measure · ε : C : ε."""
    for elemType in TYPES:
        with subtests.test(elemType=str(elemType)):
            mesh = mesh_of(elemType)
            groupElem = mesh.groupElem
            dim = groupElem.dim
            G = G3[:dim, :dim]
            C = isotropic_stiffness(dim)
            u = affine(mesh.coord, G)

            K_e = Bilinear.LinearizedElasticity(groupElem, C)

            eps = mandel(G)
            energy = quadratic_form(groupElem, K_e, u)
            assert rel_error(energy, MEASURES[dim] * eps @ C @ eps) < 1e-10


def test_LinearizedElasticity_restricted_to_elements(mesh_of: MeshOf, subtests):
    for elemType in TYPES:
        with subtests.test(elemType=str(elemType)):
            groupElem = mesh_of(elemType).groupElem
            C = isotropic_stiffness(groupElem.dim)

            assert_restricts(
                lambda e: Bilinear.LinearizedElasticity(groupElem, C, e), np.array([0])
            )


def test_MassAlongNormal_weighs_only_the_normal_component():
    """A flat face in the xy plane: u = e_z carries the area, u = e_x nothing."""
    contour = Domain((0, 0), (2, 1), 0.5)
    mesh = contour.mesh_2d([], ElemType.TRI3, is_organised=True)
    groupElem = mesh.groupElem
    ez = np.tile([0.0, 0, 1], mesh.Nn)
    ex = np.tile([1.0, 0, 0], mesh.Nn)

    K_e = Bilinear.MassAlongNormal(groupElem, 3.0)

    assert rel_error(quadratic_form(groupElem, K_e, ez), 3.0 * 2.0) < 1e-12
    assert quadratic_form(groupElem, K_e, ex) == 0
    assert_restricts(
        lambda e: Bilinear.MassAlongNormal(groupElem, 3.0, e), np.array([0])
    )


def test_UV_and_MassAlongNormal_with_P2_u_on_TRI3_are_the_straight_TRI6(subtests):
    groupElem, isoElem, dofs = p2_faces()
    size = isoElem.Nn * 3

    for name, operator in [
        ("UV", functools.partial(Bilinear.UV, coef=3.0, dof_n=3)),
        ("MassAlongNormal", functools.partial(Bilinear.MassAlongNormal, coef=3.0)),
    ]:
        with subtests.test(name):
            K = assembled(groupElem, operator(groupElem), size)
            K_iso = assembled(isoElem, operator(isoElem), size)[dofs][:, dofs]
            assert rel_error(K, K_iso) < 1e-12


def test_GradU_A_GradV_energy_of_an_affine_field(mesh_of: MeshOf, subtests):
    """f = a·x: fᵀ K f = coef · aᵀ A a · measure."""
    A3 = np.array([[2.0, 0.5, 0.1], [0.5, 1.0, 0.2], [0.1, 0.2, 3.0]])
    for elemType in TYPES:
        with subtests.test(elemType=str(elemType)):
            mesh = mesh_of(elemType)
            groupElem = mesh.groupElem
            dim = groupElem.dim
            a = np.array([1.0, -2.0, 0.5])[:dim]
            A = A3[:dim, :dim]

            K_e = Bilinear.GradU_A_GradV(groupElem, A, 2.0)

            f = affine(mesh.coord, a)
            expected = 2.0 * a @ A @ a * MEASURES[dim]
            assert rel_error(quadratic_form(groupElem, K_e, f), expected) < 1e-10
