# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np

from easyfea.fem import ElemType, operators

from tests._numerics import H3, affine, element_dot, mandel, rel_error
from .._reference import MEASURES, MeshOf
from ._reference import assert_restricts

TYPES = [ElemType.TRI3, ElemType.TETRA4]


def test_v_of_a_constant_sums_to_its_integral(mesh_of: MeshOf, subtests):
    for elem_type in TYPES:
        for dpn in [1, 2]:
            with subtests.test(elem_type=str(elem_type), num_dofs_per_node=dpn):
                group_elem = mesh_of(elem_type).group_elem

                values_e = operators.linear.v(group_elem, 3.0, dpn)

                assert values_e.shape == (
                    group_elem.num_elements,
                    group_elem.num_nodes_per_element * dpn,
                )
                expected = 3.0 * MEASURES[group_elem.dim] * dpn
                assert rel_error(values_e.sum(), expected) < 1e-12


def test_v_per_element_and_restricted(mesh_of: MeshOf, subtests):
    for elem_type in TYPES:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = mesh_of(elem_type).group_elem
            f_e = np.arange(group_elem.num_elements, dtype=float)
            elements = np.arange(0, group_elem.num_elements, 2)

            values_e = operators.linear.v(group_elem, f_e, elements=elements)

            element_volumes = group_elem.integrate_over_elements()
            expected = f_e[elements] * element_volumes[elements]
            assert rel_error(values_e.sum(1)[elements], expected) < 1e-12
            assert not np.any(np.delete(values_e, elements, axis=0))


def test_internal_force_of_a_constant_stress_does_its_virtual_work(
    mesh_of: MeshOf, subtests
):
    """δu = H x: F · δu = volume · σ : sym(H)."""
    for elem_type in TYPES:
        with subtests.test(elem_type=str(elem_type)):
            mesh = mesh_of(elem_type)
            group_elem = mesh.group_elem
            dim = group_elem.dim
            H = H3[:dim, :dim]
            sigma = np.array([1.0, -2.0, 0.5, 0.3, -0.7, 1.1])[: 3 if dim == 2 else 6]
            du = affine(mesh.coord, H)

            F_e = operators.linear.internal_force(group_elem, sigma)

            work = element_dot(group_elem, F_e, du)
            expected = MEASURES[dim] * sigma @ mandel(H)
            assert rel_error(work, expected) < 1e-10


def test_internal_force_restricted_to_elements(mesh_of: MeshOf, subtests):
    for elem_type in TYPES:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = mesh_of(elem_type).group_elem
            sigma = np.ones(3 if group_elem.dim == 2 else 6)

            assert_restricts(
                lambda e: operators.linear.internal_force(group_elem, sigma, e),
                np.array([0]),
            )
