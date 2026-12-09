# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Tests of the reference element of each element type."""

import pickle

import numpy as np
import pytest

from easyfea import ElemType, MatrixType
from easyfea.fem._group_elem import GroupElemFactory
from easyfea.fem._reference_element import _ReferenceElement


def reference(elem_type: ElemType) -> _ReferenceElement:
    return GroupElemFactory._get_reference_element(elem_type)


@pytest.mark.parametrize("elem_type", list(ElemType))
def test_reference_element_describes_its_element_type(elem_type):
    ref = reference(elem_type)
    assert ref.elem_type == elem_type
    assert ref.topology == elem_type.name.rstrip("0123456789")
    if ref.dim > 0:
        assert ref.get_local_coords().shape == (ref.num_nodes_per_element, ref.dim)


@pytest.mark.parametrize("elem_type", list(ElemType))
def test_reference_element_is_one_instance_per_type_and_pickles_to_it(elem_type):
    ref = reference(elem_type)
    assert reference(elem_type) is ref
    assert pickle.loads(pickle.dumps(ref)) is ref


def test_reference_element_counts_its_vertices():
    counts = {
        ElemType.SEG2: 2,
        ElemType.TRI3: 3,
        ElemType.QUAD4: 4,
        ElemType.TETRA4: 4,
        ElemType.HEXA8: 8,
        ElemType.PRISM6: 6,
    }
    for elem_type, expected in counts.items():
        assert reference(elem_type).num_vertices == expected


@pytest.mark.parametrize("elem_type", [ElemType.TRI6, ElemType.QUAD9, ElemType.TETRA10])
def test_shape_functions_are_one_on_their_node_and_a_partition_of_unity(elem_type):
    ref = reference(elem_type)
    N = ref._eval_functions(ref._get_shape_functions(), ref.get_local_coords())[:, 0]
    assert np.allclose(N, np.eye(ref.num_nodes_per_element), atol=1e-10)
    N_q = ref.get_shape_functions(MatrixType.RIGI)
    assert np.allclose(N_q.sum(-1), 1)


@pytest.mark.parametrize("elem_type", [ElemType.TRI3, ElemType.QUAD4, ElemType.HEXA8])
def test_shape_derivatives_sum_to_zero_over_the_nodes(elem_type):
    ref = reference(elem_type)
    dN = ref.get_reference_shape_derivatives(MatrixType.RIGI, 1)
    assert dN.shape[1] == ref.dim and np.allclose(dN.sum(-1), 0)


def test_quadrature_weights_sum_to_the_reference_measure():
    for elem_type, measure in (
        (ElemType.SEG2, 2),
        (ElemType.TRI3, 0.5),
        (ElemType.QUAD4, 4),
        (ElemType.TETRA4, 1 / 6),
        (ElemType.HEXA8, 8),
    ):
        ref = reference(elem_type)
        for matrix_type in (MatrixType.RIGI, MatrixType.MASS):
            assert np.isclose(ref.get_quadrature_weights(matrix_type).sum(), measure)


def test_get_ref_distance_is_positive_inside_zero_on_a_side_negative_outside():
    tri = reference(ElemType.TRI3)
    xi = np.array([[0.2, 0.2], [0.5, 0.5], [1.0, 1.0], [np.nan, 0.0]])
    distance = tri.get_ref_distance(xi)
    assert distance[0] > 0 and distance[1] == 0 and distance[2] < 0
    assert np.isnan(distance[3])


def test_get_ref_distance_of_a_hexa_and_a_prism():
    hexa = reference(ElemType.HEXA8).get_ref_distance(
        np.array([[0, 0, 0], [1, 1, 2.0]])
    )
    assert np.allclose(hexa, [1, -1])
    prism = reference(ElemType.PRISM6).get_ref_distance(
        np.array([[0.2, 0.2, 0.0], [0.2, 0.2, 2.0]])
    )
    assert prism[0] > 0 and prism[1] < 0


def test_get_ref_distance_of_a_point_is_zero():
    assert np.array_equal(
        reference(ElemType.POINT).get_ref_distance(np.zeros((2, 0))), [0, 0]
    )


def test_edges_and_faces_index_the_element_vertices():
    quad = reference(ElemType.QUAD4)
    assert np.array_equal(quad.edges, [[0, 1], [1, 2], [2, 3], [3, 0]])
    assert np.array_equal(quad.faces, [0, 1, 2, 3])
    assert quad.segments.shape == (4, 2)
