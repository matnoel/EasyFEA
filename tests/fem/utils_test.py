# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pytest

from easyfea.fem import ElemType, MatrixType


def test_elem_type_prints_its_name():
    assert str(ElemType.HEXA27) == "HEXA27"
    assert ElemType("TRI3") is ElemType.TRI3


def test_elem_type_topology_drops_the_node_count(subtests):
    for elem_type, topology in [
        (ElemType.POINT, "POINT"),
        (ElemType.SEG5, "SEG"),
        (ElemType.TRI15, "TRI"),
        (ElemType.QUAD9, "QUAD"),
        (ElemType.TETRA10, "TETRA"),
        (ElemType.HEXA27, "HEXA"),
        (ElemType.PRISM18, "PRISM"),
    ]:
        with subtests.test(elem_type=str(elem_type)):
            assert elem_type.topology == topology


def test_elem_type_get_1d_lists_the_segments():
    assert {e.topology for e in ElemType.get_list_elem_type(1)} == {"SEG"}


def test_elem_type_get_2d_lists_the_triangles_and_quadrangles():
    assert {e.topology for e in ElemType.get_list_elem_type(2)} == {"TRI", "QUAD"}


def test_elem_type_get_3d_lists_the_volumes():
    assert {e.topology for e in ElemType.get_list_elem_type(3)} == {
        "TETRA",
        "HEXA",
        "PRISM",
    }


def test_elem_type_get_1d_2d_3d_and_point_cover_every_type_once():
    listed = (
        [ElemType.POINT]
        + ElemType.get_list_elem_type(1)
        + ElemType.get_list_elem_type(2)
        + ElemType.get_list_elem_type(3)
    )

    assert sorted(listed) == sorted(ElemType)


def test_matrix_type_prints_its_name():
    assert str(MatrixType.BEAM_SHEAR) == "BEAM_SHEAR"


def test_matrix_type_get_types_lists_every_type():
    assert MatrixType.get_types() == list(MatrixType)


def test_matrix_type_order_is_explicit_whatever_the_element():
    order = MatrixType.order(5)

    assert order._get_order(1, "TRI") == order._get_order(2, "HEXA") == 5


def test_matrix_type__get_order_is_the_degree_of_the_integrand(subtests):
    for matrix_type, order, topology, expected in [
        (MatrixType.MASS, 2, "TRI", 4),
        (MatrixType.MASS, 1, "QUAD", 2),
        (MatrixType.RIGI, 2, "TRI", 2),
        (MatrixType.RIGI, 2, "TETRA", 2),
        (MatrixType.RIGI, 2, "SEG", 2),
        (MatrixType.RIGI, 2, "QUAD", 4),
        (MatrixType.RIGI, 1, "HEXA", 2),
        (MatrixType.RIGI, 1, "PRISM", 2),
        (MatrixType.BEAM, 2, "SEG", 6),
        (MatrixType.BEAM_SHEAR, 2, "SEG", 2),
    ]:
        with subtests.test(f"{matrix_type} P{order} on {topology}"):
            assert matrix_type._get_order(order, topology) == expected


def test_matrix_type__get_order_of_a_beam_type_needs_a_segment(subtests):
    for matrix_type in (MatrixType.BEAM, MatrixType.BEAM_SHEAR):
        with subtests.test(str(matrix_type)):
            with pytest.raises(ValueError, match="segments"):
                matrix_type._get_order(1, "TRI")
