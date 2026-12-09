# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from itertools import product
from math import factorial

import pytest
import numpy as np

from easyfea.fem import ElemType, MatrixType, Quadrature

from ._reference import REFERENCE_MEASURES


def _segment(a: int) -> float:
    """∫ x^a over [-1, 1]"""
    return 0.0 if a % 2 else 2 / (a + 1)


def _simplex(*powers: int) -> float:
    """∫ x^a y^b (z^c) over the unit simplex"""
    num = np.prod([factorial(p) for p in powers])
    return num / factorial(sum(powers) + len(powers))


def _assert_exact(points, weights, exact, order: int, dim: int) -> None:
    """The rule integrates every monomial of total degree ≤ `order` exactly."""
    coords = np.asarray(points).reshape(dim, -1)
    for powers in product(range(order + 1), repeat=dim):
        if sum(powers) > order:
            continue
        monomial = np.prod([c**p for c, p in zip(coords, powers)], axis=0)
        assert abs(np.dot(weights, monomial) - exact(*powers)) < 1e-12, powers


def _assert_raises_unknown_n_q(rule) -> None:
    with pytest.raises(NotImplementedError):
        rule(2)


def test_quadrature_weights_sum_to_the_reference_measure(subtests):
    for elem_type in [e for e in ElemType if e != ElemType.POINT]:
        for matrix_type in [MatrixType.RIGI, MatrixType.MASS]:
            with subtests.test(elem_type=str(elem_type), matrix_type=str(matrix_type)):
                quadrature = Quadrature(elem_type, matrix_type)

                measure = REFERENCE_MEASURES[elem_type.topology]

                assert abs(quadrature.weights.sum() - measure) / measure < 1e-14


def test_quadrature_rejects_an_unknown_matrix_type():
    with pytest.raises(NotImplementedError):
        Quadrature(ElemType.TRI3, 1.5)  # type: ignore [arg-type]


def test_quadrature_coord_lies_in_the_closed_reference_element(subtests):
    for elem_type in [e for e in ElemType if e != ElemType.POINT]:
        with subtests.test(elem_type=str(elem_type)):
            coord = Quadrature(elem_type, MatrixType.MASS).coord

            topology = elem_type.topology
            if topology in ["SEG", "QUAD", "HEXA"]:
                assert np.all(np.abs(coord) <= 1)
            elif topology in ["TRI", "TETRA"]:
                assert np.all(coord >= 0) and np.all(coord.sum(1) <= 1)
            else:
                assert np.all(coord[:, :2] >= 0) and np.all(coord[:, :2].sum(1) <= 1)
                assert np.all(np.abs(coord[:, 2]) <= 1)


def test_quadrature_nq_counts_the_points():
    quadrature = Quadrature(ElemType.HEXA27, MatrixType.RIGI)

    assert quadrature.num_quadrature_points == 27 == quadrature.coord.shape[0]


def test_quadrature__triangle_integrates_its_order_exactly(subtests):
    for nq, order in [(1, 1), (3, 2), (6, 3), (7, 4), (12, 5)]:
        with subtests.test(Nq=nq):
            ksis, etas, weights = Quadrature._get_triangle_quadrature(nq)

            _assert_exact(
                [ksis, etas],
                weights,
                _simplex,
                order,
                2,
            )


def test_quadrature__triangle_rejects_an_unknown_nq():
    _assert_raises_unknown_n_q(Quadrature._get_triangle_quadrature)


def test_quadrature__quadrangle_integrates_its_order_exactly(subtests):
    for nq, order in [(4, 3), (9, 5)]:
        with subtests.test(Nq=nq):
            ksis, etas, weights = Quadrature._get_quadrangle_quadrature(nq)

            def exact(a, b):
                return _segment(a) * _segment(b)

            _assert_exact(
                [ksis, etas],
                weights,
                exact,
                order,
                2,
            )


def test_quadrature__quadrangle_rejects_an_unknown_nq():
    _assert_raises_unknown_n_q(Quadrature._get_quadrangle_quadrature)


def test_quadrature__tetrahedron_integrates_its_order_exactly(subtests):
    for nq, order in [(1, 1), (4, 2), (5, 3), (15, 5)]:
        with subtests.test(Nq=nq):
            x, y, z, weights = Quadrature._get_tetrahedron_quadrature(nq)

            _assert_exact(
                [x, y, z],
                weights,
                _simplex,
                order,
                3,
            )


def test_quadrature__tetrahedron_rejects_an_unknown_nq():
    _assert_raises_unknown_n_q(Quadrature._get_tetrahedron_quadrature)


def test_quadrature__hexahedron_integrates_its_order_exactly(subtests):
    for nq, order in [(8, 3), (27, 5)]:
        with subtests.test(Nq=nq):
            x, y, z, weights = Quadrature._get_hexahedron_quadrature(nq)

            def exact(a, b, c):
                return _segment(a) * _segment(b) * _segment(c)

            _assert_exact(
                [x, y, z],
                weights,
                exact,
                order,
                3,
            )


def test_quadrature__hexahedron_rejects_an_unknown_nq():
    _assert_raises_unknown_n_q(Quadrature._get_hexahedron_quadrature)


def test_quadrature__prism_integrates_its_order_exactly(subtests):
    """Triangle in (x, y) times segment in z."""
    for nq, order in [(6, 2), (8, 3), (21, 5)]:
        with subtests.test(Nq=nq):
            x, y, z, weights = Quadrature._get_prism_quadrature(nq)

            def exact(a, b, c):
                return _simplex(a, b) * _segment(c)

            _assert_exact(
                [x, y, z],
                weights,
                exact,
                order,
                3,
            )


def test_quadrature__prism_rejects_an_unknown_nq():
    _assert_raises_unknown_n_q(Quadrature._get_prism_quadrature)


def test_quadrature_create_reduces_beam_shear_to_one_point_less(subtests):
    """SEGn: n - 1 points for the Timoshenko shear term."""
    for elem_type in ElemType.get_list_elem_type(1):
        with subtests.test(elem_type=str(elem_type)):
            coord, weights = Quadrature.create(elem_type, MatrixType.BEAM_SHEAR)

            nn = int(elem_type.name.removeprefix("SEG"))
            assert weights.size == coord.shape[0] == nn - 1


def test_quadrature_create_segments_are_gauss_legendre(subtests):
    for elem_type in ElemType.get_list_elem_type(1):
        for matrix_type in MatrixType.get_types():
            with subtests.test(elem_type=str(elem_type), matrix_type=str(matrix_type)):
                coord, weights = Quadrature.create(elem_type, matrix_type)

                expected = np.polynomial.legendre.leggauss(weights.size)
                assert np.array_equal(coord.ravel(), expected[0])
                assert np.array_equal(weights, expected[1])


def test_quadrature_create_rejects_a_beam_matrix_on_a_non_beam_element(subtests):
    for elem_type in [ElemType.TRI3, ElemType.TRI6, ElemType.QUAD8, ElemType.TETRA4]:
        with subtests.test(elem_type=str(elem_type)):
            with pytest.raises(ValueError):
                Quadrature.create(elem_type, MatrixType.BEAM)


def test_quadrature_create_rejects_a_point():
    with pytest.raises(NotImplementedError):
        Quadrature.create(ElemType.POINT, MatrixType.RIGI)


def test_quadrature_order_takes_the_smallest_exact_rule(subtests):
    for elem_type, order, nq in [
        (ElemType.SEG3, 13, 7),
        (ElemType.TRI6, 6, 12),
        (ElemType.QUAD4, 5, 9),
        (ElemType.TETRA4, 5, 15),
        (ElemType.HEXA8, 5, 27),
        (ElemType.PRISM6, 5, 21),
    ]:
        with subtests.test(elem_type=str(elem_type)):
            quadrature = Quadrature(elem_type, MatrixType.order(order))  # type: ignore [arg-type]

            assert quadrature.num_quadrature_points == nq == quadrature.coord.shape[0]
            measure = REFERENCE_MEASURES[elem_type.topology]
            assert abs(quadrature.weights.sum() - measure) / measure < 1e-12


def test_quadrature__create_num_quadrature_points_rejects_a_point():
    with pytest.raises(NotImplementedError):
        Quadrature._create_num_quadrature_points(ElemType.POINT, 1)


def test_quadrature__get_num_quadrature_points_is_the_smallest_rule_exact_at_the_order(
    subtests,
):
    for topology, order, nq in [
        ("SEG", 5, 3),
        ("SEG", 6, 4),
        ("TRI", 3, 6),
        ("QUAD", 3, 4),
        ("TETRA", 4, 15),
        ("HEXA", 4, 27),
        ("PRISM", 1, 6),
    ]:
        with subtests.test(topology=topology, order=order):
            assert Quadrature._get_num_quadrature_points(topology, order) == nq


def test_quadrature__get_num_quadrature_points_raises_without_a_rule(subtests):
    for topology, order in [("TRI", 7), ("POINT", 1)]:
        with subtests.test(topology=topology):
            with pytest.raises(NotImplementedError, match=topology):
                Quadrature._get_num_quadrature_points(topology, order)
