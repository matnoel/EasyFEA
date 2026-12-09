# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Tests of the geometry map of a group's elements."""

import numpy as np
import pytest

from easyfea import ElemType, MatrixType
from easyfea.fem._group_elem import GroupElemFactory
from easyfea.fem._mapping import _Mapping

RIGI = MatrixType.RIGI


def make_group(elem_type, connect, coord):
    return GroupElemFactory.create(
        elem_type, np.asarray(connect), np.asarray(coord, float)
    )


@pytest.fixture
def rectangle():
    """One 2 × 1 QUAD4."""
    return make_group(
        ElemType.QUAD4, [[0, 1, 2, 3]], [[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0]]
    )


@pytest.fixture
def tilted_triangle():
    """One TRI3 of area √2 / 2 in the plane y = z."""
    return make_group(ElemType.TRI3, [[0, 1, 2]], [[0, 0, 0], [1, 0, 0], [0, 1, 1]])


def test_get_jacobian_is_the_actual_over_reference_measure(rectangle):
    # reference quad: area 4, actual: area 2
    assert np.allclose(_Mapping(rectangle).get_jacobian(RIGI), 0.5)


def test_get_jacobian_of_a_triangle_in_space_uses_its_tangents(tilted_triangle):
    # reference triangle: area 1/2, actual: √2 / 2
    assert np.allclose(_Mapping(tilted_triangle).get_jacobian(RIGI), np.sqrt(2))


def test_get_jacobian_of_a_line_is_half_its_length():
    line = make_group(ElemType.SEG2, [[0, 1]], [[0, 0, 0], [2, 0, 0]])
    assert np.allclose(_Mapping(line).get_jacobian(RIGI), 1.0)


def test_get_inverse_jacobian_matrix_inverts_the_jacobian_matrix(rectangle):
    mapping = _Mapping(rectangle)
    J = np.asarray(mapping.get_jacobian_matrix(RIGI))
    invJ = np.asarray(mapping.get_inverse_jacobian_matrix(RIGI))
    assert np.allclose(J @ invJ, np.eye(2))


def test_get_shape_derivatives_of_a_rectangle_scale_by_its_sides(rectangle):
    dN = np.asarray(_Mapping(rectangle).get_shape_derivatives(RIGI, 1))
    ref = np.asarray(rectangle.get_reference_shape_derivatives(RIGI, 1))
    assert dN.shape == (1, ref.shape[0], 2, 4)
    assert np.allclose(dN[0, :, 0], ref[:, 0] / 1.0)  # dx/dξ = 1
    assert np.allclose(dN[0, :, 1], ref[:, 1] / 0.5)  # dy/dη = 1/2


def test_get_shape_derivatives_sum_to_zero_over_the_nodes(rectangle):
    dN = np.asarray(_Mapping(rectangle).get_shape_derivatives(RIGI, 1))
    assert np.allclose(dN.sum(-1), 0)
    d2N = np.asarray(_Mapping(rectangle).get_shape_derivatives(RIGI, 2))
    assert np.allclose(d2N.sum(-1), 0)


def test_get_normals_are_unit_and_perpendicular_to_the_face(tilted_triangle):
    normals = np.asarray(_Mapping(tilted_triangle).get_normals(RIGI))
    assert np.allclose(normals[0, 0], [0, -1, 1] / np.sqrt(2))
    raw = np.asarray(_Mapping(tilted_triangle).get_normals(RIGI, normalize=False))
    assert np.isclose(
        np.linalg.norm(raw[0, 0]), np.sqrt(2)
    )  # the unnormalised cross product


def test_get_normals_of_a_line_turn_it_a_quarter_in_the_plane():
    line = make_group(ElemType.SEG2, [[0, 1]], [[0, 0, 0], [2, 0, 0]])
    assert np.allclose(_Mapping(line).get_normals(RIGI)[0, 0], [0, 1, 0])


def test_get_normals_refuses_a_volume(unit_box):
    group = unit_box(ElemType.TETRA4).group_elem
    with pytest.raises(AssertionError):
        _Mapping(group).get_normals(RIGI)


def test_get_frame_is_the_identity_for_a_volume(unit_box):
    group = unit_box(ElemType.HEXA8).group_elem
    frame = _Mapping(group).get_frame()
    assert np.allclose(frame, np.eye(3))
    assert frame.shape == (group.num_elements, 3, 3)


def test_get_frame_of_a_tilted_face_is_orthonormal_with_i_along_the_first_edge(
    tilted_triangle,
):
    frame = _Mapping(tilted_triangle).get_frame()[0]
    assert np.allclose(frame.T @ frame, np.eye(3))
    assert np.allclose(frame[:, 0], [1, 0, 0])
    assert np.allclose(frame[:, 2], [0, -1, 1] / np.sqrt(2))


def test_get_physical_coordinates_maps_the_reference_points(rectangle):
    x = np.asarray(_Mapping(rectangle).get_physical_coordinates(RIGI))
    assert x[..., 0].min() > 0 and x[..., 0].max() < 2
    assert x[..., 1].min() > 0 and x[..., 1].max() < 1
    assert np.allclose(x.mean(1), [[1, 0.5, 0]])


def test_get_physical_coordinates_follows_a_displacement(rectangle):
    mapping = _Mapping(rectangle)
    u = np.zeros((rectangle.num_nodes, 3))
    u[:, 0] = 1.0
    moved = np.asarray(mapping.get_physical_coordinates(RIGI, displacement_matrix=u))
    assert np.allclose(
        moved - np.asarray(mapping.get_physical_coordinates(RIGI)), [1, 0, 0]
    )


def test_get_physical_coordinates_rejects_a_wrong_displacement_shape(rectangle):
    with pytest.raises(AssertionError):
        _Mapping(rectangle).get_physical_coordinates(
            RIGI, displacement_matrix=np.zeros((2, 3))
        )


def test_get_physical_nodes_maps_the_reference_centre_to_the_centroid(rectangle):
    x = _Mapping(rectangle).get_physical_nodes(np.zeros((1, 2)), np.array([0]))
    assert np.allclose(x, [[1, 0.5, 0]])


def test_get_xi_inverts_the_map_on_an_affine_element(rectangle):
    xi = _Mapping(rectangle).get_xi(
        np.array([[0, 0, 0], [1, 0.5, 0]]), np.array([0, 0])
    )
    assert np.allclose(xi, [[-1, -1], [0, 0]])


def test_get_xi_leaves_the_reference_element_for_an_outside_point(rectangle):
    xi = _Mapping(rectangle).get_xi(np.array([[5, 5, 0.0]]), np.array([0]))
    assert np.allclose(xi, [[4, 9]])


def test_get_xi_of_a_distorted_quad_finds_the_nodes():
    coord = [[0, 0, 0], [2, 0, 0], [2.5, 1, 0], [0, 1.5, 0]]
    group = make_group(ElemType.QUAD4, [[0, 1, 2, 3]], coord)
    xi = _Mapping(group).get_xi(np.asarray(coord, float), np.zeros(4, dtype=int))
    assert np.allclose(xi, group.get_local_coords(), atol=1e-8)


def test_get_xi_of_no_node_is_empty(rectangle):
    xi = _Mapping(rectangle).get_xi(np.zeros((0, 3)), np.zeros(0, dtype=int))
    assert xi.shape == (0, 2)
