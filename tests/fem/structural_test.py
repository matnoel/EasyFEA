# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Tests of the element frame and rotation shared by the structural formulations."""

import numpy as np
import pytest

from easyfea import ElemType
from easyfea.fem._group_elem import GroupElemFactory
from easyfea.fem._structural import get_frame, get_rotation


@pytest.fixture
def polyline():
    """Two SEG2 along y then along x, in the xy plane."""
    coord = np.array([[0, 0, 0], [0, 2, 0], [3, 2, 0.0]])
    return GroupElemFactory.create(ElemType.SEG2, np.array([[0, 1], [1, 2]]), coord)


def test_get_frame_is_orthonormal_with_i_along_the_element(polyline):
    frame = get_frame(polyline, (0, 0, 1))
    assert frame.shape == (2, 3, 3)
    for frame_e in frame:
        assert np.allclose(frame_e.T @ frame_e, np.eye(3))
        assert np.isclose(np.linalg.det(frame_e), 1.0)
    assert np.allclose(frame[:, :, 0], [[0, 1, 0], [1, 0, 0]])


def test_get_frame_j_is_the_y_axis_made_orthogonal_to_i(polyline):
    frame = get_frame(polyline, (1, 1, 0))
    assert np.allclose(frame[0, :, 1], [1, 0, 0])
    assert np.allclose(frame[1, :, 1], [0, 1, 0])


def test_get_frame_restricts_to_the_given_elements(polyline):
    frame = get_frame(polyline, (0, 0, 1))
    assert np.allclose(get_frame(polyline, (0, 0, 1), np.array([1])), frame[[1]])


def test_get_rotation_repeats_the_transposed_frame_on_the_diagonal(polyline):
    frame = get_frame(polyline, (0, 0, 1))
    rotation = get_rotation(frame, 2)
    assert rotation.shape == (2, 6, 6)
    for e in range(2):
        for b in range(2):
            block = rotation[e, 3 * b : 3 * b + 3, 3 * b : 3 * b + 3]
            assert np.array_equal(block, frame[e].T)
        assert np.count_nonzero(rotation[e, :3, 3:]) == 0
        assert np.allclose(rotation[e] @ rotation[e].T, np.eye(6))


def test_get_rotation_of_one_frame_has_no_element_axis():
    assert np.array_equal(get_rotation(np.eye(3), 3), np.eye(9))


def test_get_frame_is_nan_for_an_element_parallel_to_the_y_axis(polyline):
    """Pins today's behaviour: cross(i, y) = 0 is normalised by 0, so j and k are NaN (with a warning) while i stays valid."""
    with pytest.warns(RuntimeWarning):
        frame = get_frame(polyline, (0, 1, 0))
    assert np.allclose(frame[0, :, 0], [0, 1, 0])  # element 0 runs along y
    assert np.isnan(frame[0, :, 1:]).all()
    assert np.isfinite(frame[1]).all()  # element 1 runs along x, unaffected
