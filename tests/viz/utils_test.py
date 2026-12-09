# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Helpers shared by the viewers."""

import numpy as np
import pytest

from easyfea.fem import ElemType
from easyfea.geoms import Point
from easyfea.viz import _utils

from tests._builders import grid_mesh


def test_movie_fps_defaults_to_10_for_a_gif_and_24_otherwise(subtests):
    for filename, fps in [("a.gif", 10), ("a.mp4", 24)]:
        with subtests.test(filename=filename):
            assert _utils._movie_fps(filename, None) == fps
    assert _utils._movie_fps("a.gif", 5) == 5


def test_flatten_geoms_unpacks_lists():
    a, b, c = Point(0, 0), Point(1, 0), Point(2, 0)
    assert _utils._flatten_geoms((a, [b, c])) == [a, b, c]


def test_check_kwargs_rejects_a_backend_spelling():
    _utils._check_kwargs({"x": 1}, {"color": ("c",)})
    with pytest.raises(ValueError, match="'c' is set through 'color'"):
        _utils._check_kwargs({"c": 1}, {"color": ("c",)})


def test_union_bounds_holds_both_boxes():
    coord = np.array([[0.0, 0, 0], [1, 2, 3]])
    box = _utils._union_bounds(None, coord)
    assert box.tolist() == [[0, 0, 0], [1, 2, 3]]
    assert _utils._union_bounds(box, np.array([[-1.0, 1, 1]])).tolist() == [
        [-1, 0, 0],
        [1, 2, 3],
    ]


def test_view_box_pads_a_2d_box_with_z_zero():
    assert _utils._view_box((0, 1, 2, 3)).tolist() == [[0, 1], [2, 3], [0, 0]]
    assert _utils._view_box((0, 1, 2, 3, 4, 5)).shape == (3, 2)
    with pytest.raises(ValueError):
        _utils._view_box((0, 1, 2))


def test_quadrature_points_averaged_means_an_ne_nq_array():
    mesh = grid_mesh(ElemType.QUAD4)
    result = np.arange(mesh.num_elements * 4.0).reshape(-1, 4)
    assert np.allclose(_utils._quadrature_points_averaged(mesh, result), result.mean(1))


def test_quadrature_points_averaged_keeps_other_results():
    mesh = grid_mesh(ElemType.QUAD4)
    assert _utils._quadrature_points_averaged(mesh, "ux") == "ux"
    assert _utils._quadrature_points_averaged(mesh, None) is None


def test_quadrature_points_averaged_flattens_a_dict_by_group():
    mesh = grid_mesh(ElemType.QUAD4)
    group_elem = mesh.group_elem
    out = _utils._quadrature_points_averaged(mesh, {group_elem: 2.0})
    assert out.shape == (mesh.num_elements,) and np.all(out == 2.0)
    with pytest.raises(KeyError):
        _utils._quadrature_points_averaged(mesh, {})
