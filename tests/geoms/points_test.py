# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from easyfea.geoms import Point, Points, Line, CircleArc


def _square(r: float = 0.0, corner: int = 2) -> Points:
    corners: list = [(0, 0), (2, 0), (2, 2), (0, 2)]
    x, y = corners[corner]
    corners[corner] = Point(x, y, r=r)
    return Points(corners, mesh_size=0.2)


def test_points_takes_points_or_coordinates():
    points = Points([Point(1, 2), (3, 4), [5, 6, 7]], mesh_size=0.5, is_open=True)

    assert np.array_equal(points.coord, [(1, 2, 0), (3, 4, 0), (5, 6, 7)])
    assert points.is_open
    assert points.mesh_size == 0.5


def test_points_rejects_a_non_iterable():
    with pytest.raises(AssertionError):
        Points(Point())  # type: ignore [arg-type]


def test_points_pt1_is_the_first_point():
    assert _square().pt1.check((0, 0))


def test_points_pt2_is_the_last_point():
    assert _square().pt2.check((0, 2))


def test_points_get_contour_of_sharp_corners_is_lines():
    contour = _square().get_contour()

    assert [type(geom) for geom in contour.geoms] == [Line] * 4
    assert contour.length == pytest.approx(8)


@pytest.mark.parametrize("corner", [0, 2, 3], ids=["first", "inner", "last"])
def test_points_get_contour_rounds_a_corner_with_its_radius(corner: int):
    contour = _square(r=0.5, corner=corner).get_contour()

    assert sum(isinstance(geom, CircleArc) for geom in contour.geoms) == 1
    assert contour.length == pytest.approx(8 - 2 * 0.5 + np.pi / 4)


@pytest.mark.parametrize(
    "r, enclosed", [(1, [True, True, False]), (-1, [True, False, False])]
)
def test_points_get_contour_rounds_outward_or_inward_with_the_radius_sign(
    r: float, enclosed
):
    """r > 0 rounds the corner (center inside), r < 0 cuts it with an arc centered on the corner."""

    contour = _square(r=r).get_contour()

    probes = [(1.2, 1.2), (1.5, 1.5), (1.9, 1.9)]
    assert contour.encloses(probes).tolist() == enclosed


def test_points_get_contour_is_a_named_copy():
    points = _square(r=0.5)
    contour = points.get_contour()
    contour.translate(10)

    assert contour.name == points.name + "_contour"
    assert points.pt1.check((0, 0))


def test_points_length_follows_the_open_polyline():
    assert _square().length == pytest.approx(6)
