# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module containing the Points class."""

from collections.abc import Iterable
import numpy as np

from ._utils import Point, as_point, fillet
from ._geom import _Geom
from ._line import Line
from ._circle import CircleArc

from typing import Collection
from ..utilities import _types


class Points(_Geom):
    """Points class."""

    __NInstance = 0

    @staticmethod
    def _init_ninstance():
        Points.__NInstance = 0

    def __init__(
        self,
        points: Collection[Point.PointALike],
        mesh_size: _types.Number = 0.0,
        is_filled: bool = False,
        is_open: bool = False,
    ):
        """Creates points (list of point).\n
        Can be used to construct a closed surface or a spline.

        Parameters
        ----------
        points : Collection[Point | _types.Coords]
            list of points
        mesh_size : _types.Number, optional
            mesh size that will be used to create the mesh >= 0, by default 0.0
        is_filled : bool, optional
            the enclosed region is filled (solid inclusion), by default False
        is_open : bool, optional
            the spline formed by the points list can be opened (openCrack), by default False
        """

        assert isinstance(points, Iterable), "points must be Iterable."

        list_point: list[Point] = [as_point(point) for point in points]

        Points.__NInstance += 1
        name = f"Points{Points.__NInstance}"
        super().__init__(list_point, mesh_size, name, is_filled, is_open)

    # the points are exposed as views on `points`, so they cannot desync from it
    @property
    def pt1(self) -> Point:
        """First point"""
        return self.points[0]

    @property
    def pt2(self) -> Point:
        """Last point"""
        return self.points[-1]

    def get_contour(self):
        """Creates a contour from the points.\n
        Creates a fillet if a point has a radius which is not 0."""

        coordinates = self.coord
        N = coordinates.shape[0]
        m_s = self.mesh_size

        # TODO Allows the addition of chamfers?

        from ._contour import Contour, ContourCompatible

        # Get corners
        corners: list[Point | _Geom] = []
        geoms: list[ContourCompatible] = []

        def link(idx1: int, idx2: int):
            # this function makes the link between corners[idx1] and corners[idx2]

            # get the last point associated with idx1
            if isinstance(corners[idx1], Point):
                p1 = as_point(corners[idx1])  # type: ignore [arg-type]
            else:
                p1 = as_point(corners[idx1].points[-1])  # type: ignore [union-attr]

            # get the first point associated with idx2
            if isinstance(corners[idx2], Point):
                p2 = as_point(corners[idx2])  # type: ignore [arg-type]
            else:
                p2 = as_point(corners[idx2].points[0])  # type: ignore [union-attr]

            if not p1.check(p2):
                line = Line(p1, p2, m_s, self.is_open)
                geoms.append(line)

            if isinstance(corners[-1], (CircleArc, Line)) and idx2 != 0:
                geoms.append(corners[-1])

        for p, point in enumerate(self.points):
            prev = p - 1
            next = p + 1 if p + 1 < N else 0

            is_open = point.is_open

            if point.r == 0:
                corners.append(point)

            else:
                A, B, C = fillet(
                    point.coord, coordinates[prev], coordinates[next], point.r
                )

                p_a = Point(*A, is_open=is_open)
                p_b = Point(*B, is_open=is_open)
                p_c = Point(*C, is_open=is_open)

                corners.append(CircleArc(p_a, p_b, p_c, mesh_size=m_s))

            if p > 0:
                link(-2, -1)
            elif isinstance(corners[-1], (CircleArc, Line)):
                geoms.append(corners[-1])

        link(-1, 0)

        contour = Contour(geoms, self.is_filled, self.is_open).copy()
        contour.name = self.name + "_contour"
        # do the copy to unlink the points connexion with the list of points

        return contour

    def encloses(self, coord: _types.Coords, tol: float = 1e-12) -> _types.BoolArray:
        """Returns, for each of the given points, whether it lies in the region the contour encloses."""
        return self.get_contour().encloses(coord, tol)

    def get_coord_for_plot(
        self, N: int = None
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        lines = self.coord
        points = lines[[0, -1]]
        return lines, points

    @property
    def length(self) -> float:
        coord = self.coord
        length = np.linalg.norm(coord[1:] - coord[:-1], axis=1)
        return float(np.sum(length))
