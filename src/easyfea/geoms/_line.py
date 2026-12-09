# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module containing the Line class."""

import numpy as np

from ._utils import Point, as_point, as_coords
from ._geom import _Geom
from ..utilities import _types


class Line(_Geom):
    """Line class."""

    __NInstance = 0

    @staticmethod
    def _init_ninstance():
        Line.__NInstance = 0

    def __init__(
        self,
        pt1: Point.PointALike,
        pt2: Point.PointALike,
        mesh_size: _types.Number = 0.0,
        is_open: bool = False,
    ):
        """Creates a line.

        Parameters
        ----------
        pt1 : Point | Coords
            first point
        pt2 : Point | Coords
            second point
        mesh_size : float, optional
            mesh size that will be used to create the mesh >= 0, by default 0.0
        is_open : bool, optional
            line can be opened (openCrack), by default False
        """

        Line.__NInstance += 1
        name = f"Line{Line.__NInstance}"
        _Geom.__init__(
            self, [as_point(pt1), as_point(pt2)], mesh_size, name, False, is_open
        )

    # the points are exposed as views on `points`, so they cannot desync from it
    @property
    def pt1(self) -> Point:
        """first point"""
        return self.points[0]

    @property
    def pt2(self) -> Point:
        """second point"""
        return self.points[1]

    @property
    def unit_vector(self) -> _types.FloatArray:
        """The unit vector for the two points on the line (p2-p1)"""
        return Line.get_unit_vector(self.pt1, self.pt2)

    @property
    def length(self) -> float:
        """distance between the two points of the line"""
        return Line.get_distance(self.pt1, self.pt2)

    def get_coord_for_plot(
        self, N: int = 2
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        d_l = np.linspace(0, self.length, N, dtype=float).reshape(-1, 1)
        lines = self.pt1.coord + d_l * self.unit_vector
        points = self.coord[[0, -1]]
        return lines, points

    def contains(self, coord: _types.Coords, tol: float = 1e-12) -> _types.BoolArray:
        """Returns, for each of the given points, whether it lies on the segment."""
        vect = np.reshape(as_coords(coord), (-1, 3)) - self.pt1.coord
        unit_vector = self.unit_vector

        # distance to the infinite line, then abscissa clamped to the segment
        gap = np.linalg.norm(np.cross(vect, unit_vector), axis=1)
        abscissa = vect @ unit_vector

        return (gap <= tol) & (abscissa >= -tol) & (abscissa <= self.length + tol)

    def encloses(self, coord: _types.Coords, tol: float = 1e-12) -> _types.BoolArray:
        """Returns `contains`: a line encloses no region."""
        return self.contains(coord, tol)

    @staticmethod
    def get_distance(pt1: Point, pt2: Point) -> float:
        """Computes the distance between two points."""
        length = np.sqrt(
            (pt1.x - pt2.x) ** 2 + (pt1.y - pt2.y) ** 2 + (pt1.z - pt2.z) ** 2
        )
        return np.abs(length)

    @staticmethod
    def get_unit_vector(pt1: Point, pt2: Point) -> _types.FloatArray:
        """Creates the unit vector between two points."""
        length = Line.get_distance(pt1, pt2)
        v = np.array([pt2.x - pt1.x, pt2.y - pt1.y, pt2.z - pt1.z]) / length
        return v
