# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module containing the Circle and CircleArc classes."""

import numpy as np

from ._utils import (
    Point,
    as_coords,
    as_point,
    normalize,
    compute_jacobian_matrix,
    compute_angle_between,
    compute_circle_triangle,
    get_circle_coords,
    compute_polar_coords,
)
from ._geom import _Geom
from ..utilities import _params, _types


class Circle(_Geom):
    """Circle class."""

    __NInstance = 0

    @staticmethod
    def _init_ninstance():
        Circle.__NInstance = 0

    def __init__(
        self,
        center: Point.PointALike,
        diam: float,
        mesh_size: float = 0.0,
        is_filled: bool = False,
        is_open: bool = False,
        n: _types.Coords = (0, 0, 1),
    ):
        """Creates a circle according to its center, diameter and the normal vector.

        Parameters
        ----------
        center : Point | Coords
            center of circle
        diam : float
            diameter
        mesh_size : float, optional
            mesh size that will be used to create the mesh >= 0, by default 0.0
        is_filled : bool, optional
            the enclosed region is filled (solid inclusion), by default False
        is_open : bool, optional
            circle can be opened (openCrack), by default False
        n : Coords, optional
            normal direction to the circle, by default (0,0,1)
        """

        _params._check_is_positive(diam)

        center = as_point(center)

        r = diam / 2

        Circle.__NInstance += 1
        name = f"Circle{Circle.__NInstance}"
        # points associated with the circle
        _Geom.__init__(
            self,
            [
                center,
                center + [r, 0, 0],
                center + [0, r, 0],
                center + [-r, 0, 0],
                center + [0, -r, 0],
            ],
            mesh_size,
            name,
            is_filled,
            is_open,
        )

        # rotate if necessary
        z_axis = np.array([0, 0, 1])
        n = normalize(as_coords(n))
        rot_axis = np.cross(n, z_axis)
        # theta = AngleBetween_a_b(z_axis, n)

        # then we rotate along i
        if np.linalg.norm(rot_axis) == 0:
            # n and z_axis are collinear
            i = normalize((self.pt1 - center).coord)  # i = p1 - center
        else:
            i = rot_axis

        mat = compute_jacobian_matrix(i, n)

        coord = np.einsum("ij,nj->ni", mat, self.coord - center.coord) + center.coord

        for p, point in enumerate(self.points):
            point.coord = coord[p]

    # the points are exposed as views on `points`, so they cannot desync from it
    @property
    def center(self) -> Point:
        """center of the circle"""
        return self.points[0]

    @property
    def pt1(self) -> Point:
        """point at +r along the local x axis"""
        return self.points[1]

    @property
    def pt2(self) -> Point:
        """point at +r along the local y axis"""
        return self.points[2]

    @property
    def pt3(self) -> Point:
        """point at -r along the local x axis"""
        return self.points[3]

    @property
    def pt4(self) -> Point:
        """point at -r along the local y axis"""
        return self.points[4]

    @property
    def diam(self) -> float:
        """circle's diameter"""
        p1 = self.pt1.coord
        p_c = self.center.coord
        return np.linalg.norm(p1 - p_c).astype(float) * 2

    @property
    def n(self) -> _types.Coords:
        """axis normal to the circle"""
        i = normalize((self.pt1 - self.center).coord)
        j = normalize((self.pt2 - self.center).coord)
        n: _types.Coords = normalize(np.cross(i, j))
        return n

    def contains(self, coord: _types.Coords, tol: float = 1e-12) -> _types.BoolArray:
        """Returns, for each of the given points, whether it lies on the circumference."""
        i = (self.pt1 - self.center).coord
        r, _, out_of_plane = compute_polar_coords(coord, self.center.coord, i, self.n)

        return (np.abs(r - self.diam / 2) <= tol) & (out_of_plane <= tol)

    def encloses(self, coord: _types.Coords, tol: float = 1e-12) -> _types.BoolArray:
        """Returns, for each of the given points, whether it lies in the disk, circumference included.

        The disk lies in the circle's own plane. Use `Mesh.get_nodes_cylinder` to select through a thickness.
        """
        i = (self.pt1 - self.center).coord
        r, _, out_of_plane = compute_polar_coords(coord, self.center.coord, i, self.n)

        return (r <= self.diam / 2 + tol) & (out_of_plane <= tol)

    def get_coord_for_plot(
        self, N: int = 40
    ) -> tuple[_types.FloatArray, _types.FloatArray]:

        angle = np.linspace(0, np.pi * 2, N)

        p_c = self.center
        R = self.diam / 2

        points = self.coord

        lines = np.zeros((angle.size, 3))
        lines[:, 0] = np.cos(angle) * R
        lines[:, 1] = np.sin(angle) * R

        # construct jacobian matrix
        i = (self.pt1 - self.center).coord
        n = self.n
        mat = compute_jacobian_matrix(i, n)

        # change base
        lines = np.einsum("ij,nj->ni", mat, lines) + p_c.coord

        return lines, points[1:]

    @property
    def length(self) -> float:
        """circle perimeter"""
        return np.pi * self.diam

    def get_contour(self):
        """Creates the contour object associated with the circle"""

        center = self.center
        mesh_size = self.mesh_size
        is_filled = self.is_filled
        is_open = self.is_open

        # creates circle arcs associated with the circle
        circle_arc1 = CircleArc(
            self.pt1, self.pt2, center=center, mesh_size=mesh_size, is_open=is_open
        )
        circle_arc2 = CircleArc(
            self.pt2, self.pt3, center=center, mesh_size=mesh_size, is_open=is_open
        )
        circle_arc3 = CircleArc(
            self.pt3, self.pt4, center=center, mesh_size=mesh_size, is_open=is_open
        )
        circle_arc4 = CircleArc(
            self.pt4, self.pt1, center=center, mesh_size=mesh_size, is_open=is_open
        )

        from ._contour import Contour

        return Contour(
            [circle_arc1, circle_arc2, circle_arc3, circle_arc4], is_filled, is_open
        )


class CircleArc(_Geom):
    """CircleArc class."""

    __NInstance = 0

    @staticmethod
    def _init_ninstance():
        CircleArc.__NInstance = 0

    def __init__(
        self,
        pt1: Point.PointALike,
        pt2: Point.PointALike,
        center: Point.PointALike | None = None,
        R: _types.Number | None = None,
        P: _types.Coords | None = None,
        mesh_size: _types.Number = 0.0,
        n: _types.Coords = (0, 0, 1),
        is_open: bool = False,
        coef: int = 1,
    ):
        """Creates a circular arc using several methods:\n
        - 1: with 2 points, a radius R and a normal vector.\n
        - 2: with 2 points and a center.\n
        - 3: with 2 points and a point P belonging to the circle.\n
        The methods are chosen in the following order 3 2 1.\n
        This means that if you enter P, the other methods will not be used.

        Parameters
        ----------
        pt1 : Point | Coords
            starting point
        pt2: Point | Coords
            ending point
        R: _types.Number, optional
            radius of the arc circle, by default None
        center: Point | Coords, optional
            center of circular arc, by default None
        P: _types.Coords, optional
            a point belonging to the circle, by default None
        mesh_size : _types.Number, optional
            size to be used for mesh construction, by default 0.0
        n: Coords, optional
            normal vector to the arc circle, by default (0,0,1)
        is_open : bool, optional
            arc can be opened, by default False
        coef: int, optional
            Change direction, by default 1 or -1. Ignored with P: the arc goes through P
        """

        pt1 = as_point(pt1)
        pt2 = as_point(pt2)

        # check that pt1 and pt2 dont share the same coordinates
        assert not pt1.check(pt2), "pt1 and pt2 are on the same coordinates"

        if center is not None:
            center = as_point(center)
            assert not pt1.check(center), "pt1 and center are on the same coordinates"

        elif P is not None:
            center = Point(*compute_circle_triangle(pt1, pt2, P))

        elif R is not None:
            coord = np.array([pt1.coord, pt2.coord])
            center = Point(*get_circle_coords(coord, R, n))
        else:
            raise Exception("must give P, center or R")

        r1 = np.linalg.norm((pt1 - center).coord)
        r2 = np.linalg.norm((pt2 - center).coord)
        assert (r1 - r2) ** 2 / r2**2 <= 1e-12, (
            "The given center doesn't have the right coordinates. If the center coordinate is difficult to identify, you can give:\n - the radius R with the vector normal to the circle n\n - another point belonging to the circle."
        )

        # Here we'll create an intermediate point, because in gmsh, circular arcs are limited to an pi angle.

        i1 = (pt1 - center).coord
        i2 = (pt2 - center).coord

        # construction of the passage matrix
        k = np.array([0, 0, 1])
        if np.linalg.norm(np.cross(i1, i2)) <= 1e-12:
            vect = normalize(i2 - i1)
            if P is not None:
                # a half arc lies in the plane holding P
                k = normalize(np.cross(vect, as_coords(P) - center.coord))
            i = np.cross(k, vect)
        else:
            i = normalize((i1 + i2) / 2)
            k = normalize(np.cross(i1, i2))
        j = np.cross(k, i)

        mat = np.array([i, j, k]).T

        # midpoint coordinates
        _params._check_is_in_intervalcc(coef, -1, 1)
        if P is not None:
            # P lies on the minor arc iff it is within half the span of its midpoint
            half_span = compute_angle_between(i1, i2) / 2
            to_p = as_coords(P) - center.coord
            coef = 1 if to_p @ mat[:, 0] >= r1 * (np.cos(half_span) - 1e-12) else -1
        pt3 = center.coord + mat @ [coef * r1, 0, 0]

        self.coef = coef

        CircleArc.__NInstance += 1
        name = f"CircleArc{CircleArc.__NInstance}"
        _Geom.__init__(
            self,
            [pt1, center, Point(*pt3), pt2],
            mesh_size,
            name,
            False,
            is_open,
        )

    # the points are exposed as views on `points`, so they cannot desync from it
    @property
    def pt1(self) -> Point:
        """Starting point of the arc."""
        return self.points[0]

    @property
    def center(self) -> Point:
        """Point at the center of the arc."""
        return self.points[1]

    @property
    def pt3(self) -> Point:
        """Midpoint of the circular arc."""
        return self.points[2]

    @property
    def pt2(self) -> Point:
        """Ending point of the arc."""
        return self.points[3]

    @property
    def n(self) -> _types.Coords:
        """axis normal to the circle arc"""
        i = normalize((self.pt1 - self.center).coord)
        if np.any(np.isclose(self.angle, [0, np.pi])):
            j = normalize((self.pt3 - self.center).coord)
        else:
            j = normalize((self.pt2 - self.center).coord)
        n = normalize(np.cross(i, j))
        return n

    @property
    def angle(self):
        """circular arc angle [rad]"""
        i = (self.pt1 - self.center).coord
        j = (self.pt2 - self.center).coord
        return compute_angle_between(i, j)

    @property
    def r(self):
        """circular arc radius"""
        return np.linalg.norm((self.pt1 - self.center).coord)

    @property
    def length(self) -> float:
        """circular arc length"""
        return np.abs(self.angle * self.r)

    def contains(self, coord: _types.Coords, tol: float = 1e-12) -> _types.BoolArray:
        """Returns, for each of the given points, whether it lies on the arc."""
        i = (self.pt1 - self.center).coord
        r, theta, out_of_plane = compute_polar_coords(
            coord, self.center.coord, i, self.n
        )

        span = np.abs(self.angle)  # the arc is drawn from pt1 over [0, span]
        angular = tol / self.r
        on_span = (theta <= span + angular) | (theta >= 2 * np.pi - angular)

        return (np.abs(r - self.r) <= tol) & (out_of_plane <= tol) & on_span

    def encloses(self, coord: _types.Coords, tol: float = 1e-12) -> _types.BoolArray:
        """Returns `contains`: an arc encloses no region."""
        return self.contains(coord, tol)

    def get_coord_for_plot(
        self, N: int = 11
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        points = self.coord

        p_c = self.center
        r = self.r

        # plot arc circle in 2D space
        angles = np.linspace(0, np.abs(self.angle), N)
        lines = np.zeros((angles.size, 3))
        lines[:, 0] = np.cos(angles) * r
        lines[:, 1] = np.sin(angles) * r

        # get the jabobian matrix
        i = (self.pt1 - self.center).coord
        n = self.n

        mat = compute_jacobian_matrix(i, n)

        # transform coordinates
        lines = np.einsum("ij,nj->ni", mat, lines) + p_c.coord

        return lines, points[[0, -1]]
