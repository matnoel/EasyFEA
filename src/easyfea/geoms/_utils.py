# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import copy
from collections.abc import Collection
from typing import Union

from ..utilities import _types, _params
from functools import singledispatch


class Point:
    """Point class."""

    # Union, not `|`: the class is not defined yet, and `|` cannot take its name as a string
    PointALike = Union["Point", _types.Coords]  # noqa: UP007

    r: float = _params.ScalarParameter()
    """radius used for fillet"""

    is_open: bool = _params.BoolParameter()
    """point is open"""

    def __init__(
        self,
        x: _types.Number = 0.0,
        y: _types.Number = 0.0,
        z: _types.Number = 0.0,
        is_open: bool = False,
        r: _types.Number = 0.0,
    ):
        """Creates a point.

        Parameters
        ----------
        x : float, optional
            x coordinate, default 0.0
        y : float, optional
            y coordinate, default 0.0
        z : float, optional
            z coordinate, default 0.0
        is_open : bool, optional
            point can open (openCrack), default False
        r : float, optional
            radius used for fillet
        """
        self.r = r
        self.coord = np.asarray([x, y, z], dtype=float)
        self.is_open = is_open

    @property
    def x(self) -> float:
        """x coordinate"""
        return self.__coord[0]

    @x.setter
    def x(self, value: _types.Number) -> None:
        _params._check_is_scalar(value)
        self.__coord[0] = value

    @property
    def y(self) -> float:
        """y coordinate"""
        return self.__coord[1]

    @y.setter
    def y(self, value: _types.Number) -> None:
        _params._check_is_scalar(value)
        self.__coord[1] = value

    @property
    def z(self) -> float:
        """z coordinate"""
        return self.__coord[2]

    @z.setter
    def z(self, value: _types.Number) -> None:
        _params._check_is_scalar(value)
        self.__coord[2] = value

    @property
    def coord(self) -> _types.FloatArray:
        """[x,y,z] coordinates"""
        return self.__coord.copy()

    @coord.setter
    def coord(self, value: _types.Coords) -> None:
        coord = as_coords(value)
        self.__coord = coord

    def check(self, coord: "Point | _types.Coords") -> bool:
        """Checks if coordinates are identical"""
        coord = as_coords(coord)
        n = np.linalg.norm(self.coord).astype(float)
        n = 1.0 if n == 0.0 else n
        diff = np.linalg.norm(self.coord - coord) / n
        return diff.astype(float) <= 1e-12

    def translate(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> None:
        """Translates the point."""
        self.__coord = translate(self.__coord, dx, dy, dz).ravel()

    def rotate(
        self,
        theta: float,
        center: _types.Coords = (0, 0, 0),
        direction: _types.Coords = (0, 0, 1),
    ) -> None:
        """Rotates the point with around an axis.

        Parameters
        ----------
        theta : float
            rotation angle [deg]
        center : _types.Coords, optional
            rotation center, by default (0,0,0)
        direction : _types.Coords, optional
            rotation direction, by default (0,0,1)
        """
        self.__coord = rotate(self.__coord, theta, center, direction).ravel()

    def mirror(
        self, point: _types.Coords = (0, 0, 0), n: _types.Coords = (1, 0, 0)
    ) -> None:
        """Symmetrizes the point coordinates with a plane.

        Parameters
        ----------
        point : _types.Coords, optional
            a point belonging to the plane, by default (0,0,0)
        n : _types.Coords, optional
            normal to the plane, by default (1,0,0)
        """
        self.__coord = mirror(self.__coord, point, n).ravel()

    def __radd__(self, value: "_types.Coords | _types.Number | Point"):
        return self.__add__(value)

    def __add__(self, value: "_types.Coords | _types.Number | Point"):
        coord = as_coords(value)
        new_coord: _types.AnyArray = self.coord + coord
        return Point(*new_coord)

    def __rsub__(self, value: "_types.Coords | _types.Number | Point"):
        return self.__add__(value)

    def __sub__(self, value: "_types.Coords | _types.Number | Point"):
        coord = as_coords(value)
        new_coord: _types.AnyArray = self.coord - coord
        return Point(*new_coord)

    def __rmul__(self, value: "_types.Coords | _types.Number | Point"):
        return self.__mul__(value)

    def __mul__(self, value: "_types.Coords | _types.Number | Point"):
        coord = as_coords(value)
        new_coord: _types.AnyArray = self.coord * coord
        return Point(*new_coord)

    def __rtruediv__(self, value: "_types.Coords | _types.Number | Point"):
        return self.__truediv__(value)

    def __truediv__(self, value: "_types.Coords | _types.Number | Point"):
        coord = as_coords(value)
        new_coord: _types.AnyArray = self.coord / coord
        return Point(*new_coord)

    def __rfloordiv__(self, value: "_types.Coords | _types.Number | Point"):
        return self.__floordiv__(value)

    def __floordiv__(self, value: "_types.Coords | _types.Number | Point"):
        coord = as_coords(value)
        new_coord: _types.AnyArray = self.coord // coord
        return Point(*new_coord)

    def copy(self):
        return copy.deepcopy(self)


@singledispatch
def as_point(coords: Point.PointALike) -> Point:
    """Returns coords as a point."""
    raise NotImplementedError("coords must be a Point or an Iterable")


@as_point.register
def _(coords: Point):
    return coords


@as_point.register
def _(coords: Collection):
    assert len(coords) <= 3
    return Point(*as_coords(coords))


@singledispatch
def as_coords(
    value: _types.Coords | _types.Number | Point,
) -> _types.FloatArray:
    """Returns value as a 3D vector"""
    raise NotImplementedError(
        f"{type(value)} is not supported. Must be (Point | float | int | Iterable)"
    )


@as_coords.register
def _(value: Point):
    return value.coord


@as_coords.register
def _(value: Collection):
    val = np.asarray(value, dtype=float)
    if val.ndim >= 2:
        assert val.shape[-1] <= 3, "must be 3d vector or 3d vectors"
        coords = np.zeros((*val.shape[:-1], 3))
        coords[..., : val.shape[-1]] = val
    else:
        coords = np.zeros(3)
        assert val.size <= 3, "must not exceed size 3"
        coords[: val.size] = val
    return coords


@as_coords.register(float)
@as_coords.register(int)
def _(value):
    return np.asarray([value] * 3, dtype=float)


def normalize(array: _types.Coords) -> _types.FloatArray:
    """Must be a vector or matrix."""
    array = np.asarray(array)
    if array.ndim == 1:
        norm = np.linalg.norm(array)
        norm = 1 if norm == 0 else norm
        return array / norm
    elif array.ndim == 2:
        norms = np.linalg.norm(array, axis=1)
        norms[norms == 0] = 1
        return np.einsum("ij,i->ij", array, 1 / norms, optimize="optimal")
    else:
        raise Exception("The array is the wrong size")


def compute_polar_coords(
    coord: _types.Coords, center: _types.Coords, i: _types.Coords, n: _types.Coords
) -> tuple[_types.FloatArray, _types.FloatArray, _types.FloatArray]:
    """Returns each point's radius, angle from `i` and distance out of the (i, n x i) plane.

    Angles are measured the way an arc is drawn, i.e. positively around `n` from `i`, and wrapped to [0, 2 pi[.
    """
    i = normalize(as_coords(i))
    n = normalize(as_coords(n))
    j = normalize(np.cross(n, i))

    vect = np.reshape(as_coords(coord), (-1, 3)) - np.reshape(as_coords(center), 3)

    x, y, z = vect @ i, vect @ j, vect @ n

    return np.hypot(x, y), np.arctan2(y, x) % (2 * np.pi), np.abs(z)


def distance_to_polyline(
    coord: _types.Coords, polyline: _types.AnyArray
) -> _types.FloatArray:
    """Returns the distance from each point to the polyline joining `polyline`'s consecutive points."""
    coord = np.reshape(as_coords(coord), (-1, 3))
    polyline = np.reshape(np.asarray(polyline, dtype=float), (-1, 3))

    if polyline.shape[0] == 1:
        return np.linalg.norm(coord - polyline, axis=1)

    starts = polyline[:-1]
    vects = polyline[1:] - starts  # (nSeg, 3)
    lengths = np.sum(vects * vects, axis=1)
    lengths[lengths == 0] = 1  # a degenerate segment projects on its own start

    # (nCoord, nSeg) abscissa of each point projected on each segment, clamped to it
    delta = coord[:, None] - starts[None]
    t = np.clip(np.sum(delta * vects[None], axis=2) / lengths, 0, 1)

    gaps = delta - t[..., None] * vects[None]

    return np.min(np.linalg.norm(gaps, axis=2), axis=1)


def translate(
    coord: _types.AnyArray, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0
) -> _types.FloatArray:
    """Translates the coordinates."""

    old_coord = np.reshape(coord, (-1, 3))

    dec = as_coords([dx, dy, dz])

    new_coord = old_coord + dec

    return new_coord


def _get_rotation_matrix(vect: _types.AnyArray, theta: float) -> _types.FloatArray:
    """Gets the rotation matrix for turning along an axis with theta angle (rad).\n
    p(x,y) = mat • p(i,j)\n
    https://en.wikipedia.org/wiki/Rotation_matrix#Axis_and_angle"""

    x, y, z = normalize(vect)

    c = np.cos(theta)
    s = np.sin(theta)
    C = 1 - c
    mat = np.array(
        [
            [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
        ]
    )

    return mat


def rotate(
    coord: _types.AnyArray,
    theta: float,
    center: _types.Coords = (0, 0, 0),
    direction: _types.Coords = (0, 0, 1),
) -> _types.FloatArray:
    """Rotates the coordinates arround a specified center and axis.

    Parameters
    ----------
    coord : _types.AnyArray
        coordinates to rotate (n,3)
    theta : float
        rotation angle [deg]
    center : _types.Iterable, optional
        rotation center, by default (0,0,0)
    direction : _types.Iterable, optional
        rotation direction, by default (0,0,1)

    Returns
    -------
    _types.FloatArray
        rotated coordinates
    """

    center = as_coords(center)
    direction = as_coords(direction)

    theta *= np.pi / 180

    # rotation matrix
    rot_mat = _get_rotation_matrix(direction, theta)

    old_coord = np.reshape(coord, (-1, 3))

    new_coord: _types.AnyArray = (
        np.einsum("ij,nj->ni", rot_mat, old_coord - center, optimize="optimal") + center
    )

    return new_coord


def mirror(coord: _types.AnyArray, point=(0, 0, 0), n=(1, 0, 0)) -> _types.FloatArray:
    """Symmetrizes coordinates with a plane.

    Parameters
    ----------
    coord : _types.AnyArray
        coordinates that we want to symmetrise
    point : tuple, optional
        a point belonging to the plane, by default (0,0,0)
    n : tuple, optional
        normal to the plane, by default (1,0,0)

    Returns
    -------
    _types.FloatArray
        the new coordinates
    """

    point = as_coords(point)
    n = normalize(as_coords(n))

    old_coord = np.reshape(coord, (-1, 3))

    d = (old_coord - point) @ n

    new_coord = old_coord - np.einsum("n,i->ni", 2 * d, n, optimize="optimal")

    return new_coord


# circles


def compute_circle_triangle(p1, p2, p3) -> _types.FloatArray:
    """Returns triangle's center for the circumcicular arc formed by 3 points.\n
    returns center
    """

    # https://math.stackexchange.com/questions/1076177/3d-coordinates-of-circle-center-given-three-point-on-the-circle

    p1 = as_coords(p1)
    p2 = as_coords(p2)
    p3 = as_coords(p3)

    v1 = p2 - p1
    v2 = p3 - p1

    v11 = v1 @ v1
    v22 = v2 @ v2
    v12 = v1 @ v2

    b = 1 / (2 * (v11 * v22 - v12**2))
    k1 = b * v22 * (v11 - v12)
    k2 = b * v11 * (v22 - v12)

    center = p1 + k1 * v1 + k2 * v2

    return center


def get_circle_coords(
    coord: _types.AnyArray, R: float, n: _types.Coords
) -> _types.FloatArray:
    """Returns the center of the radius `R` circle through the two points, seeing them counterclockwise around `n` over the shorter arc."""

    R = np.abs(R)

    coord = np.reshape(coord, (-1, 3))

    assert coord.shape[0] == 2, "must give 2 points"

    p1, p2 = coord
    half_chord = np.linalg.norm(p2 - p1) / 2

    assert half_chord <= R * (1 + 1e-12), "R must be at least half the chord"

    to_center = np.cross(as_coords(n), p2 - p1)

    assert np.linalg.norm(to_center) > 0, "n must not be parallel to the chord"

    to_center = normalize(to_center)
    center: _types.FloatArray = (p1 + p2) / 2 + np.sqrt(
        max(R**2 - half_chord**2, 0)
    ) * to_center

    return center


def find_circles_intersections(circle1, circle2) -> _types.AnyArray:
    """Computes the coordinates at the intersection of the two circles (i,3).\n
    This only works if they're on the same plane.

    Parameters
    ----------
    circle1 : Circle
        circle 1
    circle2 : Circle
        circle 2
    """
    from ._circle import Circle

    assert isinstance(circle1, Circle)
    assert isinstance(circle2, Circle)

    r1 = circle1.diam / 2
    r2 = circle2.diam / 2

    p1 = circle1.center.coord
    p2 = circle2.center.coord

    d = np.linalg.norm(p2 - p1)

    if d > r1 + r2:
        print("The circles are separated")
        return None  # type: ignore [return-value]
    elif d < np.abs(r1 - r2):
        print("The circles are concentric")
        return None  # type: ignore [return-value]
    elif d == 0 and r1 == r2:
        print("The circles are the same")
        return None  # type: ignore [return-value]

    a = (r1**2 - r2**2 + d**2) / (2 * d)
    h = np.sqrt(r1**2 - a**2)

    p3 = p1 + a * (p2 - p1) / d

    if d == r1 + r2:
        return p3.reshape(1, 3)
    else:
        i = normalize(p2 - p1)
        k = np.array([0, 0, 1])
        j = np.cross(k, i)

        mat = np.array([i, j, k]).T

        coord = np.zeros((2, 3))
        coord[0, :] = p3 + mat @ np.array([0, -h, 0])
        coord[1, :] = p3 + mat @ np.array([0, +h, 0])
        return coord


# others


def compute_angle_between(a: _types.AnyArray, b: _types.AnyArray) -> float:
    """Computes the angle between vectors a and b (rad).
    https://math.stackexchange.com/questions/878785/how-to-find-an-angle-in-range0-360-between-2-vectors
    """

    a = as_coords(a)
    b = as_coords(b)

    ida = "ni" if len(a.shape) == 2 else "i"
    idb = "ni" if len(b.shape) == 2 else "i"
    id = "n" if (len(a.shape) == 2 or len(b.shape) == 2) else ""

    proj = np.einsum(
        f"{ida},{idb}->{id}", normalize(a), normalize(b), optimize="optimal"
    )

    # clipped: round-off can push a colinear projection past 1
    angle = np.arccos(np.clip(proj, -1, 1))

    return angle


def compute_jacobian_matrix(i: _types.Coords, k: _types.Coords) -> _types.FloatArray:
    """Computes the Jacobian matrix to transform local coordinates (i,j,k) to global (x,y,z) coordinates.\n
    p(x,y,z) = J • p(i,j,k) and p(i,j,k) = inv(J) • p(x,y,z)\n\n

    ix jx kx\n
    iy jy ky\n
    iz jz kz

    Parameters
    ----------
    i : _types.Coords
        i vector
    k : _types.Coords
        k vector
    """

    i = normalize(i)
    k = normalize(k)

    j = np.cross(k, i)
    j = normalize(j)

    F = np.zeros((3, 3))

    F[:, 0] = i
    F[:, 1] = j
    F[:, 2] = k

    return F


def fillet(
    p0: _types.AnyArray, p1: _types.AnyArray, p2: _types.AnyArray, r: float
) -> tuple[_types.FloatArray, _types.FloatArray, _types.FloatArray]:
    """Computes fillet in a corner p0.\n
    returns A, B, C

    Parameters
    ----------
    p0 : _types.AnyArray
        coordinates of point with radius
    p1 : _types.AnyArray
        coordinates before p0 coordinates
    p2 : _types.AnyArray
        coordinates after p0 coordinates
    r : float
        radius (or fillet) at point p0

    Returns
    -------
    tuple[_types.FloatArray, _types.FloatArray, _types.FloatArray]
        coordinates calculated to construct the radius
    """

    # vectors
    i = p1 - p0
    j = p2 - p0

    n = np.cross(i, j)  # normal vector to the plane formed by i, j

    if r > 0:
        # angle from i to k
        betha = compute_angle_between(i, j) / 2

        d = np.abs(r) / np.tan(
            betha
        )  # distance between p0 and A on i and distance between p0 and B on j

        d *= np.sign(betha)

        A = compute_jacobian_matrix(i, n) @ np.array([d, 0, 0]) + p0
        B = compute_jacobian_matrix(j, n) @ np.array([d, 0, 0]) + p0
        C = compute_jacobian_matrix(i, n) @ np.array([d, r, 0]) + p0
    else:
        d = np.abs(r)
        A = compute_jacobian_matrix(i, n) @ np.array([d, 0, 0]) + p0
        B = compute_jacobian_matrix(j, n) @ np.array([d, 0, 0]) + p0
        C = p0

    return A, B, C


def _get_triangle_area(A: _types.AnyArray, B: _types.AnyArray, C: _types.AnyArray):
    """Computes triangle area with A, B, C coordinates

    Parameters
    ----------
    A : _types.AnyArray
        A coordinates
    B : _types.AnyArray
        B coordinates
    C : _types.AnyArray
        C coordinates

    Returns
    -------
    float
        triangle area
    """
    A = as_coords(A)
    B = as_coords(B)
    C = as_coords(C)
    assert A.ndim == 1 and A.size <= 3
    assert B.ndim == 1 and B.size <= 3
    assert C.ndim == 1 and C.size <= 3
    return np.linalg.norm(np.cross(B - A, C - A)) / 2


def _get_tetrahedron_volume(
    A: _types.AnyArray,
    B: _types.AnyArray,
    C: _types.AnyArray,
    D: _types.AnyArray,
):
    """Computes tetrahedron volune with A, B, C, D coordinates

    Parameters
    ----------
    A : _types.AnyArray
        A coordinates
    B : _types.AnyArray
        B coordinates
    C : _types.AnyArray
        C coordinates
    D : _types.AnyArray
        D coordinates

    Returns
    -------
    float
        tetrahedron volune
    """
    assert A.ndim == 1 and A.size <= 3
    assert B.ndim == 1 and B.size <= 3
    assert C.ndim == 1 and C.size <= 3
    assert D.ndim == 1 and D.size <= 3
    return np.abs(np.dot(np.cross(B - A, C - A), D - A)) / 6


def _get_bary_centric_coordinates_in_segment(
    vertices: _types.AnyArray, coords: _types.AnyArray
) -> _types.FloatArray:
    """Computes barycentrice coordinates within a segment

    Parameters
    ----------
    vertices : _types.AnyArray
        vertices used to construct de segment
    coords : _types.AnyArray
        coordinates within the segment

    Returns
    -------
    _types.FloatArray
        barycentric_coords
    """

    assert isinstance(vertices, np.ndarray) and vertices.shape[0] == 2

    A, B = vertices

    length = np.linalg.norm(B - A)

    barycentric_coords = np.zeros((coords.shape[0], 2), dtype=float)

    for i, P in enumerate(coords):
        a = np.linalg.norm(P - B) / length
        b = np.linalg.norm(P - A) / length

        barycentric_coords[i] = [a, b]

    return barycentric_coords


def _get_bary_centric_coordinates_in_triangle(
    vertices: _types.AnyArray, coords: _types.AnyArray
) -> _types.FloatArray:
    """Computes barycentrice coordinates within a triangle

    Parameters
    ----------
    vertices : _types.AnyArray
        vertices used to construct de triangle
    coords : _types.AnyArray
        coordinates within the triangle

    Returns
    -------
    _types.FloatArray
        barycentric_coords
    """

    assert isinstance(vertices, np.ndarray) and vertices.shape[0] == 3

    A, B, C = vertices

    area = _get_triangle_area(A, B, C)

    barycentric_coords = np.zeros((coords.shape[0], 3), dtype=float)

    for i, P in enumerate(coords):
        a = _get_triangle_area(P, B, C) / area
        b = _get_triangle_area(P, A, C) / area
        c = _get_triangle_area(P, A, B) / area

        barycentric_coords[i] = [a, b, c]

    return barycentric_coords


def _get_bary_centric_coordinates_in_tetrahedron(
    vertices: _types.AnyArray, coords: _types.AnyArray
) -> _types.FloatArray:
    """Computes barycentrice coordinates within a tetrahedron

    Parameters
    ----------
    vertices : _types.AnyArray
        vertices used to construct de tetrahedron
    coords : _types.AnyArray
        coordinates within the tetrahedron

    Returns
    -------
    _types.FloatArray
        barycentric_coords
    """

    assert isinstance(vertices, np.ndarray) and vertices.shape[0] == 4

    A, B, C, D = vertices

    volume = _get_tetrahedron_volume(A, B, C, D)

    barycentric_coords = np.zeros((coords.shape[0], 4), dtype=float)

    for i, P in enumerate(coords):
        a = _get_tetrahedron_volume(P, B, C, D) / volume
        b = _get_tetrahedron_volume(P, A, C, D) / volume
        c = _get_tetrahedron_volume(P, A, B, D) / volume
        d = _get_tetrahedron_volume(P, A, B, C) / volume

        barycentric_coords[i] = [a, b, c, d]

    return barycentric_coords
