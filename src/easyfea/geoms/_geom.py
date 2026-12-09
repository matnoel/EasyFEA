# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module containing the _Geom class used to construct geometry. Geometry inherits from _Geom."""

from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
import copy

from ._utils import Point, rotate, mirror, as_coords, distance_to_polyline

from ..fem._utils import ElemType
from typing import Iterable, TYPE_CHECKING, TypeAlias
from ..utilities import _types, _params

if TYPE_CHECKING:
    from ..geoms import Point, Line, Circle, CircleArc, Points, Contour, Domain

    GeomCompatible: TypeAlias = "_Geom | Domain | Circle | Points | Contour"
    ContourCompatible: TypeAlias = Line | CircleArc | Points
    CrackCompatible: TypeAlias = Line | Points | Contour | CircleArc
    RefineCompatible: TypeAlias = Domain | Circle | str


class _Geom(ABC):
    """Geometric class."""

    mesh_size: float = _params.PositiveScalarParameter()
    """Element size used for meshing. On an organised mesh it also sets the transfinite count of the curves the geometry produced."""

    name: str = _params.StringParameter()
    """Name of the geometric object."""

    is_filled: bool = _params.BoolParameter()
    """True if the enclosed region is filled (solid inclusion)."""

    is_open: bool = _params.BoolParameter()
    """Indicates whether the geometry is open, typically to model cracks."""

    def __init__(
        self,
        points: list[Point],
        mesh_size: _types.Number,
        name: str,
        is_filled: bool,
        is_open: bool,
    ):
        """Creates a geometric object.

        Parameters
        ----------
        points : list[Point]
            list of points to build the geometric object
        mesh_size : _types.Number
            mesh size that will be used to create the mesh >= 0
        name : str
            object name
        is_filled : bool
            True if the enclosed region is filled (solid inclusion).
        is_open : bool
            Indicates whether the geometry is open, for instance to represent a crack.
        """

        assert (
            isinstance(points, Iterable)
            and len(points) > 0
            and all(isinstance(point, Point) for point in points)
        ), "points must be a non-empty list of points."
        self.__points: list[Point] = points

        self.mesh_size = mesh_size
        self.name = name
        self.is_filled = is_filled
        self.is_open = is_open

    @staticmethod
    @abstractmethod
    def _init_ninstance():
        """Initializes the instance number."""
        ...

    # points doesn't have a public setter for safety
    @property
    def points(self) -> list[Point]:
        """The list of points used to build the geometric object."""
        return self.__points

    @property
    def coord(self) -> _types.FloatArray:
        """Returns the coordinates of all points as a NumPy array."""
        return np.asarray([p.coord for p in self.points], dtype=float)

    @abstractmethod
    def get_coord_for_plot(
        self, N: int = None
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        """Returns lines and points coordinates for plotting.

        Parameters
        ----------
        N : int, optional
            Number of coordinates for lines, by default None.

        Returns
        -------
        tuple of ndarray
            Lines and points coordinates as NumPy arrays.
        """
        raise NotImplementedError

    def contains(self, coord: _types.Coords, tol: float = 1e-12) -> _types.BoolArray:
        """Returns, for each of the given points, whether it lies on the curves this geometry produces.

        For a region this means the boundary, not the interior: a point at the center of a `Circle` is not contained. The default samples the geometry through `get_coord_for_plot`, so it is only as accurate as that polyline and `tol` has to absorb the difference; subclasses whose curves have a closed form override it and are exact.
        """

        lines = self.get_coord_for_plot(N=200)[0]
        # the sampling error is this geometry's own business, not the caller's
        extent = float(np.linalg.norm(lines.max(axis=0) - lines.min(axis=0)))

        return distance_to_polyline(coord, lines) <= tol + 1e-4 * extent

    def encloses(self, coord: _types.Coords, tol: float = 1e-12) -> _types.BoolArray:
        """Returns, for each of the given points, whether it lies in the region the geometry encloses, boundary included.

        The counterpart of `contains`: a point at the center of a `Circle` is enclosed but not contained. The default casts a ray at the outline sampled through `get_coord_for_plot`, taken in its own plane, and so is both approximate and O(points x segments); subclasses with a closed form override it.
        """

        outline = self.get_coord_for_plot(N=200)[0]
        origin = outline.mean(axis=0)
        # the outline is planar, so its smallest singular direction is the plane normal
        i, j, n = np.linalg.svd(outline - origin, full_matrices=False)[2]

        vect = np.reshape(as_coords(coord), (-1, 3)) - origin
        x, y = vect @ i, vect @ j

        edge = outline - origin
        x1, y1 = edge @ i, edge @ j
        x2, y2 = np.roll(x1, -1), np.roll(y1, -1)

        # even-odd rule: count the outline crossings of a ray cast along +x
        straddles = (y1 > y[:, None]) != (y2 > y[:, None])
        with np.errstate(divide="ignore", invalid="ignore"):
            crossing = (x2 - x1) * (y[:, None] - y1) / (y2 - y1) + x1
        inside = np.sum(straddles & (x[:, None] < crossing), axis=1) % 2 == 1

        return (np.abs(vect @ n) <= tol) & (inside | self.contains(coord, tol))

    def copy(self):
        new = copy.deepcopy(self)
        new.name = new.name + "_copy"
        return new

    def translate(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        copy: bool = False,
    ) -> _Geom | None:
        """Translates the geometry in 3D space.

        Parameters
        ----------
        dx : float, optional
            translation along the x-axis, by default 0.0
        dy : float, optional
            translation along the y-axis, by default 0.0
        dz : float, optional
            translation along the z-axis, by default 0.0
        copy : bool, optional
            if True, returns a new translated object leaving the original unchanged, by default False

        Returns
        -------
        _Geom | None
            a new translated object if copy=True, otherwise None
        """
        obj = self.copy() if copy else self
        for p in obj.__points:
            p.translate(dx, dy, dz)
        return obj if copy else None

    def rotate(
        self,
        theta: float,
        center: _types.Coords = (0, 0, 0),
        direction: _types.Coords = (0, 0, 1),
        copy: bool = False,
    ) -> _Geom | None:
        """Rotates the geometry around an axis defined by a center and a direction.

        Parameters
        ----------
        theta : float
            rotation angle [deg]
        center : _types.Coords, optional
            point on the rotation axis, by default (0,0,0)
        direction : _types.Coords, optional
            unit vector defining the rotation axis, by default (0,0,1) (z-axis)
        copy : bool, optional
            if True, returns a new rotated object leaving the original unchanged, by default False

        Returns
        -------
        _Geom | None
            a new rotated object if copy=True, otherwise None
        """
        obj = self.copy() if copy else self
        old_coord = obj.coord
        new_coord = rotate(old_coord, theta, center, direction)
        dec = new_coord - old_coord
        for p, point in enumerate(obj.points):
            point.translate(*dec[p])
        return obj if copy else None

    def mirror(
        self,
        point: _types.Coords = (0, 0, 0),
        n: _types.Coords = (1, 0, 0),
        copy: bool = False,
    ) -> _Geom | None:
        """Reflects the geometry through a plane defined by a point and a normal vector.

        Parameters
        ----------
        point : _types.Coords, optional
            a point on the reflection plane, by default (0,0,0)
        n : _types.Coords, optional
            normal vector to the reflection plane, by default (1,0,0) (yz-plane)
        copy : bool, optional
            if True, returns a new reflected object leaving the original unchanged, by default False

        Returns
        -------
        _Geom | None
            a new reflected object if copy=True, otherwise None
        """
        obj = self.copy() if copy else self
        old_coord = obj.coord
        new_coord = mirror(old_coord, point, n)
        dec = new_coord - old_coord
        for p, pt in enumerate(obj.points):
            pt.translate(*dec[p])
        return obj if copy else None

    def create_mesh_1d(
        self,
        elem_type: ElemType = ElemType.SEG2,
        additional_points: list[Point] | None = None,
        path="",
    ):
        """Creates a 1D mesh from the geometry.

        Parameters
        ----------
        elem_type : ElemType, optional
            element type, by default "SEG2" ["SEG2", "SEG3", "SEG4", "SEG5"]
        additional_points : list[Point]
            additional points that will be added to the mesh. WARNING: points must be on the lines.
        path : str, optional
            path used to save the meshfile, by default "" does not save the mesh

        Returns
        -------
        Mesh
            Created mesh
        """
        from ..fem._mesher import Mesher

        mesher = Mesher()
        mesh = mesher.create_mesh_1d(
            [self],
            elem_type=elem_type,
            additional_points=additional_points,
            path=path,
        )
        return mesh

    def create_mesh_2d(
        self,
        inclusions: list[GeomCompatible] | None = None,
        elem_type: ElemType = ElemType.TRI3,
        cracks: list[CrackCompatible] | None = None,
        refine_geoms: list[RefineCompatible] | None = None,
        is_organised=False,
        additional_surfaces: list[GeomCompatible] | None = None,
        additional_lines: list[Line | CircleArc] | None = None,
        additional_points: list[Point] | None = None,
        path="",
    ):
        """Creates a 2D mesh from a contour and inclusions that must form a closed plane surface.

        Parameters
        ----------
        inclusions : list[Domain, Circle, Points, Contour], optional
            list of hollow and filled geom objects inside the domain
        elem_type : ElemType, optional
            element type, by default "TRI3" ["TRI3", "TRI6", "TRI10", "TRI15", "QUAD4", "QUAD8", "QUAD9"]
        cracks : list[Line | Points | Contour | CircleArc]
            list of geom object used to create open or closed cracks
        refine_geoms : list[Domain|Circle|str], optional
            list of geom object for mesh refinement, by default []
        is_organised : bool, optional
            mesh is organized, by default False
        additional_surfaces : list[Domain, Circle, Points, Contour]
            additional surfaces that will be added to or removed from the surfaces created by the contour and the inclusions. (e.g Domain, Circle, Contour, Points). Tip: if the mesh is not well generated, you can also give the inclusions.
        additional_lines : list[Line | CircleArc]
            additional lines that will be added to the surfaces created by the contour and the inclusions. (e.g Domain, Circle, Contour, Points). WARNING: lines must be within the domain.
        additional_points : list[Point]
            additional points that will be added to the surfaces created by the contour and the inclusions. WARNING: points must be within the domain.
        path : str, optional
            path used to save the meshfile, by default "" does not save the mesh

        Returns
        -------
        Mesh
            Created mesh
        """
        from ..fem._mesher import Mesher

        mesher = Mesher()
        mesh = mesher.create_mesh_2d(
            self,
            inclusions=inclusions,
            elem_type=elem_type,
            cracks=cracks,
            refine_geoms=refine_geoms,
            is_organised=is_organised,
            additional_surfaces=additional_surfaces,
            additional_lines=additional_lines,
            additional_points=additional_points,
            path=path,
        )
        return mesh

    def create_mesh_extrusion(
        self,
        inclusions: list[GeomCompatible] | None = None,
        extrude: _types.Coords = (0, 0, 1),
        layers: list[int] | None = None,
        elem_type: ElemType = ElemType.TETRA4,
        cracks: list[CrackCompatible] | None = None,
        refine_geoms: list[RefineCompatible] | None = None,
        is_organised=False,
        additional_surfaces: list[GeomCompatible] | None = None,
        additional_lines: list[Line | CircleArc] | None = None,
        additional_points: list[Point] | None = None,
        path="",
    ):
        """Creates a 3D mesh by extruding a surface constructed from a contour and inclusions.

        Parameters
        ----------
        inclusions : list[Domain, Circle, Points, Contour], optional
            list of hollow and filled geom objects inside the domain
        extrude : Coords, optional
            extrusion vector, by default [0,0,1]
        layers : list[int], optional
            layers in the extrusion, by default []
        elem_type : ElemType, optional
            element type, by default "TETRA4" ["TETRA4", "TETRA10", "HEXA8", "HEXA20", "HEXA27", "PRISM6", "PRISM15", "PRISM18"]
        cracks : list[Line | Points | Contour | CircleArc]
            list of geom object used to create open or closed cracks
        refine_geoms : list[Domain|Circle|str], optional
            list of geom object for mesh refinement, by default []
        is_organised : bool, optional
            mesh is organized, by default False
        additional_surfaces : list[Domain, Circle, Points, Contour]
            additional surfaces that will be added to or removed from the surfaces created by the contour and the inclusions. (e.g Domain, Circle, Contour, Points). Tip: if the mesh is not well generated, you can also give the inclusions.
        additional_lines : list[Line | CircleArc]
            additional lines that will be added to the surfaces created by the contour and the inclusions. (e.g Domain, Circle, Contour, Points). WARNING: lines must be within the domain.
        additional_points : list[Point]
            additional points that will be added to the surfaces created by the contour and the inclusions. WARNING: points must be within the domain.
        path : str, optional
            path used to save the meshfile, by default "" does not save the mesh

        Returns
        -------
        Mesh
            Created mesh
        """
        from ..fem._mesher import Mesher

        mesher = Mesher()
        mesh = mesher.create_mesh_extrusion(
            self,
            inclusions=inclusions,
            extrude=extrude,
            layers=layers,
            elem_type=elem_type,
            cracks=cracks,
            refine_geoms=refine_geoms,
            is_organised=is_organised,
            additional_surfaces=additional_surfaces,
            additional_lines=additional_lines,
            additional_points=additional_points,
            path=path,
        )
        return mesh

    def create_mesh_revolution(
        self,
        inclusions: list[GeomCompatible],
        point: _types.Coords,
        direction: _types.Coords,
        angle=360,
        layers: list[int] | None = None,
        elem_type: ElemType = ElemType.TETRA4,
        cracks: list[CrackCompatible] | None = None,
        refine_geoms: list[RefineCompatible] | None = None,
        is_organised=False,
        additional_surfaces: list[GeomCompatible] | None = None,
        additional_lines: list[Line | CircleArc] | None = None,
        additional_points: list[Point] | None = None,
        path="",
    ):
        """Creates a 3D mesh by rotating a surface along an axis.

        Parameters
        ----------
        inclusions : list[Domain, Circle, Points, Contour]
            list of hollow and filled geom objects inside the domain
        point : _types.Coords
            point on the revolution axis
        direction : _types.Coords
            direction of the revolution axis
        angle : float|int, optional
            revolution angle in [deg], by default 360
        layers : list[int], optional
            layers in extrusion, by default [30]
        elem_type : ElemType, optional
            element type, by default "TETRA4" ["TETRA4", "TETRA10", "HEXA8", "HEXA20", "HEXA27", "PRISM6", "PRISM15", "PRISM18"]
        cracks : list[Line | Points | Contour | CircleArc]
            list of geom object used to create open or closed cracks
        refine_geoms : list[Domain|Circle|str], optional
            list of geom object for mesh refinement, by default []
        is_organised : bool, optional
            mesh is organized, by default False
        additional_surfaces : list[Domain, Circle, Points, Contour]
            additional surfaces that will be added to or removed from the surfaces created by the contour and the inclusions. (e.g Domain, Circle, Contour, Points). Tip: if the mesh is not well generated, you can also give the inclusions.
        additional_lines : list[Line | CircleArc]
            additional lines that will be added to the surfaces created by the contour and the inclusions. (e.g Domain, Circle, Contour, Points). WARNING: lines must be within the domain.
        additional_points : list[Point]
            additional points that will be added to the surfaces created by the contour and the inclusions. WARNING: points must be within the domain.
        path : str, optional
            path used to save the meshfile, by default "" does not save the mesh

        Returns
        -------
        Mesh
            Created mesh
        """
        from ..fem._mesher import Mesher

        mesher = Mesher()
        mesh = mesher.create_mesh_revolution(
            self,
            inclusions=inclusions,
            point=point,
            direction=direction,
            angle=angle,
            layers=layers,
            elem_type=elem_type,
            cracks=cracks,
            refine_geoms=refine_geoms,
            is_organised=is_organised,
            additional_surfaces=additional_surfaces,
            additional_lines=additional_lines,
            additional_points=additional_points,
            path=path,
        )
        return mesh
