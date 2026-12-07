# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module providing an interface with Gmsh (https://gmsh.info/).\n
This module handles geometric objects (_Geom) to facilitate the creation of meshes on Gmsh.
"""

import sys
import os
import gmsh
import numpy as np
from typing import (
    Callable,
    Collection,
    Iterable,
    NoReturn,
    TypeVar,
    TYPE_CHECKING,
    TypeAlias,
)
from functools import singledispatchmethod, wraps

# utilities
from ..utilities import terminal, paths, Tic, _types
from ..utilities import mpi

# geom
from ..geoms import (
    _Geom,
    Points,
    CircleArc,
    Point,
    Line,
    Circle,
    Domain,
    Contour,
    as_coords,
    normalize,
)  # type: ignore

# fem
if TYPE_CHECKING:
    from ._group_elem import _GroupElem
from ._group_elem import GroupElemFactory  # type: ignore
from ._mesh import Mesh, ElemType

if TYPE_CHECKING:
    # materials
    from ..Models.Beam._beam import _Beam

# types
GeomCompatible: TypeAlias = _Geom | Circle | Domain | Points | Contour
ContourCompatible: TypeAlias = Line | CircleArc | Points
CrackCompatible: TypeAlias = Line | Points | Contour | CircleArc
RefineCompatible: TypeAlias = Domain | Circle | str


class MeshError(Exception):
    """Raised when gmsh fails to mesh; `.geoms` holds the geom objects fed to the mesher, e.g. for `PyVista.Plot_Geoms(error.geoms)`."""

    def __init__(self, message: str, geoms: list):
        super().__init__(message)
        self.geoms = geoms


# bound to the callable rather than a ParamSpec, which needs Python 3.10
_F = TypeVar("_F", bound=Callable[..., Mesh])


def _raises_mesh_error(func: _F) -> _F:
    """Decorator turning a failure of a meshing method into a MeshError, see `Mesher._Raise_mesh_error`."""

    @wraps(func)
    def wrapper(*args, **kwargs) -> Mesh:
        mesher: Mesher = args[0]
        try:
            return func(*args, **kwargs)
        except MeshError:
            raise  # already reported by a nested meshing method
        except Exception as error:
            if mesher._isMeshed:
                raise  # not a geometry failure
            mesher._Raise_mesh_error(error)

    return wrapper  # type: ignore[return-value]


def _Group_opposite_sides(list_lines: Iterable[list[int]]) -> dict[int, int]:
    """Groups the curves that must carry the same transfinite count, returning curve -> group.

    A quad's opposite sides are one constraint, and a shared curve ties two surfaces together, so the groups are the connected components. Surfaces that are not 4-sided add no constraint.
    """

    list_lines = list(list_lines)
    parent: dict[int, int] = {}

    def Find(line: int) -> int:
        parent.setdefault(line, line)
        while parent[line] != line:
            parent[line] = parent[parent[line]]  # path compression
            line = parent[line]
        return line

    for lines in list_lines:
        if len(lines) != 4:
            continue
        for i, j in ((0, 2), (1, 3)):  # opposite sides, in cyclic order
            rootI, rootJ = Find(lines[i]), Find(lines[j])
            if rootI != rootJ:
                parent[rootI] = rootJ

    return {line: Find(line) for lines in list_lines for line in lines}


class Mesher:
    """Mesher class used to construct and generate the mesh via gmsh."""

    def __init__(
        self,
        openGmsh: bool = False,
        gmshVerbosity: bool = False,
        verbosity: bool = False,
    ):
        """Creates a gmsh interface that handles _Geom objects.

        Parameters
        ----------
        openGmsh : bool, optional
            displays the mesh built in gmsh, by default False
        gmshVerbosity : bool, optional
            gmsh can write in the terminal, by default False
        verbosity : bool, optional
            the mesher can write in terminal, by default False
        """

        self.__openGmsh = openGmsh
        """gmsh can display the mesh"""
        self.__gmshVerbosity = gmshVerbosity
        """gmsh can write in the terminal"""
        self.__verbosity = verbosity
        """the mesher can write in terminal"""

        self._Init_gmsh()

        if verbosity:
            terminal.section("Init GMSH interface")

    def __CheckType(self, dim: int, elemType: ElemType) -> None:
        """Checks that the element type is available."""
        if dim == 1:
            assert elemType in ElemType.Get_1D(), f"Must be in {ElemType.Get_1D()}"
        if dim == 2:
            assert elemType in ElemType.Get_2D(), f"Must be in {ElemType.Get_2D()}"
        elif dim == 3:
            assert elemType in ElemType.Get_3D(), f"Must be in {ElemType.Get_3D()}"

    def _Init_gmsh(self, factory: str = "occ") -> None:
        """Initializes gmsh."""
        self._geoms: list[_Geom | Point] = []
        """geom objects consumed since the last initialization, carried by the MeshError when meshing fails"""
        self._isMeshed = False
        """True once gmsh has generated the mesh, after which a failure is no longer a geometry problem"""
        if not gmsh.isInitialized():
            gmsh.initialize()
        if not self.__gmshVerbosity:
            gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.model.add("model")
        if factory == "occ":
            self._factory = gmsh.model.occ
        elif factory == "geo":
            self._factory = gmsh.model.geo
        else:
            raise Exception("Unknow factory")

    def _Synchronize(self) -> None:
        """Synchronizes geometric entities created on gmsh."""

        factory = self._factory

        if factory == gmsh.model.occ:
            # If occ is used, checks whether objects have already been synchronized.
            ents1 = factory.getEntities()  # type: ignore
            ents2 = gmsh.model.getEntities()
            if len(ents1) != len(ents2):  # type: ignore
                # Entities are not up to date
                factory.synchronize()
        else:
            factory.synchronize()

    @singledispatchmethod
    def _Loop_From_Geom(self, geom: _Geom) -> tuple[int, list[int], list[int]]:
        """Creates a loop based on the geometric object.\n
        returns loop, lines, points"""
        raise TypeError(
            f"A loop cannot be built from a {type(geom).__name__}: "
            "must be a Domain, a Circle, Points or a Contour."
        )

    # the implementations are registered against an explicit type rather than through
    # their annotation, so that each one keeps a name an editor can navigate to
    @_Loop_From_Geom.register(Domain)
    def __Loop_From_Domain(self, domain: Domain):
        return self._Create_Domain(domain)[:3]

    @_Loop_From_Geom.register(Circle)
    def __Loop_From_Circle(self, circle: Circle):
        return self._Create_Circle(circle)[:3]

    @_Loop_From_Geom.register(Points)
    def __Loop_From_Points(self, points: Points):
        return self._Create_Contour(points.get_contour())[:3]

    @_Loop_From_Geom.register(Contour)
    def __Loop_From_Contour(self, contour: Contour):
        return self._Create_Contour(contour)[:3]

    @singledispatchmethod
    def _Create_Lines(self, geom: _Geom, p1, p2) -> list[int]:
        """Creates the lines in order to construct the contour object (Line, CircleArc, Points).\n
        returns lines
        """
        raise TypeError(
            f"A contour edge cannot be a {type(geom).__name__}: "
            "must be a Line, a CircleArc or Points."
        )

    @_Create_Lines.register(Line)
    def __Lines_From_Line(self, line: Line, p1, p2):
        if isinstance(p1, Point):
            p1 = self._factory.addPoint(*p1.coord)
        if isinstance(p2, Point):
            p2 = self._factory.addPoint(*p2.coord)
        line = self._factory.addLine(p1, p2)
        return [line]

    @_Create_Lines.register(CircleArc)
    def __Lines_From_CircleArc(self, circleArc: CircleArc, p1, p2):
        factory = self._factory

        if isinstance(p1, Point):
            p1 = factory.addPoint(*p1.coord)
        if isinstance(p2, Point):
            p2 = factory.addPoint(*p2.coord)

        p3 = factory.addPoint(*circleArc.pt3.coord, meshSize=circleArc.mesh_size)

        if factory == gmsh.model.occ:
            lines = [factory.addCircleArc(p1, p3, p2, center=False)]
            factory.remove([(0, p3)])
            return lines

        # geo arcs take the shorter way round, so the arc is split at its midpoint pt3;
        # the center they reference cannot be removed and stays a lone node
        pC = factory.addPoint(*circleArc.center.coord, meshSize=circleArc.mesh_size)
        return [factory.addCircleArc(p1, pC, p3), factory.addCircleArc(p3, pC, p2)]

    @_Create_Lines.register(Points)
    def __Lines_From_Points(self, points: Points, p1, p2):
        factory = self._factory

        if isinstance(p1, Point):
            p1 = factory.addPoint(*p1.coord)
        if isinstance(p2, Point):
            p2 = factory.addPoint(*p2.coord)

        # get points to construct the spline
        splinePoints = [
            factory.addPoint(*p.coord, meshSize=points.mesh_size)
            for p in points.points[1:-1]
        ]
        splinePoints.insert(0, p1)
        splinePoints.append(p2)

        line = factory.addSpline(splinePoints)

        factory.remove([(0, p) for p in splinePoints[1:-1]])

        return [line]

    def _Create_Contour(
        self, contour: Contour
    ) -> tuple[int, list[int], list[int], list[int], list[int]]:
        """Creates a loop with a contour object (list of Line, CircleArc, Points).\n
        returns loop, lines, points, openLines, openPoints
        """

        factory = self._factory

        points: list[int] = []
        lines: list[int] = []

        nGeom = len(contour.geoms)

        openPoints: list[int] = []
        openLines: list[int] = []

        for i, geom in enumerate(contour.geoms):
            if i == 0:
                p1 = factory.addPoint(*geom.pt1.coord, meshSize=geom.mesh_size)
                firstPoint = p1  # type: ignore
                if geom.pt1.is_open:
                    openPoints.append(p1)
                p2 = factory.addPoint(*geom.pt2.coord, meshSize=geom.mesh_size)
                if geom.pt2.is_open:
                    openPoints.append(p2)
                points.extend([p1, p2])
            elif i > 0 and i + 1 < nGeom:
                p1 = p2  # type: ignore
                p2 = factory.addPoint(*geom.pt2.coord, meshSize=geom.mesh_size)
                if geom.pt2.is_open:
                    openPoints.append(p2)
                points.append(p2)
            else:
                p1 = p2  # type: ignore
                p2 = firstPoint  # type: ignore

            new_lines = self._Create_Lines(geom, p1, p2)

            lines.extend(new_lines)
            if geom.is_open:
                openLines.extend(new_lines)

        loop = factory.addCurveLoop(lines)

        return loop, lines, points, openLines, openPoints

    def _Create_Circle(self, circle: Circle) -> tuple[int, list[int], list[int]]:
        """Creates a loop with a circle object.\n
        returns loop, lines, points
        """

        factory = self._factory

        center = circle.center

        # Circle points
        p0 = factory.addPoint(*center.coord, meshSize=circle.mesh_size)  # center
        p1 = factory.addPoint(*circle.pt1.coord, meshSize=circle.mesh_size)
        p2 = factory.addPoint(*circle.pt2.coord, meshSize=circle.mesh_size)
        p3 = factory.addPoint(*circle.pt3.coord, meshSize=circle.mesh_size)
        p4 = factory.addPoint(*circle.pt4.coord, meshSize=circle.mesh_size)
        points = [p1, p2, p3, p4]

        # Circle arcs
        l1 = factory.addCircleArc(p1, p0, p2)
        l2 = factory.addCircleArc(p2, p0, p3)
        l3 = factory.addCircleArc(p3, p0, p4)
        l4 = factory.addCircleArc(p4, p0, p1)
        lines = [l1, l2, l3, l4]

        # Here we remove the point from the center of the circle
        # VERY IMPORTANT otherwise the point remains at the center of the circle.
        # We don't want any points not attached to the mesh
        factory.remove([(0, p0)], False)

        loop = factory.addCurveLoop([l1, l2, l3, l4])

        return loop, lines, points

    def _Create_Domain(self, domain: Domain) -> tuple[int, list[int], list[int]]:
        """Creates a loop with a domain object.\n
        returns loop, lines, points
        """
        pt1 = domain.pt1
        pt2 = domain.pt2
        mS = domain.mesh_size

        factory = self._factory

        p1 = factory.addPoint(pt1.x, pt1.y, pt1.z, mS)
        p2 = factory.addPoint(pt2.x, pt1.y, pt1.z, mS)
        p3 = factory.addPoint(pt2.x, pt2.y, pt1.z, mS)
        p4 = factory.addPoint(pt1.x, pt2.y, pt1.z, mS)
        points = [p1, p2, p3, p4]

        l1 = factory.addLine(p1, p2)
        l2 = factory.addLine(p2, p3)
        l3 = factory.addLine(p3, p4)
        l4 = factory.addLine(p4, p1)
        lines = [l1, l2, l3, l4]

        loop = factory.addCurveLoop(lines)

        return loop, lines, points

    def _Surface_From_Loops(self, loops: list[int]) -> int:
        """Creates a gmsh surface with a gmsh loop (must be a plane surface).\n
        returns surface
        """
        # must form a plane surface
        surface = self._factory.addPlaneSurface(loops)

        return surface

    def _Surfaces(
        self,
        contour: GeomCompatible,
        inclusions: list[GeomCompatible] | None = None,
    ) -> tuple[list[int], list[int], list[int]]:
        """Creates gmsh surfaces (pure geometry — no transfinite settings).\n
        They must be plane surfaces otherwise you must use 'factory.addSurfaceFilling' function.\n
        returns surfaces, lines, points.

        Parameters
        ----------
        contour : Domain | Circle | Points | Contour
            the object that creates the surface area
        inclusions : list[Domain | Circle | Points | Contour]
            hollow or filled objects contained in the contour surface.\n
            CAUTION: all inclusions must be contained within the contour and must not intersect.
        """

        if inclusions is None:
            inclusions = []
        assert isinstance(contour, _Geom), "The contour must be a geometric object."
        assert isinstance(inclusions, Iterable), (
            "inclusions must be a list of geometric objects."
        )

        self._geoms.append(contour)
        self._geoms.extend(inclusions)

        factory = self._factory

        # Create a contour surface
        loopContour, lines, points = self._Loop_From_Geom(contour)  # type: ignore

        # Create all hollow and filled loops associated with inclusions
        hollowLoops, filledLoops = self.__Get_hollow_And_filled_Loops(inclusions)

        loops = [loopContour]  # contour loop
        loops.extend(hollowLoops)  # Hollow loops
        loops.extend(filledLoops)  # Filled loops

        surfaces = [self._Surface_From_Loops(loops)]  # first surface
        [
            surfaces.append(factory.addPlaneSurface([loop]))  # type: ignore [func-returns-value]
            for loop in filledLoops
        ]  # Adds filled surfaces

        return surfaces, lines, points

    def _Surfaces_Organize(
        self,
        surfaces: list[int],
        elemType: ElemType,
        isOrganised: bool = False,
        numElems: _types.Numbers | None = None,
    ) -> None:
        """Organizes surfaces.

        Parameters
        ----------
        surfaces : list[int]
            list of gmsh surfaces
        elemType : ElemType
            element type
        isOrganised : bool, optional
            the mesh is organized, by default False
        numElems : _types.Numbers, optional
            number of elements per line, by default []
        """

        if numElems is None:
            numElems = []
        self._Synchronize()  # mandatory

        setRecombine = elemType.startswith(("QUAD", "HEXA"))

        for surf in surfaces:
            lines = gmsh.model.getBoundary([(2, surf)])
            if len(lines) == len(numElems):
                [
                    gmsh.model.mesh.setTransfiniteCurve(line[1], int(num + 1))
                    for line, num in zip(lines, numElems)
                ]

            if isOrganised:
                if len(lines) in [3, 4]:
                    # only works if the surface is formed by 3 or 4 lines
                    gmsh.model.mesh.setTransfiniteSurface(surf)

            if setRecombine:
                # see https://onelab.info/pipermail/gmsh/2010/005359.html
                gmsh.model.mesh.setRecombine(2, surf)

    def _Additional_Surfaces(
        self,
        dim: int,
        surfaces: list[GeomCompatible],
    ) -> None:
        """Adds surfaces to existing dim entities. Tip: if the mesh is not well
        generated, you can also give the inclusions.

        Parameters
        ----------
        dim : int
            dimension (dim >= 2)
        surfaces : list[Domain | Circle | Points | Contour]
            surfaces
        """

        assert isinstance(surfaces, Iterable), (
            "surfaces must be a list of geometric objects."
        )

        assert dim >= 2

        self._geoms.extend(surfaces)

        factory = self._factory

        list_surface: list[_Geom] = []
        for surface in surfaces:
            assert isinstance(surface, _Geom)
            if surface.is_filled:
                # first create a hollow surface with cut
                # then add the surface
                newSurf = surface.copy()
                newSurf.is_filled = False
                list_surface.append(newSurf)
            list_surface.append(surface)

        for surface in list_surface:
            oldEntities = factory.getEntities(dim)  # type: ignore
            newSurfaces, _, _ = self._Surfaces(surface, [])
            newEntities = [(2, surf) for surf in newSurfaces]

            if not surface.is_filled:
                factory.cut(oldEntities, newEntities)
            else:
                factory.fragment(oldEntities, newEntities, False, True)

    def _Organise_Surfaces(
        self,
        elemType: ElemType,
        isOrganised: bool,
        meshSize: float,
    ) -> None:
        """Applies transfinite settings to every final 2D entity.

        Counts are decided per curve: curves that must share one are grouped, then each group takes the count of its coarsest member. `meshSize == 0` means "no user sizing", so transfinite is skipped.
        """
        self._Synchronize()  # mandatory

        factory = self._factory
        setRecombine = elemType.startswith(("QUAD", "HEXA"))

        dict_surf_lines: dict[int, list[int]] = {}
        # gmsh returns boundary curves sorted by tag, not in cyclic order
        list_ordered: list[list[int]] = []
        for _, surf in factory.getEntities(2):  # type: ignore
            lines = [abs(tag) for _, tag in gmsh.model.getBoundary([(2, surf)])]
            dict_surf_lines[surf] = lines
            ordered = self._Cyclic_Boundary_Order(lines)
            if ordered is not None:
                list_ordered.append(ordered)

        if isOrganised:
            merged = _Group_opposite_sides(list_ordered)
            # a curve on no pairable surface is a group of its own
            groups = {
                line: merged.get(line, line)
                for lines in dict_surf_lines.values()
                for line in lines
            }

            dict_curve_geom = self._Geoms_From_Curves()

            groupCount: dict[int, int] = {}
            for line in groups:
                # a curve takes its own geom's size; endpoints are shared between edges
                geom = dict_curve_geom.get(line)
                if geom is not None and geom.mesh_size > 0:
                    size = geom.mesh_size
                else:
                    points = gmsh.model.getBoundary([(1, line)])  # entities
                    sizes = np.append(gmsh.model.mesh.getSizes(points), meshSize)
                    sizes = sizes[sizes > 0]
                    size = sizes.min() if sizes.size > 0 else 0.0

                if size > 0:
                    length = gmsh.model.occ.getMass(1, line)
                    count = max(round(length / size) + 1, 2)  # 1 node is not a curve
                else:
                    count = 0
                group = groups[line]
                groupCount[group] = min(groupCount.get(group, count), count)

            for line, group in groups.items():
                if groupCount[group] > 0:
                    gmsh.model.mesh.setTransfiniteCurve(line, groupCount[group])

        for surf, lines in dict_surf_lines.items():
            # Mark the surface transfinite even when meshSize == 0: gmsh
            # auto-fills curve counts from CharacteristicLength, and the
            # transfinite algorithm produces a clean quad layout (required
            # so HEXA extrusion doesn't get mixed prisms/hexes).
            if isOrganised and len(lines) in [3, 4]:
                gmsh.model.mesh.setTransfiniteSurface(surf)

            if setRecombine:
                gmsh.model.mesh.setRecombine(2, surf)

    def _Geoms_From_Curves(self) -> dict[int, _Geom]:
        """Maps every gmsh curve back to the geom object it came from.

        Tags cannot carry it: `occ.fragment` renumbers curves it was never handed. Each curve is instead probed at its parametric midpoint and given to the first geom containing it, which holds whatever the booleans did to the tags.
        """

        self._Synchronize()

        curves = [tag for _, tag in gmsh.model.getEntities(1)]
        references = [
            reference
            for geom in dict.fromkeys(self._geoms)
            if isinstance(geom, _Geom)
            for reference in self.__References(geom, geom, False)
        ]
        if len(curves) == 0 or len(references) == 0:
            return {}

        probes = np.asarray([self.__Curve_Midpoint(tag) for tag in curves])
        bbox = np.asarray(gmsh.model.getBoundingBox(-1, -1))
        # only absorbs the round-trip through gmsh; a geom that cannot answer exactly
        # widens it itself, see `_Geom.contains`
        tol = 1e-9 * float(np.linalg.norm(bbox[3:] - bbox[:3]))

        dict_geom: dict[int, _Geom] = {}
        for geom, owner in references:  # on an overlap the first geom given wins
            for c in np.flatnonzero(geom.contains(probes, tol)):
                dict_geom.setdefault(curves[c], owner)

        return dict_geom

    @staticmethod
    def __Curve_Midpoint(tag: int) -> _types.FloatArray:
        """Returns a point lying on the curve."""
        tMin, tMax = gmsh.model.getParametrizationBounds(1, tag)
        return np.asarray(gmsh.model.getValue(1, tag, [(tMin[0] + tMax[0]) / 2]))

    def __References(
        self, geom: _Geom, owner: _Geom, isEdge: bool
    ) -> list[tuple[_Geom, _Geom]]:
        """Breaks `geom` into its elementary edges, each paired with the geom its curves are attributed to.

        An edge with its own `meshSize` outranks the contour it belongs to, which is what lets an edge be sized independently.
        """

        # a Points is a contour on its own, a spline as a contour edge. The edges of that
        # contour are synthesized rather than given by the caller, so they carry a copy of
        # the geom's own size and must not outrank it — the caller gets its object back.
        if not isEdge and isinstance(geom, (Domain, Circle, Points)):
            return [(edge, owner) for edge in geom.get_contour().geoms]

        if isinstance(geom, Contour):
            return [
                reference
                for edge in geom.geoms
                for reference in self.__References(
                    edge, edge if edge.mesh_size > 0 else owner, True
                )
            ]

        return [(geom, owner)]

    def _Cyclic_Boundary_Order(self, line_tags: list[int]) -> list[int] | None:
        """Returns line_tags in cyclic order around the boundary, or None when they do not form a single closed loop (e.g. several holes)."""
        if len(line_tags) <= 2:
            return list(line_tags)

        endpoints: dict[int, list[int]] = {}
        for ln in line_tags:
            pts = gmsh.model.getBoundary([(1, ln)], oriented=False, combined=False)
            endpoints[ln] = [p[1] for p in pts]

        ordered = [line_tags[0]]
        if len(endpoints[line_tags[0]]) != 2:
            return None
        pivot = endpoints[line_tags[0]][1]

        while len(ordered) < len(line_tags):
            for ln in line_tags:
                if ln in ordered:
                    continue
                if pivot in endpoints[ln]:
                    ordered.append(ln)
                    pivot = next(p for p in endpoints[ln] if p != pivot)
                    break
            else:
                return None  # broken / disjoint loop

        return ordered

    def _Additional_Lines(self, dim: int, lines: list[Line | CircleArc]) -> None:
        """Adds lines to existing dim entities. WARNING: lines must be within the domain.

        Parameters
        ----------
        dim : int
            dimension (dim >= 1)
        lines : list[Line | CircleArc]
            lines
        """

        assert dim >= 1

        self._geoms.extend(lines)

        factory = self._factory

        for line in lines:
            oldEntities = factory.getEntities(dim)  # type: ignore
            geom_line = self._Create_Lines(line, line.pt1, line.pt2)[0]
            factory.fragment(oldEntities, [(1, geom_line)], False, True)

    def _Additional_Points(
        self, dim: int, points: list[Point], meshSize: float = 0.0
    ) -> None:
        """Adds points to existing dim entities. WARNING points must be within the domain.

        Parameters
        ----------
        dim : int
            dimension (dim >= 1)
        points : list[Point]
            points
        meshSize : float
            meshSize
        """

        assert dim >= 1

        self._geoms.extend(points)

        factory = self._factory

        oldEntities = factory.getEntities(dim)  # type: ignore

        list_point: list[int] = []
        for point in points:
            if isinstance(point, Point):  # type: ignore
                p = factory.addPoint(*point.coord, meshSize=meshSize)
            else:
                raise Exception("You need to give a list of point.")
            list_point.append(p)

        if len(points) > 0:
            self._Synchronize()
            factory.fragment(
                oldEntities, [(0, point) for point in list_point], False, True
            )

    def _Spline_From_Points(self, points: "Points") -> tuple[int, list[int]]:
        """Creates a gmsh spline from points.\n
        returns spline, points"""

        meshSize = points.mesh_size
        gmshPoints = [
            self._factory.addPoint(*p.coord, meshSize=meshSize) for p in points.points
        ]

        spline = self._factory.addSpline(gmshPoints)
        # remove all points except the first and the last points
        self._factory.remove([(0, p) for p in gmshPoints[1:-1]])

        # get first and last points
        list_point: list[int] = [gmshPoints[0], gmshPoints[-1]]

        return spline, list_point

    __dict_name_dim = {0: "P", 1: "L", 2: "S", 3: "V"}

    def _Set_PhysicalGroups(
        self,
        setPoints: bool = True,
        setLines: bool = True,
        setSurfaces: bool = True,
        setVolumes: bool = True,
    ) -> None:
        """Creates physical groups based on created entities."""

        self._Synchronize()  # mandatory

        entities = np.asarray(gmsh.model.getEntities(), dtype=int)

        if entities.size == 0:
            return

        listDim: list[int] = []
        if setPoints:
            listDim.append(0)
        if setLines:
            listDim.append(1)
        if setSurfaces:
            listDim.append(2)
        if setVolumes:
            listDim.append(3)

        def _addPhysicalGroup(dim: int, tag: int, t: int) -> None:
            name = f"{self.__dict_name_dim[dim]}{t}"
            gmsh.model.addPhysicalGroup(dim, [tag], name=name)

        for dim in listDim:
            idx = entities[:, 0] == dim
            tags = entities[idx, 1]
            [_addPhysicalGroup(dim, tag, t) for t, tag in enumerate(tags)]  # type: ignore [func-returns-value]

    def _Extrude(
        self,
        surfaces: list[int],
        extrude: _types.Coords = (0, 0, 1),
        elemType: ElemType = ElemType.TETRA4,
        layers: list[int] | None = None,
    ) -> list[tuple[int, int]]:
        """Extrudes gmsh surfaces and returns extruded entities.

        Parameters
        ----------
        surfaces : list[int]
            gmsh surfaces
        extrude : _types.Coords, optional
            extrusion vector, by default [0,0,1]
        elemType : ElemType, optional
            element type used, by default "TETRA4"
        layers : list[int], optional
            layers in the extrusion, by default []
        """

        if layers is None:
            layers = []
        factory = self._factory

        extruEntities = []

        if isinstance(layers, int):
            layers = [layers]

        if "TETRA" in elemType:
            recombine = False
        else:
            recombine = True
            if len(layers) == 0:
                layers = [1]

        entites = [(2, surf) for surf in surfaces]
        extru = factory.extrude(
            entites, *extrude, recombine=recombine, numElements=layers
        )
        extruEntities.extend(extru)

        return extruEntities

    def _Revolve(
        self,
        surfaces: list[int],
        point: _types.Coords,
        direction: _types.Coords,
        angle: float = 360.0,
        elemType: ElemType = ElemType.TETRA4,
        layers: list[int] | None = None,
    ) -> list[tuple[int, int]]:
        """Revolves gmsh surfaces and returns revolved entities.

        Parameters
        ----------
        surfaces : list[int]
            gmsh surfaces
        point : _types.Coords
            point on the rotation axis
        direction : _types.Coords
            direction of the rotation axis
        angle: float, optional
            rotation angle in deg, by default 360.0
        elemType : ElemType, optional
            element type used
        layers : list[int], optional
            layers in the rotation, by default [30]
        """

        if layers is None:
            layers = [30]
        factory = self._factory

        angle = angle * np.pi / 180

        angleIs2PI = np.abs(angle) == 2 * np.pi

        if angleIs2PI:
            angle = angle / 2
            layers = [layer // 2 for layer in layers]

        revolEntities = []

        if "TETRA" in elemType:
            recombine = False
        else:
            recombine = True
            if len(layers) == 0:
                layers = [3]

        entities = [(2, s) for s in surfaces]

        p0 = as_coords(point)
        a0 = normalize(as_coords(direction))

        # Create new entites
        revol = factory.revolve(entities, *p0, *a0, angle, layers, recombine=recombine)  # type: ignore
        revolEntities.extend(revol)

        if angleIs2PI:
            revol = factory.revolve(
                entities,
                *p0,
                *a0,
                -angle,
                layers,
                recombine=recombine,  # type: ignore
            )
            revolEntities.extend(revol)

        return revolEntities

    def _Linking_Surfaces(
        self,
        lines1: list[int],
        points1: list[int],
        lines2: list[int],
        points2: list[int],
        linkingLines: list[int],
        elemType: ElemType,
        nLayers: int = 0,
        listPoints: list[list[Point]] | None = None,
    ):
        """Creates linking surfaces based on lines and linkingLines.\n
        return linkingSurfaces.
        """

        # check that the given entities are linkable
        if listPoints is None:
            listPoints = []
        assert len(lines1) == len(lines2), "Must provide same number of lines."
        nP, nL = len(points1), len(lines1)
        assert nP == nL, "Must provide the same number of points as lines."

        nLayers = int(nLayers)

        factory = self._factory

        linkingSurfaces: list[int] = []
        list_corners: list[tuple[int, int, int, int]] = []

        for i in range(nP):
            j = i + 1 if i + 1 < nP else 0

            # get the lines to construct the surfaces
            l1 = lines1[i]
            l2 = linkingLines[j]
            l3 = lines2[i]
            l4 = linkingLines[i]
            # get the points of the surface
            p1, p2 = points1[i], points1[j]
            p3, p4 = points2[i], points2[j]
            list_corners.append((p1, p2, p3, p4))
            # loop to create the surface (- are optionnal)
            loop = factory.addCurveLoop([l1, l2, -l3, -l4])
            # create the surface and add it to linking surfaces
            if len(listPoints) == 0:
                surf = factory.addSurfaceFilling(loop)
            else:
                pointTags = [factory.addPoint(*p.coord) for p in listPoints[i]]
                surf = factory.addSurfaceFilling(loop, pointTags=pointTags)  # type: ignore
                factory.remove([(0, p) for p in pointTags])
            linkingSurfaces.append(surf)

        assert len(list_corners) == len(linkingSurfaces)

        if nLayers > 0:
            self._Synchronize()

            useRecombine = "HEXA" in elemType or "PRISM" in elemType

            # organize the transfinite lines
            [
                gmsh.model.mesh.setTransfiniteCurve(linkingLine, nLayers + 1)
                for linkingLine in linkingLines
            ]

            # surf must be transfinite to have a strucutred surfaces during the extrusion
            for surf, corners in zip(linkingSurfaces, list_corners):
                gmsh.model.mesh.setTransfiniteSurface(surf, cornerTags=corners)

                if useRecombine:
                    # must recombine the surface in case we use PRISM or HEXA elements
                    gmsh.model.mesh.setRecombine(2, surf)

        return linkingSurfaces

    def _Link_Contours(
        self,
        contour1: Contour,
        contour2: Contour,
        elemType: ElemType,
        nLayers: int = 0,
        numElems: list[int] | None = None,
    ) -> list[tuple[int, int]]:
        """Links 2 contours and create a volume.\n
        Contours must be connectable, i.e. they must have the same number of points and lines.

        Parameters
        ----------
        contour1 : Contour
            the first contour
        contour2 : Contour
            the second contour
        elemType : ElemType
            element type used
        nLayers : int, optional
            number of layers joining the contours, by default 0
        numElems : list[int], optional
            number of elements for each lines in contour, by default []

        Returns
        -------
        list[tuple[int, int]]
            created entities
        """

        if numElems is None:
            numElems = []
        tic = Tic()

        self._geoms.extend([contour1, contour2])

        factory = self._factory

        # specify whether contour surfaces can be organized
        canBeOrganised = len(contour1.geoms) == 4
        if not canBeOrganised:
            terminal.print_error(
                "Caution! We recommend handling surfaces with 3 or 4 corners."
            )
        # specify if it is necessary to recombine bonding surfaces
        useTransfinite = ("HEXA" in elemType or "PRISM" in elemType) and len(
            contour1.geoms
        ) in [3, 4]

        # construct loops, lines and points for contour1 and contour2
        loop1, lines1, points1 = self._Loop_From_Geom(contour1)
        loop2, lines2, points2 = self._Loop_From_Geom(contour2)

        surf1 = factory.addSurfaceFilling(loop1)  # here we dont use self._Surfaces()
        surf2 = factory.addSurfaceFilling(loop2)

        # organize the mesh generation
        if useTransfinite:
            if len(numElems) == 0:
                numElems = [
                    int(geom.length / geom.mesh_size) for geom in contour1.geoms
                ]
                assert len(numElems) == len(lines1)
        # Here, the following function will synchronize the created entities
        self._Surfaces_Organize([surf1, surf2], elemType, canBeOrganised, numElems)

        # create link between every points belonging to points1 and points2
        linkingLines: list[int] = [
            factory.addLine(pi, pj) for pi, pj in zip(points1, points2)
        ]

        linkingSurfaces = self._Linking_Surfaces(
            lines1, points1, lines2, points2, linkingLines, elemType, nLayers
        )

        # append entities together
        points = [*points1, *points2]
        lines = [*lines1, *lines2, *linkingLines]
        surfaces = [surf1, surf2, *linkingSurfaces]

        shell = factory.addSurfaceLoop(surfaces)
        factory.addVolume([shell])

        if useTransfinite:
            self._Synchronize()
            gmsh.model.mesh.setTransfiniteVolume(shell, points)

        tic.tac("Mesh", "Link contours", self.__verbosity)

        # get entities
        entities = self.Get_Entities(points, lines, surfaces, [shell])

        return entities

    @staticmethod
    def Get_Entities(
        points=None, lines=None, surfaces=None, volumes=None
    ) -> list[tuple[int, int]]:
        """Get entities from from points, lines, surfaces and volumes tags"""
        if points is None:
            points = []
        if lines is None:
            lines = []
        if surfaces is None:
            surfaces = []
        if volumes is None:
            volumes = []
        entities = []
        entities.extend([(0, point) for point in points])
        entities.extend([(1, line) for line in lines])
        entities.extend([(2, surface) for surface in surfaces])
        entities.extend([(3, volume) for volume in volumes])
        return entities

    def Mesh_Import_mesh(
        self,
        mesh: str,
        setPhysicalGroupsFromEntities=True,
        meshOrder: int = None,
        coef=1.0,
    ) -> Mesh:
        """Creates the mesh from an .msh file.

        Parameters
        ----------
        mesh : str
            .msh file
        setPhysicalGroupsFromEntities : bool, optional
            reconstruct physical groups from gmsh entities, by default True.
            Each entity becomes a physical group named ``f"{P|L|S|V}{tag}"`` where ``tag`` is the entity's own gmsh tag (so a volume entity with tag 3 becomes ``"V3"``). Existing physical-group names are preserved.
        meshOrder : int, optional
            mesh order to use in `gmsh.model.mesh.setOrder(meshOrder)``, by default None
        coef : float, optional
            coef applied to the node coordinates, by default 1.0

        Returns
        -------
        Mesh
            Created mesh
        """

        self._Init_gmsh()

        tic = Tic()

        gmsh.open(mesh)

        if meshOrder is not None:
            gmsh.model.mesh.setOrder(meshOrder)

        tic.tac("Mesh", "Mesh import", self.__verbosity)

        if setPhysicalGroupsFromEntities:
            existing_names = {
                gmsh.model.getPhysicalName(dim, tag)
                for dim, tag in gmsh.model.getPhysicalGroups()
            }
            for dim, tag in gmsh.model.getEntities():
                name = f"{self.__dict_name_dim[dim]}{tag}"
                if name in existing_names:
                    continue
                gmsh.model.addPhysicalGroup(dim, [tag], name=name)

        return self._Mesh_Get_Mesh(coef)

    def Mesh_Import_part(
        self,
        file: str,
        dim: int,
        meshSize=0.0,
        elemType: ElemType | None = None,
        refineGeoms=None,
        path="",
    ) -> Mesh:
        """Creates the mesh from .stp or .igs files.\n
        You can only use triangles or tetrahedrons.

        Parameters
        ----------
        file : str
            .stp or .igs files.\n
            Note that for igs files, entities cannot be recovered.
        meshSize : float, optional
            mesh size, by default 0.0
        elemType : ElemType, optional
            element type, by default "TRI3" or "TETRA4" depending on dim.
        refineGeoms : list[Domain|Circle|str]
            geometric objects to refine the mesh
        path : str, optional
            path used to save the meshfile, by default "" does not save the mesh

        Returns
        -------
        Mesh
            Created mesh
        """

        # Allow other meshes -> this seems impossible - you have to create the mesh using gmsh to control the type of element.

        if refineGeoms is None:
            refineGeoms = [None]
        __doesNotWork = [
            ElemType.HEXA8.name,
            ElemType.HEXA20.name,
            ElemType.PRISM6.name,
            ElemType.PRISM15.name,
        ]  # keep .name to improve error display
        if elemType is None:
            elemType = ElemType.TRI3 if dim == 2 else ElemType.TETRA4
        elif elemType in __doesNotWork:
            from ..utilities.terminal import print_error as MyPrintError

            MyPrintError(
                f"It is not possible to mesh an imported part with the following elements: {__doesNotWork}"
            )
            elemType = (
                ElemType.TETRA4
                if elemType in [ElemType.HEXA8, ElemType.HEXA20]
                else ElemType.TETRA10
            )
            MyPrintError(f"\nThe part will be meshed with {elemType} elements.")

        self._Init_gmsh()  # Only work with occ !! Do not change

        assert meshSize >= 0.0, "Must be greater than or equal to 0."
        self.__CheckType(dim, elemType)

        tic = Tic()

        factory = self._factory

        if ".stp" in file or ".igs" in file:
            factory.importShapes(file)  # type: ignore
        else:
            print("Must be a .stp or .igs file")

        if meshSize > 0:
            self.Set_meshSize(meshSize)

        self._Mesh_Refine(refineGeoms, meshSize)

        self._Set_PhysicalGroups(
            setPoints=False, setLines=True, setSurfaces=True, setVolumes=False
        )

        gmsh.option.setNumber("Mesh.MeshSizeMin", meshSize)
        gmsh.option.setNumber("Mesh.MeshSizeMax", meshSize)

        tic.tac("Mesh", "File import", self.__verbosity)

        self._Mesh_Generate(dim, elemType, path=path)

        return self._Mesh_Get_Mesh()

    @singledispatchmethod
    def __Create_crack(
        self, geom: _Geom
    ) -> tuple[
        list[int], list[int], list[int], list[int], list[int], list[int], list[int]
    ]:
        """Creates the crack in gmsh.\n
        returns surfaces, lines, points, cracks_2d, cracks_1d, openLines, openPoints
        """
        raise TypeError(
            f"A crack cannot be a {type(geom).__name__}: "
            "must be a Line, Points, a CircleArc or a Contour."
        )

    @__Create_crack.register(Line)
    def __Crack_From_Line(self, crack: Line):
        # 1D CRACK
        factory = self._factory

        # Create points
        pt1 = crack.pt1
        p1 = factory.addPoint(pt1.x, pt1.y, pt1.z, crack.mesh_size)
        pt2 = crack.pt2
        p2 = factory.addPoint(pt2.x, pt2.y, pt2.z, crack.mesh_size)
        points = [p1, p2]

        # Create lines
        line = factory.addLine(p1, p2)
        lines = [line]

        cracks_1d = None
        openLines = None
        openPoints = None

        if crack.is_open:
            cracks_1d = lines
            openPoints = []
            if pt1.is_open:
                openPoints.append(p1)
            if pt2.is_open:
                openPoints.append(p2)

        return None, lines, points, None, cracks_1d, openLines, openPoints

    @__Create_crack.register(Points)
    def __Crack_From_Points(self, crack: Points):
        # 1D CRACK
        # create lines and points
        loop, lines, points, openLns, openPts = self._Create_Contour(
            crack.get_contour()
        )

        # remove the last line
        self._factory.remove([(1, loop), (1, lines[-1])])
        lines = lines[:-1]

        cracks_1d = None
        openLines = None
        openPoints = None

        if crack.is_open:
            cracks_1d = lines
            openLines = openLns
            openPoints = openPts

        return None, lines, points, None, cracks_1d, openLines, openPoints

    @__Create_crack.register(CircleArc)
    def __Crack_From_CircleArc(self, crack: CircleArc):
        # 1D CRACK
        factory = self._factory

        # create points
        pC = factory.addPoint(*crack.center.coord, meshSize=crack.mesh_size)
        p1 = factory.addPoint(*crack.pt1.coord, meshSize=crack.mesh_size)
        p2 = factory.addPoint(*crack.pt2.coord, meshSize=crack.mesh_size)
        p3 = factory.addPoint(*crack.pt3.coord, meshSize=crack.mesh_size)
        points = [p1, p2, p3]

        # create lines
        line1 = factory.addCircleArc(p1, pC, p3)
        line2 = factory.addCircleArc(p3, pC, p2)
        lines = [line1, line2]

        cracks_1d = None
        openLines = None
        openPoints = None

        if crack.is_open:
            cracks_1d = lines
            openPoints = []
            if crack.pt1.is_open:
                openPoints.append(p1)
            if crack.pt2.is_open:
                openPoints.append(p2)
            if crack.pt3.is_open:
                openPoints.append(p3)

        factory.remove([(0, pC)], False)

        return None, lines, points, None, cracks_1d, openLines, openPoints

    @__Create_crack.register(Contour)
    def __Crack_From_Contour(self, crack: Contour):
        # 2D CRACK
        # get lines and points
        loop, lines, points, openLns, openPts = self._Create_Contour(crack)

        # create surfaces
        try:
            surf = self._Surface_From_Loops([loop])
        except Exception:
            surf = self._factory.addSurfaceFilling(loop)
        surfaces = [surf]

        cracks_2d = None
        openLines = None
        openPoints = None

        if crack.is_open:
            cracks_2d = surfaces
            openLines = openLns
            openPoints = openPts

        return surfaces, lines, points, cracks_2d, None, openLines, openPoints

    def _Cracks_SetPhysicalGroups(
        self, cracks: list[CrackCompatible], entities: list[tuple]
    ) -> tuple[int | None, int | None, int | None, int | None]:
        """Creates physical groups for cracks embeded in existing gmsh entities.\n
        returns crackLines, crackSurfaces, openPoints, openLines
        """

        assert isinstance(cracks, Iterable), (
            "cracks must be a list of geometric objects."
        )

        self._geoms.extend(cracks)

        factory = self._factory

        if len(cracks) == 0:
            return None, None, None, None  # type: ignore [return-value]

        # lists containing open entities
        cracks_1D = []
        cracks_0D_open = []
        cracks_2D = []
        cracks_1D_open = []

        entities_0D = []
        entities_1D = []
        entities_2D = []

        for crack in cracks:
            (
                surfaces,
                lines,
                points,
                new_cracks_2d,
                new_cracks_1d,
                crackOpenLines,
                crackOpenPoints,
            ) = self.__Create_crack(crack)

            # add entities
            if surfaces is not None:
                entities_2D.extend(surfaces)
            if lines is not None:
                entities_1D.extend(lines)
            if points is not None:
                entities_0D.extend(points)

            # add cracks
            if new_cracks_2d is not None:
                cracks_2D.extend(new_cracks_2d)
            if new_cracks_1d is not None:
                cracks_1D.extend(new_cracks_1d)

            # add open lines and points
            if crackOpenLines is not None:
                cracks_1D_open.extend(crackOpenLines)
            if crackOpenPoints is not None:
                cracks_0D_open.extend(crackOpenPoints)

        newEntities = [(0, point) for point in entities_0D]
        newEntities.extend([(1, line) for line in entities_1D])
        newEntities.extend([(2, surf) for surf in entities_2D])

        if factory == gmsh.model.occ:
            o, m = gmsh.model.occ.fragment(entities, newEntities, removeTool=False)

        self._Synchronize()  # mandatory

        crackLines: int | None = (
            gmsh.model.addPhysicalGroup(1, cracks_1D) if len(cracks_1D) > 0 else None
        )
        crackSurfaces: int | None = (
            gmsh.model.addPhysicalGroup(2, cracks_2D) if len(cracks_2D) > 0 else None
        )

        openPoints: int | None = (
            gmsh.model.addPhysicalGroup(0, cracks_0D_open)
            if len(cracks_0D_open) > 0
            else None
        )
        openLines: int | None = (
            gmsh.model.addPhysicalGroup(1, cracks_1D_open)
            if len(cracks_1D_open) > 0
            else None
        )

        return crackLines, crackSurfaces, openPoints, openLines

    @_raises_mesh_error
    def Mesh_1D(
        self,
        lines: ContourCompatible | Contour | list,
        elemType: ElemType = ElemType.SEG2,
        additionalPoints: list[Point] | None = None,
        path: str = "",
    ) -> Mesh:
        """Creates a 1D mesh from lines.

        Parameters
        ----------
        lines : Line | CircleArc | Points | Contour | list
            geom objects meshed as curves. A Contour is meshed as the geoms it is made of.
        elemType : ElemType, optional
            element type, by default "SEG2" ["SEG2", "SEG3", "SEG4", "SEG5"]
        additionalPoints : list[Point]
            additional points that will be added to the mesh. WARNING: points must be on the lines.
        path : str, optional
            path used to save the meshfile, by default "" does not save the mesh

        Returns
        -------
        Mesh
            Created mesh
        """

        if additionalPoints is None:
            additionalPoints = []
        if isinstance(lines, _Geom):
            lines = [lines]
        assert isinstance(lines, Iterable), "lines must be a list of geometric objects."

        geoms: list[ContourCompatible] = []
        for line in lines:
            geoms.extend(line.geoms if isinstance(line, Contour) else [line])
        assert all(isinstance(geom, (Line, CircleArc, Points)) for geom in geoms), (
            "lines must be Line, CircleArc, Points or Contour objects."
        )

        self._Init_gmsh()
        self.__CheckType(1, elemType)

        tic = Tic()

        self._geoms.extend(geoms)

        factory = self._factory

        for geom in geoms:
            p1 = factory.addPoint(*geom.pt1.coord, meshSize=geom.mesh_size)
            p2 = factory.addPoint(*geom.pt2.coord, meshSize=geom.mesh_size)
            self._Create_Lines(geom, p1, p2)

        meshSizes = [geom.mesh_size for geom in geoms if geom.mesh_size > 0]
        self._Additional_Points(1, additionalPoints, min(meshSizes, default=0.0))

        # lines must be tagged like the surfaces and volumes of the other mesh
        # methods: untagged elements are dropped by the exporters (Ensight)
        self._Set_PhysicalGroups()

        tic.tac("Mesh", "Geometry", self.__verbosity)

        self._Mesh_Generate(1, elemType, path=path)

        return self._Mesh_Get_Mesh()

    def Mesh_Beams(
        self,
        beams: list["_Beam"],  # type: ignore
        elemType=ElemType.SEG3,
        additionalPoints: list[Point] | None = None,
        path: str = "",
    ) -> Mesh:
        """Creates a beam mesh.

        Parameters
        ----------
        beams : list[_Beam]
            list of Beams
        elemType : ElemType, optional
            element type, by default "SEG3" ["SEG2", "SEG3", "SEG4", "SEG5"]
        additionalPoints : list[Point]
            additional points that will be added to the mesh. WARNING: points must be within the domain.
        path : str, optional
            path used to save the meshfile, by default "" does not save the mesh

        Returns
        -------
        Mesh
            Created mesh
        """

        if additionalPoints is None:
            additionalPoints = []
        assert isinstance(beams, Collection), "beams must be a list of beams."

        mesh = self.Mesh_1D(
            [beam.line for beam in beams], elemType, additionalPoints, path
        )

        for beam in beams:
            nodes = mesh.Nodes_Line(beam.line)
            for groupElem in mesh.Get_list_groupElem():
                groupElem.Set_Tag(nodes, beam.name)

        return mesh

    def __Get_hollow_And_filled_Loops(
        self, inclusions: list[_Geom]
    ) -> tuple[list[int], list[int]]:
        """Creates hollow and filled loops.

        Parameters
        ----------
        inclusions : Circle | Domain | Points | Contour
            geometric objects contained in the domain.

        Returns
        -------
        tuple[list[int], list[int]]
            created hollow and filled loops
        """
        hollowLoops = []
        filledLoops = []
        for objetGeom in inclusions:
            loop = self._Loop_From_Geom(objetGeom)[0]  # type: ignore

            if not objetGeom.is_filled:
                hollowLoops.append(loop)
            else:
                filledLoops.append(loop)

        return hollowLoops, filledLoops

    @_raises_mesh_error
    def Mesh_2D(
        self,
        contour: GeomCompatible,
        inclusions: list[GeomCompatible] | None = None,
        elemType: ElemType = ElemType.TRI3,
        cracks: list[CrackCompatible] | None = None,
        refineGeoms: list[RefineCompatible] | None = None,
        isOrganised=False,
        additionalSurfaces: list[GeomCompatible] | None = None,
        additionalLines: list[Line | CircleArc] | None = None,
        additionalPoints: list[Point] | None = None,
        path="",
    ) -> Mesh:
        """Creates a 2D mesh from a contour and inclusions that must form a closed plane surface.

        Parameters
        ----------
        contour : Domain | Circle | Points | Contour
            geom object
        inclusions : list[Domain | Circle | Points | Contour], optional
            list of hollow and filled geom objects inside the domain
        elemType : ElemType, optional
            element type, by default "TRI3" ["TRI3", "TRI6", "TRI10", "TRI15", "QUAD4", "QUAD8", "QUAD9"]
        cracks : list[Line | Points | Contour | CircleArc]
            list of geom object used to create open or closed cracks
        refineGeoms : list[Domain|Circle|str], optional
            list of geom object for mesh refinement, by default []
        isOrganised : bool, optional
            mesh is organized, by default False
        additionalSurfaces : list[Domain | Circle | Points | Contour]
            additional surfaces that will be added to or removed from the surfaces created by the contour and the inclusions. (e.g Domain, Circle, Contour, Points). Tip: if the mesh is not well generated, you can also give the inclusions.
        additionalLines : list[Line | CircleArc]
            additional lines that will be added to the surfaces created by the contour and the inclusions. (e.g Domain, Circle, Contour, Points). WARNING: lines must be within the domain.
        additionalPoints : list[Point]
            additional points that will be added to the surfaces created by the contour and the inclusions. WARNING: points must be within the domain.
        path : str, optional
            path used to save the meshfile, by default "" does not save the mesh

        Returns
        -------
        Mesh
            Created mesh
        """

        # this function only work for occ factory (# .fragment() & .getEntities())
        if inclusions is None:
            inclusions = []
        if cracks is None:
            cracks = []
        if refineGeoms is None:
            refineGeoms = []
        if additionalSurfaces is None:
            additionalSurfaces = []
        if additionalLines is None:
            additionalLines = []
        if additionalPoints is None:
            additionalPoints = []
        self._Init_gmsh("occ")
        self.__CheckType(2, elemType)

        tic = Tic()

        factory = self._factory

        self._Surfaces(contour, inclusions)
        self._Additional_Surfaces(2, additionalSurfaces)
        self._Additional_Lines(2, additionalLines)
        self._Additional_Points(2, additionalPoints, contour.mesh_size)

        # Recover 2D entities
        entities_2D = factory.getEntities(2)  # type: ignore

        # Crack creation
        crackLines, __, openPoints, __ = self._Cracks_SetPhysicalGroups(
            cracks, entities_2D
        )

        self._Organise_Surfaces(elemType, isOrganised, contour.mesh_size)

        self._Mesh_Refine(refineGeoms, contour.mesh_size)

        self._Set_PhysicalGroups()

        tic.tac("Mesh", "Geometry", self.__verbosity)

        self._Mesh_Generate(
            2, elemType, crackLines=crackLines, openPoints=openPoints, path=path
        )

        return self._Mesh_Get_Mesh()

    @_raises_mesh_error
    def Mesh_Extrude(
        self,
        contour: GeomCompatible,
        inclusions: list[GeomCompatible] | None = None,
        extrude: _types.Coords = (0, 0, 1),
        layers: list[int] | None = None,
        elemType: ElemType = ElemType.TETRA4,
        cracks: list[CrackCompatible] | None = None,
        refineGeoms: list[RefineCompatible] | None = None,
        isOrganised=False,
        additionalSurfaces: list[GeomCompatible] | None = None,
        additionalLines: list[Line | CircleArc] | None = None,
        additionalPoints: list[Point] | None = None,
        path="",
    ) -> Mesh:
        """Creates a 3D mesh by extruding a surface constructed from a contour and inclusions.

        Parameters
        ----------
        contour : Domain | Circle | Points | Contour
            geom object
        inclusions : list[Domain | Circle | Points | Contour], optional
            list of hollow and filled geom objects inside the domain
        extrude : Coords, optional
            extrusion vector, by default [0,0,1]
        layers : list[int], optional
            layers in the extrusion, by default []
        elemType : ElemType, optional
            element type, by default "TETRA4" ["TETRA4", "TETRA10", "HEXA8", "HEXA20", "HEXA27", "PRISM6", "PRISM15", "PRISM18"]
        cracks : list[Line | Points | Contour | CircleArc]
            list of geom object used to create open or closed cracks
        refineGeoms : list[Domain|Circle|str], optional
            list of geom object for mesh refinement, by default []
        isOrganised : bool, optional
            mesh is organized, by default False
        additionalSurfaces : list[Domain | Circle | Points | Contour]
            additional surfaces that will be added to or removed from the surfaces created by the contour and the inclusions. (e.g Domain, Circle, Contour, Points). Tip: if the mesh is not well generated, you can also give the inclusions.
        additionalLines : list[Line | CircleArc]
            additional lines that will be added to the surfaces created by the contour and the inclusions. (e.g Domain, Circle, Contour, Points). WARNING: lines must be within the domain.
        additionalPoints : list[Point]
            additional points that will be added to the surfaces created by the contour and the inclusions. WARNING: points must be within the domain.
        path : str, optional
            path used to save the meshfile, by default "" does not save the mesh

        Returns
        -------
        Mesh
            Created mesh
        """

        # this function only work for occ factory (# .fragment() & .getEntities())
        if inclusions is None:
            inclusions = []
        if layers is None:
            layers = []
        if cracks is None:
            cracks = []
        if refineGeoms is None:
            refineGeoms = []
        if additionalSurfaces is None:
            additionalSurfaces = []
        if additionalLines is None:
            additionalLines = []
        if additionalPoints is None:
            additionalPoints = []
        self._Init_gmsh()
        self.__CheckType(3, elemType)

        tic = Tic()

        factory = self._factory

        self._Surfaces(contour, inclusions)
        self._Additional_Surfaces(2, additionalSurfaces)
        self._Additional_Lines(2, additionalLines)
        self._Additional_Points(2, additionalPoints, contour.mesh_size)

        self._Organise_Surfaces(elemType, isOrganised, contour.mesh_size)

        # get created surfaces
        surfaces = [entity[1] for entity in factory.getEntities(2)]  # type: ignore

        self._Extrude(
            surfaces=surfaces, extrude=extrude, elemType=elemType, layers=layers
        )

        # get 3D entities
        entities_3D = factory.getEntities(3)  # type: ignore

        # create cracks
        crackLines, crackSurfaces, openPoints, openLines = (
            self._Cracks_SetPhysicalGroups(cracks, entities_3D)
        )

        self._Mesh_Refine(refineGeoms, contour.mesh_size, extrude=extrude)

        self._Set_PhysicalGroups()

        tic.tac("Mesh", "Geometry", self.__verbosity)

        self._Mesh_Generate(
            3,
            elemType,
            path=path,
            crackLines=crackLines,
            crackSurfaces=crackSurfaces,
            openPoints=openPoints,
            openLines=openLines,
        )

        return self._Mesh_Get_Mesh()

    @_raises_mesh_error
    def Mesh_Revolve(
        self,
        contour: GeomCompatible,
        inclusions: list[GeomCompatible],
        point: _types.Coords,
        direction: _types.Coords,
        angle=360,
        layers: list[int] | None = None,
        elemType: ElemType = ElemType.TETRA4,
        cracks: list[CrackCompatible] | None = None,
        refineGeoms: list[RefineCompatible] | None = None,
        isOrganised=False,
        additionalSurfaces: list[GeomCompatible] | None = None,
        additionalLines: list[Line | CircleArc] | None = None,
        additionalPoints: list[Point] | None = None,
        path="",
    ) -> Mesh:
        """Creates a 3D mesh by rotating a surface along an axis.

        Parameters
        ----------
        contour : Domain | Circle | Points | Contour
            geometry that builds the contour
        inclusions : list[Domain | Circle | Points | Contour]
            list of hollow and filled geom objects inside the domain
        point : _types.Coords
            point on the revolution axis
        direction : _types.Coords
            direction of the revolution axis
        angle : float|int, optional
            revolution angle in [deg], by default 360
        layers : list[int], optional
            layers in extrusion, by default [30]
        elemType : ElemType, optional
            element type, by default "TETRA4" ["TETRA4", "TETRA10", "HEXA8", "HEXA20", "HEXA27", "PRISM6", "PRISM15", "PRISM18"]
        cracks : list[Line | Points | Contour | CircleArc]
            list of geom object used to create open or closed cracks
        refineGeoms : list[Domain|Circle|str], optional
            list of geom object for mesh refinement, by default []
        isOrganised : bool, optional
            mesh is organized, by default False
        additionalSurfaces : list[Domain | Circle | Points | Contour]
            additional surfaces that will be added to or removed from the surfaces created by the contour and the inclusions. (e.g Domain, Circle, Contour, Points). Tip: if the mesh is not well generated, you can also give the inclusions.
        additionalLines : list[Line | CircleArc]
            additional lines that will be added to the surfaces created by the contour and the inclusions. (e.g Domain, Circle, Contour, Points). WARNING: lines must be within the domain.
        additionalPoints : list[Point]
            additional points that will be added to the surfaces created by the contour and the inclusions. WARNING: points must be within the domain.
        path : str, optional
            path used to save the meshfile, by default "" does not save the mesh

        Returns
        -------
        Mesh
            Created mesh
        """

        # this function only work for occ factory (# .fragment() & .getEntities())
        if inclusions is None:
            inclusions = []
        if layers is None:
            layers = [30]
        if cracks is None:
            cracks = []
        if refineGeoms is None:
            refineGeoms = []
        if additionalSurfaces is None:
            additionalSurfaces = []
        if additionalLines is None:
            additionalLines = []
        if additionalPoints is None:
            additionalPoints = []
        self._Init_gmsh()
        self.__CheckType(3, elemType)

        tic = Tic()

        factory = self._factory

        self._Surfaces(contour, inclusions)
        self._Additional_Surfaces(2, additionalSurfaces)
        self._Additional_Lines(2, additionalLines)
        self._Additional_Points(2, additionalPoints, contour.mesh_size)

        self._Organise_Surfaces(elemType, isOrganised, contour.mesh_size)

        # get created surfaces
        surfaces = [entity[1] for entity in factory.getEntities(2)]  # type: ignore

        self._Revolve(
            surfaces=surfaces,
            point=point,
            direction=direction,
            angle=angle,
            elemType=elemType,
            layers=layers,
        )

        # get 3D entities
        entities_3D = factory.getEntities(3)  # type: ignore

        # create crack
        crackLines, crackSurfaces, openPoints, openLines = (
            self._Cracks_SetPhysicalGroups(cracks, entities_3D)  # type: ignore
        )

        self._Mesh_Refine(refineGeoms, contour.mesh_size)

        self._Set_PhysicalGroups()

        tic.tac("Mesh", "Geometry", self.__verbosity)

        self._Mesh_Generate(
            3,
            elemType,
            path=path,
            crackLines=crackLines,
            crackSurfaces=crackSurfaces,
            openPoints=openPoints,
            openLines=openLines,
        )

        return self._Mesh_Get_Mesh()

    def Create_posFile(
        self,
        coord: _types.FloatArray,
        values: _types.FloatArray,
        folder: str,
        filename="data",
    ) -> str:
        """Creates of a .pos file that can be used to refine a mesh in a zone.

        Parameters
        ----------
        coord : _types.FloatArray
            coordinates of values
        values : _types.FloatArray
            scalar nodes values
        folder : str
            save folder
        filename : str, optional
            .pos file name, by default "data".

        Returns
        -------
        str
            Returns the path to the created .pos file
        """

        assert isinstance(coord, np.ndarray), "Must be a numpy array"
        assert coord.shape[1] == 3, "Must be of dimension (n, 3)"

        assert values.shape[0] == coord.shape[0], (
            "values and coordo must be get the same number of lines"
        )

        data = np.append(coord, values.reshape(-1, 1), axis=1)

        self._Init_gmsh()

        view = gmsh.view.add("scalar points")

        gmsh.view.addListData(view, "SP", coord.shape[0], data.ravel())

        path = paths.join(folder, f"{filename}.pos", mkdir=True)

        gmsh.view.write(view, path)

        return path

    def Set_meshSize(self, meshSize: float) -> None:
        """Sets the mesh size"""
        self._Synchronize()  # mandatory
        gmsh.model.mesh.setSize(self._factory.getEntities(0), meshSize)  # type: ignore

    def _Mesh_Refine(
        self,
        refineGeoms: list[RefineCompatible],
        meshSize: float,
        extrude=None,
    ) -> None:
        """Sets a background mesh

        Parameters
        ----------
        refineGeoms : list[Domain|Circle|str]
            Geometric objects to refine de background mesh
        meshSize : float
            size of elements outside the domain
        extrude : list[float]
            extrusion vector, by default [0,0,1]
        """

        # See t10.py in the gmsh tutorials
        # https://gitlab.onelab.info/gmsh/gmsh/blob/master/tutorials/python/t10.py

        if extrude is None:
            extrude = [0, 0, 1]
        assert isinstance(refineGeoms, Iterable), (
            "refineGeoms must be a list of geometric objects."
        )

        if refineGeoms is None or len(refineGeoms) == 0:
            return

        self._geoms.extend(geom for geom in refineGeoms if isinstance(geom, _Geom))

        fields = list(gmsh.model.mesh.field.list())

        for geom in refineGeoms:
            if isinstance(geom, Domain):
                coord = np.array([point.coord for point in geom.points])

                field = gmsh.model.mesh.field.add("Box")
                gmsh.model.mesh.field.setNumber(field, "VIn", geom.mesh_size)
                gmsh.model.mesh.field.setNumber(field, "VOut", meshSize)
                gmsh.model.mesh.field.setNumber(field, "XMin", coord[:, 0].min())
                gmsh.model.mesh.field.setNumber(field, "XMax", coord[:, 0].max())
                gmsh.model.mesh.field.setNumber(field, "YMin", coord[:, 1].min())
                gmsh.model.mesh.field.setNumber(field, "YMax", coord[:, 1].max())
                gmsh.model.mesh.field.setNumber(field, "ZMin", coord[:, 2].min())
                gmsh.model.mesh.field.setNumber(field, "ZMax", coord[:, 2].max())

            elif isinstance(geom, Circle):
                pC = geom.center
                field = gmsh.model.mesh.field.add("Cylinder")
                gmsh.model.mesh.field.setNumber(field, "VIn", geom.mesh_size)
                gmsh.model.mesh.field.setNumber(field, "VOut", meshSize)
                gmsh.model.mesh.field.setNumber(field, "Radius", geom.diam / 2)
                gmsh.model.mesh.field.setNumber(field, "XCenter", pC.x)
                gmsh.model.mesh.field.setNumber(field, "YCenter", pC.y)
                gmsh.model.mesh.field.setNumber(field, "ZCenter", pC.z)
                gmsh.model.mesh.field.setNumber(field, "XAxis", extrude[0])
                gmsh.model.mesh.field.setNumber(field, "YAxis", extrude[1])
                gmsh.model.mesh.field.setNumber(field, "ZAxis", extrude[2])

            elif isinstance(geom, str):
                if not paths.exists(geom):
                    print("The .pos file does not exist.")
                    continue

                if ".pos" not in geom:
                    print("Must provide a .pos file")
                    continue

                gmsh.merge(geom)

                # Add the post-processing view as a new size field:
                field = gmsh.model.mesh.field.add("PostView")
                # gmsh.model.mesh.field.setNumber(field, "ViewIndex", 0)
                # gmsh.model.mesh.field.setNumber(field, "UseClosest", 0)

            elif geom is None:
                continue

            else:
                raise TypeError(
                    "refineGeoms must be of type Domain, Circle, str(.pos file)"
                )

            fields.append(field)  # type: ignore

        # Let's use the minimum of all the fields as the mesh size field:
        minField = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(minField, "FieldsList", fields)
        gmsh.model.mesh.field.setAsBackgroundMesh(minField)

        # Finally, while the default "Frontal-Delaunay" 2D meshing algorithm
        # (Mesh.Algorithm = 6) usually leads to the highest quality meshes, the
        # "Delaunay" algorithm (Mesh.Algorithm = 5) will handle complex mesh size fields
        # better - in particular size fields with large element size gradients:
        gmsh.option.setNumber("Mesh.Algorithm", 5)

    @staticmethod
    def _Set_mesh_order(elemType: ElemType) -> None:
        """Sets the mesh order"""
        if elemType in ["TRI3", "QUAD4"]:
            gmsh.model.mesh.setOrder(1)
        elif elemType in [
            "SEG3",
            "TRI6",
            "QUAD8",
            "QUAD9",
            "TETRA10",
            "HEXA20",
            "HEXA27",
            "PRISM15",
            "PRISM18",
        ]:
            if elemType in ["QUAD8", "HEXA20", "PRISM15"]:
                gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)
            gmsh.model.mesh.setOrder(2)
        elif elemType in ["SEG4", "TRI10"]:
            gmsh.model.mesh.setOrder(3)
        elif elemType in ["SEG5", "TRI15"]:
            gmsh.model.mesh.setOrder(4)

    def _Set_mesh_algorithm(self, elemType: ElemType) -> None:
        """Sets the mesh algorithm.\n
        Mesh.Algorithm
            2D mesh algorithm (1: MeshAdapt, 2: Automatic, 3: Initial mesh only, 5: Delaunay, 6: Frontal-Delaunay, 7: BAMG, 8: Frontal-Delaunay for Quads, 9: Packing of Parallelograms, 11: Quasi-structured Quad)
            Default value: 6

        Mesh.Algorithm3D
            3D mesh algorithm (1: Delaunay, 3: Initial mesh only, 4: Frontal, 7: MMG3D, 9: R-tree, 10: HXT)
            Default value: 1

        Mesh.RecombinationAlgorithm
            Mesh recombination algorithm (0: simple, 1: blossom, 2: simple full-quad, 3: blossom full-quad)
            Default value: 1

        Mesh.SubdivisionAlgorithm
            Mesh subdivision algorithm (0: none, 1: all quadrangles, 2: all hexahedra, 3: barycentric)
            Default value: 0
        """

        if elemType in ElemType.Get_1D() or elemType in ElemType.Get_2D():
            meshOption = "Mesh.Algorithm"
            meshAlgorithm = 6  # 6: Frontal-Delaunay
        elif elemType in ElemType.Get_3D():
            meshOption = "Mesh.Algorithm3D"
            meshAlgorithm = 1  # 1: Delaunay
        else:
            raise ValueError("unknown elemType")

        gmsh.option.setNumber(meshOption, meshAlgorithm)
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)

    def _Raise_mesh_error(self, error: Exception) -> NoReturn:
        """Raises a MeshError naming the geom objects that were fed to the mesher."""

        names = ", ".join(geom.name for geom in self._geoms)
        message = str(error) or type(error).__name__

        raise MeshError(
            f"gmsh could not mesh the geometry ({names}): {message}", self._geoms
        ) from error

    def _Mesh_Generate(
        self,
        dim: int,
        elemType: ElemType,
        crackLines: int | None = None,
        crackSurfaces: int | None = None,
        openPoints: int | None = None,
        openLines: int | None = None,
        path: str = "",
    ) -> None:
        """Generates the mesh with the available created entities.

        Parameters
        ----------
        dim : int
            mesh dimension (e.g 1, 2, 3)
        elemType : ElemType
            element type
        crackLines : int, optional
            physical group for crack lines (associated with openPoints), by default None
        crackSurfaces : int, optional
            physical group for crack surfaces (associated with openLines), by default None
        openPoints: int, optional
            physical group for open points, by default None
        openLines : int, optional
            physical group for open lines, by default None
        path : str, optional
            path used to save the meshfile, by default "" does not save the mesh
        """

        self._Set_mesh_algorithm(elemType)
        # self._factory.removeAllDuplicates()
        self._Synchronize()  # mandatory

        tic = Tic()

        if mpi.RANK == 0:
            gmsh.model.mesh.generate(dim)

            tic.tac("Mesh", "gmsh.model.mesh.generate", self.__verbosity)

            # set mesh order
            Mesher._Set_mesh_order(elemType)

            if dim > 1:
                # remove all duplicated nodes and elements
                gmsh.model.mesh.removeDuplicateNodes()
                gmsh.model.mesh.removeDuplicateElements()
                tic.tac("Mesh", "Remove duplicate nodes and elements", self.__verbosity)

            if dim == 3 and self._factory is gmsh.model.occ:
                for _, volume in gmsh.model.getEntities(3):
                    gmsh.model.mesh.setOutwardOrientation(volume)

            # PLUGIN CRACK
            if crackLines is not None:  # 1D CRACKS
                gmsh.plugin.setNumber("Crack", "Dimension", 1)
                gmsh.plugin.setNumber("Crack", "PhysicalGroup", crackLines)
                if openPoints is not None:
                    gmsh.plugin.setNumber(
                        "Crack", "OpenBoundaryPhysicalGroup", openPoints
                    )
                gmsh.plugin.setNumber("Crack", "SwapOrientation", 1)
                gmsh.plugin.run("Crack")
                # DONT DELETE must be called for 1D and 2D cracks
                tic.tac("Mesh", "Run plugin crack (1D)", self.__verbosity)

            if crackSurfaces is not None:  # 2D CRACKS
                gmsh.plugin.setNumber("Crack", "Dimension", 2)
                gmsh.plugin.setNumber("Crack", "PhysicalGroup", crackSurfaces)
                if openLines is not None:
                    gmsh.plugin.setNumber(
                        "Crack", "OpenBoundaryPhysicalGroup", openLines
                    )
                gmsh.plugin.setNumber("Crack", "SwapOrientation", 1)
                gmsh.plugin.run("Crack")
                tic.tac("Mesh", "Run plugin crack (2D)", self.__verbosity)

            # Open gmsh interface if necessary
            if "-nopopup" not in sys.argv and self.__openGmsh:
                gmsh.fltk.run()

            if path != "":
                # gmsh.write(paths.join([folder, "model.geo"])) # It doesn't seem to work, but that's okay
                self._Synchronize()

                folder = paths.dirname(path)
                os.makedirs(folder, exist_ok=True)

                gmsh.write(path)
                tic.tac("Mesh", "gmsh.write", self.__verbosity)

        # gmsh accepted the geometry, so what follows can no longer fail because of it
        self._isMeshed = True

    def __Get_coordinates_and_changes(
        self,
    ) -> tuple[_types.FloatArray, _types.IntArray]:
        """Returns coord and changes.\n

        - coord is a (Nn, 3) array storing the coordinates of Nn nodes in 3D space.
        - changes is a mapping array used to correct discontinuities in node numbering, such that correctedNodes = changes[nodes]
        """

        nodes, coord, _ = gmsh.model.mesh.getNodes()  # type: ignore

        nodes = np.array(nodes, dtype=int) - 1  # node numbers
        Nn = nodes.shape[0]  # Number of nodes

        # Old method was boggling
        # The bugs have been fixed because I didn't properly organize the nodes when I created them
        # https://gitlab.onelab.info/gmsh/gmsh/-/issues/1926
        # thats why there is now 'changes' array because jumps in nodes may append when there is a open crack in the mesh

        # Organize nodes from smallest to largest
        sortedIdx = np.argsort(nodes)
        sortedNodes = nodes[sortedIdx]

        # Here we will detect jumps in node numbering
        # Example nodes = [0 1 2 3 4 5 6 8]

        # Here we will detect the jump between 6 and 8.
        # diff = [0 0 0 0 0 0 0 1]
        diff = sortedNodes - np.arange(Nn)

        # Array that stores the changes
        # For example below -> Changes = [0 1 2 3 4 5 6 0 7]
        # changes is used such correctedNodes = changes[nodes]
        changes: _types.IntArray = np.zeros(nodes.max() + 1, dtype=int)
        changes[sortedNodes] = sortedNodes - diff

        # The coordinate matrix of all nodes used in the mesh is constructed
        coord = coord.reshape(-1, 3)[sortedIdx, :]

        return coord, changes

    def __Get_connect(
        self, gmshId: int, changes: np.ndarray, tag: int = -1
    ) -> tuple[_types.IntArray, _types.IntArray]:
        """Returns (connect, elementTags) with ill-formed elements removed.

        elementTags are 0-based gmsh element tags, filtered together with
        connect so that elementTags[i] is the tag of the element described by
        connect[i]. This alignment is required by __Get_groupElem_with_mpi,
        which uses elementTags to map partition-entity tags back to connect
        rows.
        """

        # get element numbers and connection matrix
        elementTags, nodeTags = gmsh.model.mesh.getElementsByType(gmshId, tag=tag)  # type: ignore
        elementTags = elementTags.astype(int) - 1
        nodeTags -= 1  # connection matrix in shape (Ne * nPe) and starts at 0
        # Apply changes to correct jumps in nodes
        # Ensure that every node has corresponding coordinates.
        nodeTags = changes[nodeTags]  # DON'T REMOVE !!!!

        # Elements
        Ne = elementTags.shape[0]  # number of elements
        nPe = GroupElemFactory.Get_ElemInFos(gmshId)[1]  # nodes per element
        connect = nodeTags.reshape(Ne, nPe)  # creates connect matrix

        if nPe > 1:
            # compute the sampled minimal scaled jacobian
            minSJ = gmsh.model.mesh.getElementQualities(elementTags + 1, "minSJ")
            # remove ill-formed elements where minSJ == 0
            mask = minSJ != 0
            connect = connect[mask]
            elementTags = elementTags[mask]

        return connect, elementTags

    def __Get_rank_elements(
        self, gmshId: int, dim: int, gmshElements: np.ndarray, Nproc: int
    ) -> list[_types.IntArray]:
        """Sorted connect rows of `gmshId` (of dimension `dim`) held by each partition, from the gmsh partition entities."""

        # gmshElements is the pre-partition snapshot of element tags aligned with connect rows; map_elements gives the connect row for each tag.
        map_elements = np.full(gmshElements.max() + 1, -1, dtype=int)
        map_elements[gmshElements] = np.arange(gmshElements.size)

        # pre-seed all ranks so a rank that owns no entity of this type ends up with an empty per-rank GroupElem instead of triggering KeyError downstream
        rankElementSets: dict[int, set[int]] = {r: set() for r in range(Nproc)}
        for ent_dim, tag in gmsh.model.getEntities(dim):
            ranks = gmsh.model.getPartitions(ent_dim, tag) - 1  # starts at 0
            if len(ranks) == 0:
                continue
            entityTags = gmsh.model.mesh.getElementsByType(gmshId, tag=tag)[0] - 1
            # drop partition-interface ghost elements that have no row in the pre-partition connect (tag out of map_elements range, or map_elements == -1)
            entityTags = entityTags[entityTags < map_elements.size]
            idx = map_elements[entityTags]
            idx = idx[idx >= 0]
            for rank in ranks:
                rankElementSets[rank].update(idx)

        return [np.array(sorted(rankElementSets[r]), dtype=int) for r in range(Nproc)]

    @staticmethod
    def __Get_node_owner(
        mainGroups: list[tuple[_types.IntArray, list[_types.IntArray]]],
        Ncoords: int,
    ) -> _types.IntArray:
        """Owning rank of each node: the lowest rank whose main-dimension elements use it, -1 for a node no main-dimension element uses (it carries no dof)."""
        nodeOwner = np.full(Ncoords, -1, dtype=int)
        for connect, rankElements in mainGroups:
            for rank, idx_r in enumerate(rankElements):
                nodes = np.unique(connect[idx_r])
                nodeOwner[nodes[nodeOwner[nodes] < 0]] = rank
        return nodeOwner

    @staticmethod
    def __Get_held_elements(
        connect: _types.IntArray,
        rankElements: list[_types.IntArray],
        nodeOwner: _types.IntArray,
    ) -> tuple[_types.IntArray, list[_types.IntArray]]:
        """Owner of each element, and the elements each partition holds: its own plus, as ghosts, every other element touching a node it owns."""
        elements = np.arange(connect.shape[0], dtype=int)
        # an element on several partitions (interface entities of a lower dimension) goes to the lowest
        elementOwner = np.full(elements.size, -1, dtype=int)
        for rank, idx_r in reversed(list(enumerate(rankElements))):
            elementOwner[idx_r] = rank
        held = []
        for rank, idx_r in enumerate(rankElements):
            # assembly keeps the owned rows only, so every element touching an owned node must be local, whichever rank holds it
            others = np.setdiff1d(elements, idx_r, assume_unique=True)
            ghost_idx = others[(nodeOwner[connect[others]] == rank).any(axis=1)]
            held.append(np.union1d(idx_r, ghost_idx))
        return elementOwner, held

    def __Get_dict_groupElems(
        self, Nproc: int, coef: float
    ) -> list[dict[ElemType, "_GroupElem"]]:
        """Builds one `{elemType: _GroupElem}` dict per partition from the current gmsh model.

        Works straight from the gmsh model — the global `Mesh` is never assembled, which is what keeps the partitioned path memory-bounded. `Nproc == 1` returns the unpartitioned mesh as a single-item list.

        Parameters
        ----------
        Nproc : int
            number of partitions, independent of mpi.SIZE
        coef : float
            coef applied to the node coordinates
        """

        tic = Tic()

        meshDim = gmsh.model.getDimension()
        elementTypes = gmsh.model.mesh.getElementTypes()

        coordinates, changes = self.__Get_coordinates_and_changes()
        coordinates *= coef

        # Compute connect before partitioning: gmsh.model.mesh.partition adds
        # ghost / partition-boundary elements whose synthetic tags break
        # gmsh.model.mesh.getElementQualities inside __Get_connect, and
        # would shift the connect-array indexing in __Get_held_elements.
        dict_connect: dict[int, tuple[_types.IntArray, _types.IntArray]] = {
            gmshId: self.__Get_connect(gmshId, changes) for gmshId in elementTypes
        }

        isPartitioned = Nproc > 1

        if isPartitioned:
            Nelems = np.concatenate(gmsh.model.mesh.getElements(meshDim)[1]).size
            assert Nproc <= Nelems, f"Nproc must be less than or equal to {Nelems}!"
            gmsh.model.mesh.partition(Nproc)
            tic.tac("Mesh", "gmsh.model.mesh.partition", self.__verbosity)
            dict_dim = {
                gmshId: gmsh.model.mesh.getElementProperties(gmshId)[1]
                for gmshId in elementTypes
            }
            rankElements = {
                gmshId: self.__Get_rank_elements(gmshId, dict_dim[gmshId], tags, Nproc)
                for gmshId, (_, tags) in dict_connect.items()
            }
            # ownership comes from the main-dimension elements only: a lower-dimension element must not give a rank a node none of its volume elements uses
            nodeOwner = self.__Get_node_owner(
                [
                    (connect, rankElements[gmshId])
                    for gmshId, (connect, _) in dict_connect.items()
                    if dict_dim[gmshId] == meshDim
                ],
                coordinates.shape[0],
            )
            held = {
                gmshId: self.__Get_held_elements(
                    connect, rankElements[gmshId], nodeOwner
                )
                for gmshId, (connect, _) in dict_connect.items()
            }
            # each partition's nodes, sorted by global id: a node's local id is its position there; with their owners, one array of each shared by the partition's groups
            rankNodes = []
            for rank in range(Nproc):
                connects = [np.empty(0, dtype=int)]
                for gmshId, (connect, _) in dict_connect.items():
                    heldElements = held[gmshId][1]
                    connects.append(connect[heldElements[rank]].ravel())
                rankNodes.append(np.unique(np.concatenate(connects)))
            rankOwners = [nodeOwner[nodes] for nodes in rankNodes]

        list_dict_groupElem: list[dict[ElemType, _GroupElem]] = [
            {} for _ in range(Nproc)
        ]

        for gmshId in elementTypes:
            connect, _ = dict_connect[gmshId]

            if isPartitioned:
                # each partition's elements in local ids, over its own coordinates
                elementOwner, heldElements = held[gmshId]
                groupElems = []
                for rank, idx_r in enumerate(heldElements):
                    nodes = rankNodes[rank]
                    groupElem = GroupElemFactory._Create(
                        gmshId,
                        np.searchsorted(nodes, connect[idx_r]),
                        coordinates[nodes],
                    )
                    groupElem._Set_partition(
                        idx_r,
                        elementOwner[idx_r],
                        nodes,
                        rankOwners[rank],
                        rank,
                    )
                    groupElems.append(groupElem)
            else:
                # Note that each group of elements contains all coordinates.
                groupElems = [GroupElemFactory._Create(gmshId, connect, coordinates)]

            # Here we'll retrieve the nodes and elements belonging to a group
            physicalGroups = gmsh.model.getPhysicalGroups(groupElems[0].dim)

            for group in physicalGroups:
                dim_g, tag = group

                name = gmsh.model.getPhysicalName(dim_g, tag)
                nodeTags = gmsh.model.mesh.getNodesForPhysicalGroup(dim_g, tag)[0] - 1
                # If no node has been retrieved, move on to the nextPhysics group.
                if nodeTags.size == 0:
                    continue
                # nodes associated with the group
                nodesGroup = changes[nodeTags]  # Apply change
                # add tag, on a partition its nodes in local ids
                for groupElem in groupElems:
                    if isPartitioned:
                        nodes = rankNodes[groupElem.rank]
                        local = nodesGroup[np.isin(nodesGroup, nodes)]
                        groupElem.Set_Tag(np.searchsorted(nodes, local), name)
                    else:
                        groupElem.Set_Tag(nodesGroup, name)

            for dict_groupElem, groupElem in zip(list_dict_groupElem, groupElems):
                dict_groupElem[groupElem.elemType] = groupElem

            elemType = GroupElemFactory.Get_ElemInFos(gmshId)[0]
            tic.tac("Mesh", f"Create {elemType}", self.__verbosity)

        tic.tac("Mesh", "Construct mesh object", self.__verbosity)

        return list_dict_groupElem

    def _Mesh_Get_Mesh(self, coef: float = 1.0) -> Mesh:
        """Creates the mesh object from the created gmsh mesh.

        Under mpi the mesh is split into mpi.SIZE partitions on rank 0 and scattered, so the returned Mesh is this rank's view. Use `_Mesh_Get_Meshes` to build a split of any size in a single process.
        """

        useMpi = mpi.CAN_USE_MPI and mpi.SIZE > 1

        if mpi.RANK == 0:
            list_dict_groupElem = self.__Get_dict_groupElems(
                mpi.SIZE if useMpi else 1, coef
            )
        else:
            list_dict_groupElem = None

        gmsh.finalize()

        if useMpi:
            # scatter requires one item per rank, hence Nproc == mpi.SIZE above
            dict_groupElem = mpi.COMM.scatter(list_dict_groupElem, root=0)
            for groupElem in dict_groupElem.values():
                groupElem.isPartitioned = True
        else:
            dict_groupElem = list_dict_groupElem[0]  # type: ignore[index]

        mesh = Mesh(dict_groupElem, self.__verbosity)

        return mesh

    def _Mesh_Get_Meshes(self, Nproc: int, coef: float = 1.0) -> list[Mesh]:
        """Creates the `Nproc` partitioned meshes from the created gmsh mesh, without scattering them.

        Same inputs as `_Mesh_Get_Mesh`, but the partition count is decoupled from mpi.SIZE and every piece is returned, so a split can be built and inspected in a single process (no mpirun, mpi4py not required).

        Parameters
        ----------
        Nproc : int
            number of partitions, must be less than or equal to the number of elements
        coef : float, optional
            coef applied to the node coordinates, by default 1.0

        Returns
        -------
        list[Mesh]
            one mesh per partition, each holding its owned and ghost elements
        """

        assert Nproc >= 1, "Nproc must be greater than or equal to 1."

        list_dict_groupElem = self.__Get_dict_groupElems(Nproc, coef)

        gmsh.finalize()

        return [
            Mesh(dict_groupElem, self.__verbosity)
            for dict_groupElem in list_dict_groupElem
        ]
