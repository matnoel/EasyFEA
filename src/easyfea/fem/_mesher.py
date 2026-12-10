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
    from ..models.beam._beam import _Beam

# types
GeomCompatible: TypeAlias = _Geom | Circle | Domain | Points | Contour
ContourCompatible: TypeAlias = Line | CircleArc | Points
CrackCompatible: TypeAlias = Line | Points | Contour | CircleArc
RefineCompatible: TypeAlias = Domain | Circle | str


class MeshError(Exception):
    """Raised when gmsh fails to mesh; `.geoms` holds the geom objects fed to the mesher, e.g. for `viz.pyvista.plot_geoms(error.geoms)`."""

    def __init__(self, message: str, geoms: list):
        super().__init__(message)
        self.geoms = geoms


# bound to the callable rather than a ParamSpec, which needs Python 3.10
_F = TypeVar("_F", bound=Callable[..., Mesh])


def _raise_mesh_error(func: _F) -> _F:
    """Decorator turning a failure of a meshing method into a MeshError, see `Mesher._raise_mesh_error`."""

    @wraps(func)
    def wrapper(*args, **kwargs) -> Mesh:
        mesher: Mesher = args[0]
        try:
            return func(*args, **kwargs)
        except MeshError:
            raise  # already reported by a nested meshing method
        except Exception as error:
            if mesher._is_meshed:
                raise  # not a geometry failure
            mesher._raise_mesh_error(error)

    return wrapper  # type: ignore[return-value]


def _group_opposite_sides(list_lines: Iterable[list[int]]) -> dict[int, int]:
    """Groups the curves that must carry the same transfinite count, returning curve -> group.

    A quad's opposite sides are one constraint, and a shared curve ties two surfaces together, so the groups are the connected components. Surfaces that are not 4-sided add no constraint.
    """

    list_lines = list(list_lines)
    parent: dict[int, int] = {}

    def find(line: int) -> int:
        parent.setdefault(line, line)
        while parent[line] != line:
            parent[line] = parent[parent[line]]  # path compression
            line = parent[line]
        return line

    for lines in list_lines:
        if len(lines) != 4:
            continue
        for i, j in ((0, 2), (1, 3)):  # opposite sides, in cyclic order
            root_i, root_j = find(lines[i]), find(lines[j])
            if root_i != root_j:
                parent[root_i] = root_j

    return {line: find(line) for lines in list_lines for line in lines}


class Mesher:
    """Mesher class used to construct and generate the mesh via gmsh."""

    def __init__(
        self,
        open_gmsh: bool = False,
        gmsh_verbosity: bool = False,
        verbosity: bool = False,
    ):
        """Creates a gmsh interface that handles _Geom objects.

        Parameters
        ----------
        open_gmsh : bool, optional
            displays the mesh built in gmsh, by default False
        gmsh_verbosity : bool, optional
            gmsh can write in the terminal, by default False
        verbosity : bool, optional
            the mesher can write in terminal, by default False
        """

        self.__open_gmsh = open_gmsh
        """gmsh can display the mesh"""
        self.__gmsh_verbosity = gmsh_verbosity
        """gmsh can write in the terminal"""
        self.__verbosity = verbosity
        """the mesher can write in terminal"""

        self._init_gmsh()

        if verbosity:
            terminal.print_section("Init GMSH interface")

    def __check_type(self, dim: int, elem_type: ElemType) -> None:
        """Checks that the element type is available."""
        if dim == 1:
            assert elem_type in ElemType.get_list_elem_type(1), (
                f"Must be in {ElemType.get_list_elem_type(1)}"
            )
        if dim == 2:
            assert elem_type in ElemType.get_list_elem_type(2), (
                f"Must be in {ElemType.get_list_elem_type(2)}"
            )
        elif dim == 3:
            assert elem_type in ElemType.get_list_elem_type(3), (
                f"Must be in {ElemType.get_list_elem_type(3)}"
            )

    def _init_gmsh(self, factory: str = "occ") -> None:
        """Initializes gmsh."""
        self._geoms: list[_Geom | Point] = []
        """geom objects consumed since the last initialization, carried by the MeshError when meshing fails"""
        self._is_meshed = False
        """True once gmsh has generated the mesh, after which a failure is no longer a geometry problem"""
        if not gmsh.isInitialized():
            gmsh.initialize()
        if not self.__gmsh_verbosity:
            gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.model.add("model")
        if factory == "occ":
            self._factory = gmsh.model.occ
        elif factory == "geo":
            self._factory = gmsh.model.geo
        else:
            raise Exception("Unknow factory")

    def _synchronize(self) -> None:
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
    def _create_loop_from_geom(self, geom: _Geom) -> tuple[int, list[int], list[int]]:
        """Creates a loop based on the geometric object.\n
        returns loop, lines, points"""
        raise TypeError(
            f"A loop cannot be built from a {type(geom).__name__}: "
            "must be a Domain, a Circle, Points or a Contour."
        )

    # the implementations are registered against an explicit type rather than through
    # their annotation, so that each one keeps a name an editor can navigate to
    @_create_loop_from_geom.register(Domain)
    def __create_loop_from_domain(self, domain: Domain):
        return self._create_domain(domain)[:3]

    @_create_loop_from_geom.register(Circle)
    def __create_loop_from_circle(self, circle: Circle):
        return self._create_circle(circle)[:3]

    @_create_loop_from_geom.register(Points)
    def __create_loop_from_points(self, points: Points):
        return self._create_contour(points.get_contour())[:3]

    @_create_loop_from_geom.register(Contour)
    def __create_loop_from_contour(self, contour: Contour):
        return self._create_contour(contour)[:3]

    @singledispatchmethod
    def _create_lines(self, geom: _Geom, p1, p2) -> list[int]:
        """Creates the lines in order to construct the contour object (Line, CircleArc, Points).\n
        returns lines
        """
        raise TypeError(
            f"A contour edge cannot be a {type(geom).__name__}: "
            "must be a Line, a CircleArc or Points."
        )

    @_create_lines.register(Line)
    def __create_lines_from_line(self, line: Line, p1, p2):
        if isinstance(p1, Point):
            p1 = self._factory.addPoint(*p1.coord)
        if isinstance(p2, Point):
            p2 = self._factory.addPoint(*p2.coord)
        line = self._factory.addLine(p1, p2)
        return [line]

    @_create_lines.register(CircleArc)
    def __create_lines_from_circle_arc(self, circle_arc: CircleArc, p1, p2):
        factory = self._factory

        if isinstance(p1, Point):
            p1 = factory.addPoint(*p1.coord)
        if isinstance(p2, Point):
            p2 = factory.addPoint(*p2.coord)

        p3 = factory.addPoint(*circle_arc.pt3.coord, meshSize=circle_arc.mesh_size)

        if factory == gmsh.model.occ:
            lines = [factory.addCircleArc(p1, p3, p2, center=False)]
            factory.remove([(0, p3)])
            return lines

        # geo arcs take the shorter way round, so the arc is split at its midpoint pt3;
        # the center they reference cannot be removed and stays a lone node
        p_c = factory.addPoint(*circle_arc.center.coord, meshSize=circle_arc.mesh_size)
        return [factory.addCircleArc(p1, p_c, p3), factory.addCircleArc(p3, p_c, p2)]

    @_create_lines.register(Points)
    def __create_lines_from_points(self, points: Points, p1, p2):
        factory = self._factory

        if isinstance(p1, Point):
            p1 = factory.addPoint(*p1.coord)
        if isinstance(p2, Point):
            p2 = factory.addPoint(*p2.coord)

        # get points to construct the spline
        spline_points = [
            factory.addPoint(*p.coord, meshSize=points.mesh_size)
            for p in points.points[1:-1]
        ]
        spline_points.insert(0, p1)
        spline_points.append(p2)

        line = factory.addSpline(spline_points)

        factory.remove([(0, p) for p in spline_points[1:-1]])

        return [line]

    def _create_contour(
        self, contour: Contour
    ) -> tuple[int, list[int], list[int], list[int], list[int]]:
        """Creates a loop with a contour object (list of Line, CircleArc, Points).\n
        returns loop, lines, points, open_lines, open_points
        """

        factory = self._factory

        points: list[int] = []
        lines: list[int] = []

        n_geom = len(contour.geoms)

        open_points: list[int] = []
        open_lines: list[int] = []

        for i, geom in enumerate(contour.geoms):
            if i == 0:
                p1 = factory.addPoint(*geom.pt1.coord, meshSize=geom.mesh_size)
                first_point = p1  # type: ignore
                if geom.pt1.is_open:
                    open_points.append(p1)
                p2 = factory.addPoint(*geom.pt2.coord, meshSize=geom.mesh_size)
                if geom.pt2.is_open:
                    open_points.append(p2)
                points.extend([p1, p2])
            elif i > 0 and i + 1 < n_geom:
                p1 = p2  # type: ignore
                p2 = factory.addPoint(*geom.pt2.coord, meshSize=geom.mesh_size)
                if geom.pt2.is_open:
                    open_points.append(p2)
                points.append(p2)
            else:
                p1 = p2  # type: ignore
                p2 = first_point  # type: ignore

            new_lines = self._create_lines(geom, p1, p2)

            lines.extend(new_lines)
            if geom.is_open:
                open_lines.extend(new_lines)

        loop = factory.addCurveLoop(lines)

        return loop, lines, points, open_lines, open_points

    def _create_circle(self, circle: Circle) -> tuple[int, list[int], list[int]]:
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

    def _create_domain(self, domain: Domain) -> tuple[int, list[int], list[int]]:
        """Creates a loop with a domain object.\n
        returns loop, lines, points
        """
        pt1 = domain.pt1
        pt2 = domain.pt2
        m_s = domain.mesh_size

        factory = self._factory

        p1 = factory.addPoint(pt1.x, pt1.y, pt1.z, m_s)
        p2 = factory.addPoint(pt2.x, pt1.y, pt1.z, m_s)
        p3 = factory.addPoint(pt2.x, pt2.y, pt1.z, m_s)
        p4 = factory.addPoint(pt1.x, pt2.y, pt1.z, m_s)
        points = [p1, p2, p3, p4]

        l1 = factory.addLine(p1, p2)
        l2 = factory.addLine(p2, p3)
        l3 = factory.addLine(p3, p4)
        l4 = factory.addLine(p4, p1)
        lines = [l1, l2, l3, l4]

        loop = factory.addCurveLoop(lines)

        return loop, lines, points

    def _create_surface_from_loops(self, loops: list[int]) -> int:
        """Creates a gmsh surface with a gmsh loop (must be a plane surface).\n
        returns surface
        """
        # must form a plane surface
        surface = self._factory.addPlaneSurface(loops)

        return surface

    def _create_surfaces(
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
        loop_contour, lines, points = self._create_loop_from_geom(contour)  # type: ignore

        # Create all hollow and filled loops associated with inclusions
        hollow_loops, filled_loops = self.__get_hollow_and_filled_loops(inclusions)

        loops = [loop_contour]  # contour loop
        loops.extend(hollow_loops)  # Hollow loops
        loops.extend(filled_loops)  # Filled loops

        surfaces = [self._create_surface_from_loops(loops)]  # first surface
        [
            surfaces.append(factory.addPlaneSurface([loop]))  # type: ignore [func-returns-value]
            for loop in filled_loops
        ]  # Adds filled surfaces

        return surfaces, lines, points

    def _organize_surfaces(
        self,
        surfaces: list[int],
        elem_type: ElemType,
        is_organised: bool = False,
        num_elems: _types.Numbers | None = None,
    ) -> None:
        """Organizes surfaces.

        Parameters
        ----------
        surfaces : list[int]
            list of gmsh surfaces
        elem_type : ElemType
            element type
        is_organised : bool, optional
            the mesh is organized, by default False
        num_elems : _types.Numbers, optional
            number of elements per line, by default []
        """

        if num_elems is None:
            num_elems = []
        self._synchronize()  # mandatory

        set_recombine = elem_type.startswith(("QUAD", "HEXA"))

        for surf in surfaces:
            lines = gmsh.model.getBoundary([(2, surf)])
            if len(lines) == len(num_elems):
                [
                    gmsh.model.mesh.setTransfiniteCurve(line[1], int(num + 1))
                    for line, num in zip(lines, num_elems)
                ]

            if is_organised:
                if len(lines) in [3, 4]:
                    # only works if the surface is formed by 3 or 4 lines
                    gmsh.model.mesh.setTransfiniteSurface(surf)

            if set_recombine:
                # see https://onelab.info/pipermail/gmsh/2010/005359.html
                gmsh.model.mesh.setRecombine(2, surf)

    def _add_additional_surfaces(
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
                new_surf = surface.copy()
                new_surf.is_filled = False
                list_surface.append(new_surf)
            list_surface.append(surface)

        for surface in list_surface:
            old_entities = factory.getEntities(dim)  # type: ignore
            new_surfaces, _, _ = self._create_surfaces(surface, [])
            new_entities = [(2, surf) for surf in new_surfaces]

            if not surface.is_filled:
                factory.cut(old_entities, new_entities)
            else:
                factory.fragment(old_entities, new_entities, False, True)

    def _organize_all_surfaces(
        self,
        elem_type: ElemType,
        is_organised: bool,
        mesh_size: float,
    ) -> None:
        """Applies transfinite settings to every final 2D entity.

        Counts are decided per curve: curves that must share one are grouped, then each group takes the count of its coarsest member. `mesh_size == 0` means "no user sizing", so transfinite is skipped.
        """
        self._synchronize()  # mandatory

        factory = self._factory
        set_recombine = elem_type.startswith(("QUAD", "HEXA"))

        dict_surf_lines: dict[int, list[int]] = {}
        # gmsh returns boundary curves sorted by tag, not in cyclic order
        list_ordered: list[list[int]] = []
        for _, surf in factory.getEntities(2):  # type: ignore
            lines = [abs(tag) for _, tag in gmsh.model.getBoundary([(2, surf)])]
            dict_surf_lines[surf] = lines
            ordered = self._get_cyclic_boundary_order(lines)
            if ordered is not None:
                list_ordered.append(ordered)

        if is_organised:
            merged = _group_opposite_sides(list_ordered)
            # a curve on no pairable surface is a group of its own
            groups = {
                line: merged.get(line, line)
                for lines in dict_surf_lines.values()
                for line in lines
            }

            dict_curve_geom = self._get_geoms_from_curves()

            group_count: dict[int, int] = {}
            for line in groups:
                # a curve takes its own geom's size; endpoints are shared between edges
                geom = dict_curve_geom.get(line)
                if geom is not None and geom.mesh_size > 0:
                    size = geom.mesh_size
                else:
                    points = gmsh.model.getBoundary([(1, line)])  # entities
                    sizes = np.append(gmsh.model.mesh.getSizes(points), mesh_size)
                    sizes = sizes[sizes > 0]
                    size = sizes.min() if sizes.size > 0 else 0.0

                if size > 0:
                    length = gmsh.model.occ.getMass(1, line)
                    count = max(round(length / size) + 1, 2)  # 1 node is not a curve
                else:
                    count = 0
                group = groups[line]
                group_count[group] = min(group_count.get(group, count), count)

            for line, group in groups.items():
                if group_count[group] > 0:
                    gmsh.model.mesh.setTransfiniteCurve(line, group_count[group])

        for surf, lines in dict_surf_lines.items():
            # Mark the surface transfinite even when mesh_size == 0: gmsh
            # auto-fills curve counts from CharacteristicLength, and the
            # transfinite algorithm produces a clean quad layout (required
            # so HEXA extrusion doesn't get mixed prisms/hexes).
            if is_organised and len(lines) in [3, 4]:
                gmsh.model.mesh.setTransfiniteSurface(surf)

            if set_recombine:
                gmsh.model.mesh.setRecombine(2, surf)

    def _get_geoms_from_curves(self) -> dict[int, _Geom]:
        """Maps every gmsh curve back to the geom object it came from.

        Tags cannot carry it: `occ.fragment` renumbers curves it was never handed. Each curve is instead probed at its parametric midpoint and given to the first geom containing it, which holds whatever the booleans did to the tags.
        """

        self._synchronize()

        curves = [tag for _, tag in gmsh.model.getEntities(1)]
        references = [
            reference
            for geom in dict.fromkeys(self._geoms)
            if isinstance(geom, _Geom)
            for reference in self.__get_references(geom, geom, False)
        ]
        if len(curves) == 0 or len(references) == 0:
            return {}

        probes = np.asarray([self.__get_curve_midpoint(tag) for tag in curves])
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
    def __get_curve_midpoint(tag: int) -> _types.FloatArray:
        """Returns a point lying on the curve."""
        t_min, t_max = gmsh.model.getParametrizationBounds(1, tag)
        return np.asarray(gmsh.model.getValue(1, tag, [(t_min[0] + t_max[0]) / 2]))

    def __get_references(
        self, geom: _Geom, owner: _Geom, is_edge: bool
    ) -> list[tuple[_Geom, _Geom]]:
        """Breaks `geom` into its elementary edges, each paired with the geom its curves are attributed to.

        An edge with its own `mesh_size` outranks the contour it belongs to, which is what lets an edge be sized independently.
        """

        # a Points is a contour on its own, a spline as a contour edge. The edges of that
        # contour are synthesized rather than given by the caller, so they carry a copy of
        # the geom's own size and must not outrank it — the caller gets its object back.
        if not is_edge and isinstance(geom, (Domain, Circle, Points)):
            return [(edge, owner) for edge in geom.get_contour().geoms]

        if isinstance(geom, Contour):
            return [
                reference
                for edge in geom.geoms
                for reference in self.__get_references(
                    edge, edge if edge.mesh_size > 0 else owner, True
                )
            ]

        return [(geom, owner)]

    def _get_cyclic_boundary_order(self, line_tags: list[int]) -> list[int] | None:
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

    def _add_additional_lines(self, dim: int, lines: list[Line | CircleArc]) -> None:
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
            old_entities = factory.getEntities(dim)  # type: ignore
            geom_line = self._create_lines(line, line.pt1, line.pt2)[0]
            factory.fragment(old_entities, [(1, geom_line)], False, True)

    def _add_additional_points(
        self, dim: int, points: list[Point], mesh_size: float = 0.0
    ) -> None:
        """Adds points to existing dim entities. WARNING points must be within the domain.

        Parameters
        ----------
        dim : int
            dimension (dim >= 1)
        points : list[Point]
            points
        mesh_size : float
            mesh_size
        """

        assert dim >= 1

        self._geoms.extend(points)

        factory = self._factory

        old_entities = factory.getEntities(dim)  # type: ignore

        list_point: list[int] = []
        for point in points:
            if isinstance(point, Point):  # type: ignore
                p = factory.addPoint(*point.coord, meshSize=mesh_size)
            else:
                raise Exception("You need to give a list of point.")
            list_point.append(p)

        if len(points) > 0:
            self._synchronize()
            factory.fragment(
                old_entities, [(0, point) for point in list_point], False, True
            )

    def _create_spline_from_points(self, points: "Points") -> tuple[int, list[int]]:
        """Creates a gmsh spline from points.\n
        returns spline, points"""

        mesh_size = points.mesh_size
        gmsh_points = [
            self._factory.addPoint(*p.coord, meshSize=mesh_size) for p in points.points
        ]

        spline = self._factory.addSpline(gmsh_points)
        # remove all points except the first and the last points
        self._factory.remove([(0, p) for p in gmsh_points[1:-1]])

        # get first and last points
        list_point: list[int] = [gmsh_points[0], gmsh_points[-1]]

        return spline, list_point

    __dict_name_dim = {0: "P", 1: "L", 2: "S", 3: "V"}

    def _set_physical_groups(
        self,
        set_points: bool = True,
        set_lines: bool = True,
        set_surfaces: bool = True,
        set_volumes: bool = True,
    ) -> None:
        """Creates physical groups based on created entities."""

        self._synchronize()  # mandatory

        entities = np.asarray(gmsh.model.getEntities(), dtype=int)

        if entities.size == 0:
            return

        list_dim: list[int] = []
        if set_points:
            list_dim.append(0)
        if set_lines:
            list_dim.append(1)
        if set_surfaces:
            list_dim.append(2)
        if set_volumes:
            list_dim.append(3)

        def _add_physical_group(dim: int, tag: int, t: int) -> None:
            name = f"{self.__dict_name_dim[dim]}{t}"
            gmsh.model.addPhysicalGroup(dim, [tag], name=name)

        for dim in list_dim:
            idx = entities[:, 0] == dim
            tags = entities[idx, 1]
            [_add_physical_group(dim, tag, t) for t, tag in enumerate(tags)]  # type: ignore [func-returns-value]

    def _extrude(
        self,
        surfaces: list[int],
        extrude: _types.Coords = (0, 0, 1),
        elem_type: ElemType = ElemType.TETRA4,
        layers: list[int] | None = None,
    ) -> list[tuple[int, int]]:
        """Extrudes gmsh surfaces and returns extruded entities.

        Parameters
        ----------
        surfaces : list[int]
            gmsh surfaces
        extrude : _types.Coords, optional
            extrusion vector, by default [0,0,1]
        elem_type : ElemType, optional
            element type used, by default "TETRA4"
        layers : list[int], optional
            layers in the extrusion, by default []
        """

        if layers is None:
            layers = []
        factory = self._factory

        extru_entities = []

        if isinstance(layers, int):
            layers = [layers]

        if "TETRA" in elem_type:
            recombine = False
        else:
            recombine = True
            if len(layers) == 0:
                layers = [1]

        entites = [(2, surf) for surf in surfaces]
        extru = factory.extrude(
            entites, *extrude, recombine=recombine, numElements=layers
        )
        extru_entities.extend(extru)

        return extru_entities

    def _revolve(
        self,
        surfaces: list[int],
        point: _types.Coords,
        direction: _types.Coords,
        angle: float = 360.0,
        elem_type: ElemType = ElemType.TETRA4,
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
        elem_type : ElemType, optional
            element type used
        layers : list[int], optional
            layers in the rotation, by default [30]
        """

        if layers is None:
            layers = [30]
        factory = self._factory

        angle = angle * np.pi / 180

        angle_is_2pi = np.abs(angle) == 2 * np.pi

        if angle_is_2pi:
            angle = angle / 2
            layers = [layer // 2 for layer in layers]

        revol_entities = []

        if "TETRA" in elem_type:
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
        revol_entities.extend(revol)

        if angle_is_2pi:
            revol = factory.revolve(
                entities,
                *p0,
                *a0,
                -angle,
                layers,
                recombine=recombine,  # type: ignore
            )
            revol_entities.extend(revol)

        return revol_entities

    def _create_linking_surfaces(
        self,
        lines1: list[int],
        points1: list[int],
        lines2: list[int],
        points2: list[int],
        linking_lines: list[int],
        elem_type: ElemType,
        n_layers: int = 0,
        list_points: list[list[Point]] | None = None,
    ):
        """Creates linking surfaces based on lines and linking_lines.\n
        return linking_surfaces.
        """

        # check that the given entities are linkable
        if list_points is None:
            list_points = []
        assert len(lines1) == len(lines2), "Must provide same number of lines."
        n_p, n_l = len(points1), len(lines1)
        assert n_p == n_l, "Must provide the same number of points as lines."

        n_layers = int(n_layers)

        factory = self._factory

        linking_surfaces: list[int] = []
        list_corners: list[tuple[int, int, int, int]] = []

        for i in range(n_p):
            j = i + 1 if i + 1 < n_p else 0

            # get the lines to construct the surfaces
            l1 = lines1[i]
            l2 = linking_lines[j]
            l3 = lines2[i]
            l4 = linking_lines[i]
            # get the points of the surface
            p1, p2 = points1[i], points1[j]
            p3, p4 = points2[i], points2[j]
            list_corners.append((p1, p2, p3, p4))
            # loop to create the surface (- are optionnal)
            loop = factory.addCurveLoop([l1, l2, -l3, -l4])
            # create the surface and add it to linking surfaces
            if len(list_points) == 0:
                surf = factory.addSurfaceFilling(loop)
            else:
                point_tags = [factory.addPoint(*p.coord) for p in list_points[i]]
                surf = factory.addSurfaceFilling(loop, pointTags=point_tags)  # type: ignore
                factory.remove([(0, p) for p in point_tags])
            linking_surfaces.append(surf)

        assert len(list_corners) == len(linking_surfaces)

        if n_layers > 0:
            self._synchronize()

            use_recombine = "HEXA" in elem_type or "PRISM" in elem_type

            # organize the transfinite lines
            [
                gmsh.model.mesh.setTransfiniteCurve(linking_line, n_layers + 1)
                for linking_line in linking_lines
            ]

            # surf must be transfinite to have a strucutred surfaces during the extrusion
            for surf, corners in zip(linking_surfaces, list_corners):
                gmsh.model.mesh.setTransfiniteSurface(surf, cornerTags=corners)

                if use_recombine:
                    # must recombine the surface in case we use PRISM or HEXA elements
                    gmsh.model.mesh.setRecombine(2, surf)

        return linking_surfaces

    def _link_contours(
        self,
        contour1: Contour,
        contour2: Contour,
        elem_type: ElemType,
        n_layers: int = 0,
        num_elems: list[int] | None = None,
    ) -> list[tuple[int, int]]:
        """Links 2 contours and create a volume.\n
        Contours must be connectable, i.e. they must have the same number of points and lines.

        Parameters
        ----------
        contour1 : Contour
            the first contour
        contour2 : Contour
            the second contour
        elem_type : ElemType
            element type used
        n_layers : int, optional
            number of layers joining the contours, by default 0
        num_elems : list[int], optional
            number of elements for each lines in contour, by default []

        Returns
        -------
        list[tuple[int, int]]
            created entities
        """

        if num_elems is None:
            num_elems = []
        tic = Tic()

        self._geoms.extend([contour1, contour2])

        factory = self._factory

        # specify whether contour surfaces can be organized
        can_be_organised = len(contour1.geoms) == 4
        if not can_be_organised:
            terminal.print_error(
                "Caution! We recommend handling surfaces with 3 or 4 corners."
            )
        # specify if it is necessary to recombine bonding surfaces
        use_transfinite = ("HEXA" in elem_type or "PRISM" in elem_type) and len(
            contour1.geoms
        ) in [3, 4]

        # construct loops, lines and points for contour1 and contour2
        loop1, lines1, points1 = self._create_loop_from_geom(contour1)
        loop2, lines2, points2 = self._create_loop_from_geom(contour2)

        surf1 = factory.addSurfaceFilling(
            loop1
        )  # here we dont use self._create_surfaces()
        surf2 = factory.addSurfaceFilling(loop2)

        # organize the mesh generation
        if use_transfinite:
            if len(num_elems) == 0:
                num_elems = [
                    int(geom.length / geom.mesh_size) for geom in contour1.geoms
                ]
                assert len(num_elems) == len(lines1)
        # Here, the following function will synchronize the created entities
        self._organize_surfaces([surf1, surf2], elem_type, can_be_organised, num_elems)

        # create link between every points belonging to points1 and points2
        linking_lines: list[int] = [
            factory.addLine(pi, pj) for pi, pj in zip(points1, points2)
        ]

        linking_surfaces = self._create_linking_surfaces(
            lines1, points1, lines2, points2, linking_lines, elem_type, n_layers
        )

        # append entities together
        points = [*points1, *points2]
        lines = [*lines1, *lines2, *linking_lines]
        surfaces = [surf1, surf2, *linking_surfaces]

        shell = factory.addSurfaceLoop(surfaces)
        factory.addVolume([shell])

        if use_transfinite:
            self._synchronize()
            gmsh.model.mesh.setTransfiniteVolume(shell, points)

        tic.tac("Mesh", "Link contours", self.__verbosity)

        # get entities
        entities = self.get_entities(points, lines, surfaces, [shell])

        return entities

    @staticmethod
    def get_entities(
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

    def create_mesh_from_file(
        self,
        mesh: str,
        set_physical_groups_from_entities=True,
        mesh_order: int = None,
        coef=1.0,
    ) -> Mesh:
        """Creates the mesh from an .msh file.

        Parameters
        ----------
        mesh : str
            .msh file
        set_physical_groups_from_entities : bool, optional
            reconstruct physical groups from gmsh entities, by default True.
            Each entity becomes a physical group named ``f"{P|L|S|V}{tag}"`` where ``tag`` is the entity's own gmsh tag (so a volume entity with tag 3 becomes ``"V3"``). Existing physical-group names are preserved.
        mesh_order : int, optional
            mesh order to use in `gmsh.model.mesh.setOrder(mesh_order)``, by default None
        coef : float, optional
            coef applied to the node coordinates, by default 1.0

        Returns
        -------
        Mesh
            Created mesh
        """

        self._init_gmsh()

        tic = Tic()

        gmsh.open(mesh)

        if mesh_order is not None:
            gmsh.model.mesh.setOrder(mesh_order)

        tic.tac("Mesh", "Mesh import", self.__verbosity)

        if set_physical_groups_from_entities:
            existing_names = {
                gmsh.model.getPhysicalName(dim, tag)
                for dim, tag in gmsh.model.getPhysicalGroups()
            }
            for dim, tag in gmsh.model.getEntities():
                name = f"{self.__dict_name_dim[dim]}{tag}"
                if name in existing_names:
                    continue
                gmsh.model.addPhysicalGroup(dim, [tag], name=name)

        return self._get_mesh(coef)

    def create_mesh_from_part(
        self,
        file: str,
        dim: int,
        mesh_size=0.0,
        elem_type: ElemType | None = None,
        refine_geoms=None,
        path="",
    ) -> Mesh:
        """Creates the mesh from .stp or .igs files.\n
        You can only use triangles or tetrahedrons.

        Parameters
        ----------
        file : str
            .stp or .igs files.\n
            Note that for igs files, entities cannot be recovered.
        mesh_size : float, optional
            mesh size, by default 0.0
        elem_type : ElemType, optional
            element type, by default "TRI3" or "TETRA4" depending on dim.
        refine_geoms : list[Domain|Circle|str]
            geometric objects to refine the mesh
        path : str, optional
            path used to save the meshfile, by default "" does not save the mesh

        Returns
        -------
        Mesh
            Created mesh
        """

        # Allow other meshes -> this seems impossible - you have to create the mesh using gmsh to control the type of element.

        if refine_geoms is None:
            refine_geoms = [None]
        __does_not_work = [
            ElemType.HEXA8.name,
            ElemType.HEXA20.name,
            ElemType.PRISM6.name,
            ElemType.PRISM15.name,
        ]  # keep .name to improve error display
        if elem_type is None:
            elem_type = ElemType.TRI3 if dim == 2 else ElemType.TETRA4
        elif elem_type in __does_not_work:
            from ..utilities.terminal import print_error

            print_error(
                f"It is not possible to mesh an imported part with the following elements: {__does_not_work}"
            )
            elem_type = (
                ElemType.TETRA4
                if elem_type in [ElemType.HEXA8, ElemType.HEXA20]
                else ElemType.TETRA10
            )
            print_error(f"\nThe part will be meshed with {elem_type} elements.")

        self._init_gmsh()  # Only work with occ !! Do not change

        assert mesh_size >= 0.0, "Must be greater than or equal to 0."
        self.__check_type(dim, elem_type)

        tic = Tic()

        factory = self._factory

        if ".stp" in file or ".igs" in file:
            factory.importShapes(file)  # type: ignore
        else:
            print("Must be a .stp or .igs file")

        if mesh_size > 0:
            self.set_mesh_size(mesh_size)

        self._refine_mesh(refine_geoms, mesh_size)

        self._set_physical_groups(
            set_points=False, set_lines=True, set_surfaces=True, set_volumes=False
        )

        gmsh.option.setNumber("Mesh.MeshSizeMin", mesh_size)
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size)

        tic.tac("Mesh", "File import", self.__verbosity)

        self._generate_mesh(dim, elem_type, path=path)

        return self._get_mesh()

    @singledispatchmethod
    def __create_crack(
        self, geom: _Geom
    ) -> tuple[
        list[int], list[int], list[int], list[int], list[int], list[int], list[int]
    ]:
        """Creates the crack in gmsh.\n
        returns surfaces, lines, points, cracks_2d, cracks_1d, open_lines, open_points
        """
        raise TypeError(
            f"A crack cannot be a {type(geom).__name__}: "
            "must be a Line, Points, a CircleArc or a Contour."
        )

    @__create_crack.register(Line)
    def __create_crack_from_line(self, crack: Line):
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
        open_lines = None
        open_points = None

        if crack.is_open:
            cracks_1d = lines
            open_points = []
            if pt1.is_open:
                open_points.append(p1)
            if pt2.is_open:
                open_points.append(p2)

        return None, lines, points, None, cracks_1d, open_lines, open_points

    @__create_crack.register(Points)
    def __create_crack_from_points(self, crack: Points):
        # 1D CRACK
        # create lines and points
        loop, lines, points, open_lns, open_pts = self._create_contour(
            crack.get_contour()
        )

        # remove the last line
        self._factory.remove([(1, loop), (1, lines[-1])])
        lines = lines[:-1]

        cracks_1d = None
        open_lines = None
        open_points = None

        if crack.is_open:
            cracks_1d = lines
            open_lines = open_lns
            open_points = open_pts

        return None, lines, points, None, cracks_1d, open_lines, open_points

    @__create_crack.register(CircleArc)
    def __create_crack_from_circle_arc(self, crack: CircleArc):
        # 1D CRACK
        factory = self._factory

        # create points
        p_c = factory.addPoint(*crack.center.coord, meshSize=crack.mesh_size)
        p1 = factory.addPoint(*crack.pt1.coord, meshSize=crack.mesh_size)
        p2 = factory.addPoint(*crack.pt2.coord, meshSize=crack.mesh_size)
        p3 = factory.addPoint(*crack.pt3.coord, meshSize=crack.mesh_size)
        points = [p1, p2, p3]

        # create lines
        line1 = factory.addCircleArc(p1, p_c, p3)
        line2 = factory.addCircleArc(p3, p_c, p2)
        lines = [line1, line2]

        cracks_1d = None
        open_lines = None
        open_points = None

        if crack.is_open:
            cracks_1d = lines
            open_points = []
            if crack.pt1.is_open:
                open_points.append(p1)
            if crack.pt2.is_open:
                open_points.append(p2)
            if crack.pt3.is_open:
                open_points.append(p3)

        factory.remove([(0, p_c)], False)

        return None, lines, points, None, cracks_1d, open_lines, open_points

    @__create_crack.register(Contour)
    def __create_crack_from_contour(self, crack: Contour):
        # 2D CRACK
        # get lines and points
        loop, lines, points, open_lns, open_pts = self._create_contour(crack)

        # create surfaces
        try:
            surf = self._create_surface_from_loops([loop])
        except Exception:
            surf = self._factory.addSurfaceFilling(loop)
        surfaces = [surf]

        cracks_2d = None
        open_lines = None
        open_points = None

        if crack.is_open:
            cracks_2d = surfaces
            open_lines = open_lns
            open_points = open_pts

        return surfaces, lines, points, cracks_2d, None, open_lines, open_points

    def _set_cracks_physical_groups(
        self, cracks: list[CrackCompatible], entities: list[tuple]
    ) -> tuple[int | None, int | None, int | None, int | None]:
        """Creates physical groups for cracks embeded in existing gmsh entities.\n
        returns crack_lines, crack_surfaces, open_points, open_lines
        """

        assert isinstance(cracks, Iterable), (
            "cracks must be a list of geometric objects."
        )

        self._geoms.extend(cracks)

        factory = self._factory

        if len(cracks) == 0:
            return None, None, None, None  # type: ignore [return-value]

        # lists containing open entities
        cracks_1d = []
        cracks_0d_open = []
        cracks_2d = []
        cracks_1d_open = []

        entities_0d = []
        entities_1d = []
        entities_2d = []

        for crack in cracks:
            (
                surfaces,
                lines,
                points,
                new_cracks_2d,
                new_cracks_1d,
                crack_open_lines,
                crack_open_points,
            ) = self.__create_crack(crack)

            # add entities
            if surfaces is not None:
                entities_2d.extend(surfaces)
            if lines is not None:
                entities_1d.extend(lines)
            if points is not None:
                entities_0d.extend(points)

            # add cracks
            if new_cracks_2d is not None:
                cracks_2d.extend(new_cracks_2d)
            if new_cracks_1d is not None:
                cracks_1d.extend(new_cracks_1d)

            # add open lines and points
            if crack_open_lines is not None:
                cracks_1d_open.extend(crack_open_lines)
            if crack_open_points is not None:
                cracks_0d_open.extend(crack_open_points)

        new_entities = [(0, point) for point in entities_0d]
        new_entities.extend([(1, line) for line in entities_1d])
        new_entities.extend([(2, surf) for surf in entities_2d])

        if factory == gmsh.model.occ:
            o, m = gmsh.model.occ.fragment(entities, new_entities, removeTool=False)

        self._synchronize()  # mandatory

        crack_lines: int | None = (
            gmsh.model.addPhysicalGroup(1, cracks_1d) if len(cracks_1d) > 0 else None
        )
        crack_surfaces: int | None = (
            gmsh.model.addPhysicalGroup(2, cracks_2d) if len(cracks_2d) > 0 else None
        )

        open_points: int | None = (
            gmsh.model.addPhysicalGroup(0, cracks_0d_open)
            if len(cracks_0d_open) > 0
            else None
        )
        open_lines: int | None = (
            gmsh.model.addPhysicalGroup(1, cracks_1d_open)
            if len(cracks_1d_open) > 0
            else None
        )

        return crack_lines, crack_surfaces, open_points, open_lines

    @_raise_mesh_error
    def create_mesh_1d(
        self,
        lines: ContourCompatible | Contour | list,
        elem_type: ElemType = ElemType.SEG2,
        additional_points: list[Point] | None = None,
        path: str = "",
    ) -> Mesh:
        """Creates a 1D mesh from lines.

        Parameters
        ----------
        lines : Line | CircleArc | Points | Contour | list
            geom objects meshed as curves. A Contour is meshed as the geoms it is made of.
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

        if additional_points is None:
            additional_points = []
        if isinstance(lines, _Geom):
            lines = [lines]
        assert isinstance(lines, Iterable), "lines must be a list of geometric objects."

        geoms: list[ContourCompatible] = []
        for line in lines:
            geoms.extend(line.geoms if isinstance(line, Contour) else [line])
        assert all(isinstance(geom, (Line, CircleArc, Points)) for geom in geoms), (
            "lines must be Line, CircleArc, Points or Contour objects."
        )

        self._init_gmsh()
        self.__check_type(1, elem_type)

        tic = Tic()

        self._geoms.extend(geoms)

        factory = self._factory

        for geom in geoms:
            p1 = factory.addPoint(*geom.pt1.coord, meshSize=geom.mesh_size)
            p2 = factory.addPoint(*geom.pt2.coord, meshSize=geom.mesh_size)
            self._create_lines(geom, p1, p2)

        mesh_sizes = [geom.mesh_size for geom in geoms if geom.mesh_size > 0]
        self._add_additional_points(1, additional_points, min(mesh_sizes, default=0.0))

        # lines must be tagged like the surfaces and volumes of the other mesh
        # methods: untagged elements are dropped by the exporters (Ensight)
        self._set_physical_groups()

        tic.tac("Mesh", "Geometry", self.__verbosity)

        self._generate_mesh(1, elem_type, path=path)

        return self._get_mesh()

    def create_mesh_beams(
        self,
        beams: list["_Beam"],  # type: ignore
        elem_type=ElemType.SEG3,
        additional_points: list[Point] | None = None,
        path: str = "",
    ) -> Mesh:
        """Creates a beam mesh.

        Parameters
        ----------
        beams : list[_Beam]
            list of Beams
        elem_type : ElemType, optional
            element type, by default "SEG3" ["SEG2", "SEG3", "SEG4", "SEG5"]
        additional_points : list[Point]
            additional points that will be added to the mesh. WARNING: points must be within the domain.
        path : str, optional
            path used to save the meshfile, by default "" does not save the mesh

        Returns
        -------
        Mesh
            Created mesh
        """

        if additional_points is None:
            additional_points = []
        assert isinstance(beams, Collection), "beams must be a list of beams."

        mesh = self.create_mesh_1d(
            [beam.line for beam in beams], elem_type, additional_points, path
        )

        for beam in beams:
            nodes = mesh.get_nodes_line(beam.line)
            for group_elem in mesh.get_list_group_elem():
                group_elem.set_tag(nodes, beam.name)

        return mesh

    def __get_hollow_and_filled_loops(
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
        hollow_loops = []
        filled_loops = []
        for objet_geom in inclusions:
            loop = self._create_loop_from_geom(objet_geom)[0]  # type: ignore

            if not objet_geom.is_filled:
                hollow_loops.append(loop)
            else:
                filled_loops.append(loop)

        return hollow_loops, filled_loops

    @_raise_mesh_error
    def create_mesh_2d(
        self,
        contour: GeomCompatible,
        inclusions: list[GeomCompatible] | None = None,
        elem_type: ElemType = ElemType.TRI3,
        cracks: list[CrackCompatible] | None = None,
        refine_geoms: list[RefineCompatible] | None = None,
        is_organised=False,
        additional_surfaces: list[GeomCompatible] | None = None,
        additional_lines: list[Line | CircleArc] | None = None,
        additional_points: list[Point] | None = None,
        path="",
    ) -> Mesh:
        """Creates a 2D mesh from a contour and inclusions that must form a closed plane surface.

        Parameters
        ----------
        contour : Domain | Circle | Points | Contour
            geom object
        inclusions : list[Domain | Circle | Points | Contour], optional
            list of hollow and filled geom objects inside the domain
        elem_type : ElemType, optional
            element type, by default "TRI3" ["TRI3", "TRI6", "TRI10", "TRI15", "QUAD4", "QUAD8", "QUAD9"]
        cracks : list[Line | Points | Contour | CircleArc]
            list of geom object used to create open or closed cracks
        refine_geoms : list[Domain|Circle|str], optional
            list of geom object for mesh refinement, by default []
        is_organised : bool, optional
            mesh is organized, by default False
        additional_surfaces : list[Domain | Circle | Points | Contour]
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

        # this function only work for occ factory (# .fragment() & .getEntities())
        if inclusions is None:
            inclusions = []
        if cracks is None:
            cracks = []
        if refine_geoms is None:
            refine_geoms = []
        if additional_surfaces is None:
            additional_surfaces = []
        if additional_lines is None:
            additional_lines = []
        if additional_points is None:
            additional_points = []
        self._init_gmsh("occ")
        self.__check_type(2, elem_type)

        tic = Tic()

        factory = self._factory

        self._create_surfaces(contour, inclusions)
        self._add_additional_surfaces(2, additional_surfaces)
        self._add_additional_lines(2, additional_lines)
        self._add_additional_points(2, additional_points, contour.mesh_size)

        # Recover 2D entities
        entities_2d = factory.getEntities(2)  # type: ignore

        # Crack creation
        crack_lines, __, open_points, __ = self._set_cracks_physical_groups(
            cracks, entities_2d
        )

        self._organize_all_surfaces(elem_type, is_organised, contour.mesh_size)

        self._refine_mesh(refine_geoms, contour.mesh_size)

        self._set_physical_groups()

        tic.tac("Mesh", "Geometry", self.__verbosity)

        self._generate_mesh(
            2, elem_type, crack_lines=crack_lines, open_points=open_points, path=path
        )

        return self._get_mesh()

    @_raise_mesh_error
    def create_mesh_extrusion(
        self,
        contour: GeomCompatible,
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
        elem_type : ElemType, optional
            element type, by default "TETRA4" ["TETRA4", "TETRA10", "HEXA8", "HEXA20", "HEXA27", "PRISM6", "PRISM15", "PRISM18"]
        cracks : list[Line | Points | Contour | CircleArc]
            list of geom object used to create open or closed cracks
        refine_geoms : list[Domain|Circle|str], optional
            list of geom object for mesh refinement, by default []
        is_organised : bool, optional
            mesh is organized, by default False
        additional_surfaces : list[Domain | Circle | Points | Contour]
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

        # this function only work for occ factory (# .fragment() & .getEntities())
        if inclusions is None:
            inclusions = []
        if layers is None:
            layers = []
        if cracks is None:
            cracks = []
        if refine_geoms is None:
            refine_geoms = []
        if additional_surfaces is None:
            additional_surfaces = []
        if additional_lines is None:
            additional_lines = []
        if additional_points is None:
            additional_points = []
        self._init_gmsh()
        self.__check_type(3, elem_type)

        tic = Tic()

        factory = self._factory

        self._create_surfaces(contour, inclusions)
        self._add_additional_surfaces(2, additional_surfaces)
        self._add_additional_lines(2, additional_lines)
        self._add_additional_points(2, additional_points, contour.mesh_size)

        self._organize_all_surfaces(elem_type, is_organised, contour.mesh_size)

        # get created surfaces
        surfaces = [entity[1] for entity in factory.getEntities(2)]  # type: ignore

        self._extrude(
            surfaces=surfaces, extrude=extrude, elem_type=elem_type, layers=layers
        )

        # get 3D entities
        entities_3d = factory.getEntities(3)  # type: ignore

        # create cracks
        crack_lines, crack_surfaces, open_points, open_lines = (
            self._set_cracks_physical_groups(cracks, entities_3d)
        )

        self._refine_mesh(refine_geoms, contour.mesh_size, extrude=extrude)

        self._set_physical_groups()

        tic.tac("Mesh", "Geometry", self.__verbosity)

        self._generate_mesh(
            3,
            elem_type,
            path=path,
            crack_lines=crack_lines,
            crack_surfaces=crack_surfaces,
            open_points=open_points,
            open_lines=open_lines,
        )

        return self._get_mesh()

    @_raise_mesh_error
    def create_mesh_revolution(
        self,
        contour: GeomCompatible,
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
        elem_type : ElemType, optional
            element type, by default "TETRA4" ["TETRA4", "TETRA10", "HEXA8", "HEXA20", "HEXA27", "PRISM6", "PRISM15", "PRISM18"]
        cracks : list[Line | Points | Contour | CircleArc]
            list of geom object used to create open or closed cracks
        refine_geoms : list[Domain|Circle|str], optional
            list of geom object for mesh refinement, by default []
        is_organised : bool, optional
            mesh is organized, by default False
        additional_surfaces : list[Domain | Circle | Points | Contour]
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

        # this function only work for occ factory (# .fragment() & .getEntities())
        if inclusions is None:
            inclusions = []
        if layers is None:
            layers = [30]
        if cracks is None:
            cracks = []
        if refine_geoms is None:
            refine_geoms = []
        if additional_surfaces is None:
            additional_surfaces = []
        if additional_lines is None:
            additional_lines = []
        if additional_points is None:
            additional_points = []
        self._init_gmsh()
        self.__check_type(3, elem_type)

        tic = Tic()

        factory = self._factory

        self._create_surfaces(contour, inclusions)
        self._add_additional_surfaces(2, additional_surfaces)
        self._add_additional_lines(2, additional_lines)
        self._add_additional_points(2, additional_points, contour.mesh_size)

        self._organize_all_surfaces(elem_type, is_organised, contour.mesh_size)

        # get created surfaces
        surfaces = [entity[1] for entity in factory.getEntities(2)]  # type: ignore

        self._revolve(
            surfaces=surfaces,
            point=point,
            direction=direction,
            angle=angle,
            elem_type=elem_type,
            layers=layers,
        )

        # get 3D entities
        entities_3d = factory.getEntities(3)  # type: ignore

        # create crack
        crack_lines, crack_surfaces, open_points, open_lines = (
            self._set_cracks_physical_groups(cracks, entities_3d)  # type: ignore
        )

        self._refine_mesh(refine_geoms, contour.mesh_size)

        self._set_physical_groups()

        tic.tac("Mesh", "Geometry", self.__verbosity)

        self._generate_mesh(
            3,
            elem_type,
            path=path,
            crack_lines=crack_lines,
            crack_surfaces=crack_surfaces,
            open_points=open_points,
            open_lines=open_lines,
        )

        return self._get_mesh()

    def create_pos_file(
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

        self._init_gmsh()

        view = gmsh.view.add("scalar points")

        gmsh.view.addListData(view, "SP", coord.shape[0], data.ravel())

        path = paths.join(folder, f"{filename}.pos", mkdir=True)

        gmsh.view.write(view, path)

        return path

    def set_mesh_size(self, mesh_size: float) -> None:
        """Sets the mesh size"""
        self._synchronize()  # mandatory
        gmsh.model.mesh.setSize(self._factory.getEntities(0), mesh_size)  # type: ignore

    def _refine_mesh(
        self,
        refine_geoms: list[RefineCompatible],
        mesh_size: float,
        extrude=None,
    ) -> None:
        """Sets a background mesh

        Parameters
        ----------
        refine_geoms : list[Domain|Circle|str]
            Geometric objects to refine de background mesh
        mesh_size : float
            size of elements outside the domain
        extrude : list[float]
            extrusion vector, by default [0,0,1]
        """

        # See t10.py in the gmsh tutorials
        # https://gitlab.onelab.info/gmsh/gmsh/blob/master/tutorials/python/t10.py

        if extrude is None:
            extrude = [0, 0, 1]
        assert isinstance(refine_geoms, Iterable), (
            "refine_geoms must be a list of geometric objects."
        )

        if refine_geoms is None or len(refine_geoms) == 0:
            return

        self._geoms.extend(geom for geom in refine_geoms if isinstance(geom, _Geom))

        fields = list(gmsh.model.mesh.field.list())

        for geom in refine_geoms:
            if isinstance(geom, Domain):
                coord = np.array([point.coord for point in geom.points])

                field = gmsh.model.mesh.field.add("Box")
                gmsh.model.mesh.field.setNumber(field, "VIn", geom.mesh_size)
                gmsh.model.mesh.field.setNumber(field, "VOut", mesh_size)
                gmsh.model.mesh.field.setNumber(field, "XMin", coord[:, 0].min())
                gmsh.model.mesh.field.setNumber(field, "XMax", coord[:, 0].max())
                gmsh.model.mesh.field.setNumber(field, "YMin", coord[:, 1].min())
                gmsh.model.mesh.field.setNumber(field, "YMax", coord[:, 1].max())
                gmsh.model.mesh.field.setNumber(field, "ZMin", coord[:, 2].min())
                gmsh.model.mesh.field.setNumber(field, "ZMax", coord[:, 2].max())

            elif isinstance(geom, Circle):
                p_c = geom.center
                field = gmsh.model.mesh.field.add("Cylinder")
                gmsh.model.mesh.field.setNumber(field, "VIn", geom.mesh_size)
                gmsh.model.mesh.field.setNumber(field, "VOut", mesh_size)
                gmsh.model.mesh.field.setNumber(field, "Radius", geom.diam / 2)
                gmsh.model.mesh.field.setNumber(field, "XCenter", p_c.x)
                gmsh.model.mesh.field.setNumber(field, "YCenter", p_c.y)
                gmsh.model.mesh.field.setNumber(field, "ZCenter", p_c.z)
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
                    "refine_geoms must be of type Domain, Circle, str(.pos file)"
                )

            fields.append(field)  # type: ignore

        # Let's use the minimum of all the fields as the mesh size field:
        min_field = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(min_field, "FieldsList", fields)
        gmsh.model.mesh.field.setAsBackgroundMesh(min_field)

        # Finally, while the default "Frontal-Delaunay" 2D meshing algorithm
        # (Mesh.Algorithm = 6) usually leads to the highest quality meshes, the
        # "Delaunay" algorithm (Mesh.Algorithm = 5) will handle complex mesh size fields
        # better - in particular size fields with large element size gradients:
        gmsh.option.setNumber("Mesh.Algorithm", 5)

    @staticmethod
    def _set_mesh_order(elem_type: ElemType) -> None:
        """Sets the mesh order"""
        if elem_type in ["TRI3", "QUAD4"]:
            gmsh.model.mesh.setOrder(1)
        elif elem_type in [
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
            if elem_type in ["QUAD8", "HEXA20", "PRISM15"]:
                gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)
            gmsh.model.mesh.setOrder(2)
        elif elem_type in ["SEG4", "TRI10"]:
            gmsh.model.mesh.setOrder(3)
        elif elem_type in ["SEG5", "TRI15"]:
            gmsh.model.mesh.setOrder(4)

    def _set_mesh_algorithm(self, elem_type: ElemType) -> None:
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

        if elem_type in ElemType.get_list_elem_type(
            1
        ) or elem_type in ElemType.get_list_elem_type(2):
            mesh_option = "Mesh.Algorithm"
            mesh_algorithm = 6  # 6: Frontal-Delaunay
        elif elem_type in ElemType.get_list_elem_type(3):
            mesh_option = "Mesh.Algorithm3D"
            mesh_algorithm = 1  # 1: Delaunay
        else:
            raise ValueError("unknown elem_type")

        gmsh.option.setNumber(mesh_option, mesh_algorithm)
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)

    def _raise_mesh_error(self, error: Exception) -> NoReturn:
        """Raises a MeshError naming the geom objects that were fed to the mesher."""

        names = ", ".join(geom.name for geom in self._geoms)
        message = str(error) or type(error).__name__
        # a failed generate can leave gmsh unable to mesh again: every later mesh would be empty
        if gmsh.isInitialized():
            gmsh.finalize()

        raise MeshError(
            f"gmsh could not mesh the geometry ({names}): {message}", self._geoms
        ) from error

    def _generate_mesh(
        self,
        dim: int,
        elem_type: ElemType,
        crack_lines: int | None = None,
        crack_surfaces: int | None = None,
        open_points: int | None = None,
        open_lines: int | None = None,
        path: str = "",
    ) -> None:
        """Generates the mesh with the available created entities.

        Parameters
        ----------
        dim : int
            mesh dimension (e.g 1, 2, 3)
        elem_type : ElemType
            element type
        crack_lines : int, optional
            physical group for crack lines (associated with open_points), by default None
        crack_surfaces : int, optional
            physical group for crack surfaces (associated with open_lines), by default None
        open_points: int, optional
            physical group for open points, by default None
        open_lines : int, optional
            physical group for open lines, by default None
        path : str, optional
            path used to save the meshfile, by default "" does not save the mesh
        """

        self._set_mesh_algorithm(elem_type)
        # self._factory.removeAllDuplicates()
        self._synchronize()  # mandatory

        tic = Tic()

        if mpi.RANK == 0:
            gmsh.model.mesh.generate(dim)

            tic.tac("Mesh", "gmsh.model.mesh.generate", self.__verbosity)

            # set mesh order
            Mesher._set_mesh_order(elem_type)

            if dim > 1:
                # remove all duplicated nodes and elements
                gmsh.model.mesh.removeDuplicateNodes()
                gmsh.model.mesh.removeDuplicateElements()
                tic.tac("Mesh", "Remove duplicate nodes and elements", self.__verbosity)

            if dim == 3 and self._factory is gmsh.model.occ:
                for _, volume in gmsh.model.getEntities(3):
                    gmsh.model.mesh.setOutwardOrientation(volume)

            # PLUGIN CRACK
            if crack_lines is not None:  # 1D CRACKS
                gmsh.plugin.setNumber("Crack", "Dimension", 1)
                gmsh.plugin.setNumber("Crack", "PhysicalGroup", crack_lines)
                if open_points is not None:
                    gmsh.plugin.setNumber(
                        "Crack", "OpenBoundaryPhysicalGroup", open_points
                    )
                gmsh.plugin.setNumber("Crack", "SwapOrientation", 1)
                gmsh.plugin.run("Crack")
                # DONT DELETE must be called for 1D and 2D cracks
                tic.tac("Mesh", "Run plugin crack (1D)", self.__verbosity)

            if crack_surfaces is not None:  # 2D CRACKS
                gmsh.plugin.setNumber("Crack", "Dimension", 2)
                gmsh.plugin.setNumber("Crack", "PhysicalGroup", crack_surfaces)
                if open_lines is not None:
                    gmsh.plugin.setNumber(
                        "Crack", "OpenBoundaryPhysicalGroup", open_lines
                    )
                gmsh.plugin.setNumber("Crack", "SwapOrientation", 1)
                gmsh.plugin.run("Crack")
                tic.tac("Mesh", "Run plugin crack (2D)", self.__verbosity)

            # Open gmsh interface if necessary
            if "-nopopup" not in sys.argv and self.__open_gmsh:
                gmsh.fltk.run()

            if path != "":
                # gmsh.write(paths.join([folder, "model.geo"])) # It doesn't seem to work, but that's okay
                self._synchronize()

                folder = paths.dirname(path)
                os.makedirs(folder, exist_ok=True)

                gmsh.write(path)
                tic.tac("Mesh", "gmsh.write", self.__verbosity)

        # gmsh accepted the geometry, so what follows can no longer fail because of it
        self._is_meshed = True

    def __get_coordinates_and_changes(
        self,
    ) -> tuple[_types.FloatArray, _types.IntArray]:
        """Returns coord and changes.\n

        - coord is a (nn, 3) array storing the coordinates of nn nodes in 3D space.
        - changes is a mapping array used to correct discontinuities in node numbering, such that correctedNodes = changes[nodes]
        """

        nodes, coord, _ = gmsh.model.mesh.getNodes()  # type: ignore

        nodes = np.array(nodes, dtype=int) - 1  # node numbers
        nn = nodes.shape[0]  # Number of nodes

        # Old method was boggling
        # The bugs have been fixed because I didn't properly organize the nodes when I created them
        # https://gitlab.onelab.info/gmsh/gmsh/-/issues/1926
        # thats why there is now 'changes' array because jumps in nodes may append when there is a open crack in the mesh

        # Organize nodes from smallest to largest
        sorted_idx = np.argsort(nodes)
        sorted_nodes = nodes[sorted_idx]

        # Here we will detect jumps in node numbering
        # Example nodes = [0 1 2 3 4 5 6 8]

        # Here we will detect the jump between 6 and 8.
        # diff = [0 0 0 0 0 0 0 1]
        diff = sorted_nodes - np.arange(nn)

        # Array that stores the changes
        # For example below -> Changes = [0 1 2 3 4 5 6 0 7]
        # changes is used such correctedNodes = changes[nodes]
        changes: _types.IntArray = np.zeros(nodes.max() + 1, dtype=int)
        changes[sorted_nodes] = sorted_nodes - diff

        # The coordinate matrix of all nodes used in the mesh is constructed
        coord = coord.reshape(-1, 3)[sorted_idx, :]

        return coord, changes

    def __get_connect(
        self, gmsh_id: int, changes: np.ndarray, tag: int = -1
    ) -> tuple[_types.IntArray, _types.IntArray]:
        """Returns (connect, element_tags) with ill-formed elements removed.

        element_tags are 0-based gmsh element tags, filtered together with
        connect so that element_tags[i] is the tag of the element described by
        connect[i]. This alignment is required by the MPI scatter of the group elements,
        which uses element_tags to map partition-entity tags back to connect
        rows.
        """

        # get element numbers and connection matrix
        element_tags, node_tags = gmsh.model.mesh.getElementsByType(gmsh_id, tag=tag)  # type: ignore
        element_tags = element_tags.astype(int) - 1
        node_tags -= 1  # connection matrix in shape (ne * npe) and starts at 0
        # Apply changes to correct jumps in nodes
        # Ensure that every node has corresponding coordinates.
        node_tags = changes[node_tags]  # DON'T REMOVE !!!!

        # Elements
        ne = element_tags.shape[0]  # number of elements
        npe = GroupElemFactory.get_elem_infos(gmsh_id)[1]  # nodes per element
        connect = node_tags.reshape(ne, npe)  # creates connect matrix

        if npe > 1:
            # compute the sampled minimal scaled jacobian
            min_sj = gmsh.model.mesh.getElementQualities(element_tags + 1, "minSJ")
            # remove ill-formed elements where min_sj == 0
            mask = min_sj != 0
            connect = connect[mask]
            element_tags = element_tags[mask]

        return connect, element_tags

    def __get_rank_elements(
        self, gmsh_id: int, dim: int, gmsh_elements: np.ndarray, num_processes: int
    ) -> list[_types.IntArray]:
        """Sorted connect rows of `gmsh_id` (of dimension `dim`) held by each partition, from the gmsh partition entities."""

        # gmsh_elements is the pre-partition snapshot of element tags aligned with connect rows; map_elements gives the connect row for each tag.
        map_elements = np.full(gmsh_elements.max() + 1, -1, dtype=int)
        map_elements[gmsh_elements] = np.arange(gmsh_elements.size)

        # pre-seed all ranks so a rank that owns no entity of this type ends up with an empty per-rank group_class instead of triggering KeyError downstream
        rank_element_sets: dict[int, set[int]] = {
            r: set() for r in range(num_processes)
        }
        for ent_dim, tag in gmsh.model.getEntities(dim):
            ranks = gmsh.model.getPartitions(ent_dim, tag) - 1  # starts at 0
            if len(ranks) == 0:
                continue
            entity_tags = gmsh.model.mesh.getElementsByType(gmsh_id, tag=tag)[0] - 1
            # drop partition-interface ghost elements that have no row in the pre-partition connect (tag out of map_elements range, or map_elements == -1)
            entity_tags = entity_tags[entity_tags < map_elements.size]
            idx = map_elements[entity_tags]
            idx = idx[idx >= 0]
            for rank in ranks:
                rank_element_sets[rank].update(idx)

        return [
            np.array(sorted(rank_element_sets[r]), dtype=int)
            for r in range(num_processes)
        ]

    @staticmethod
    def __get_node_owner(
        main_groups: list[tuple[_types.IntArray, list[_types.IntArray]]],
        num_coords: int,
    ) -> _types.IntArray:
        """Owning rank of each node: the lowest rank whose main-dimension elements use it, -1 for a node no main-dimension element uses (it carries no dof)."""
        node_owner = np.full(num_coords, -1, dtype=int)
        for connect, rank_elements in main_groups:
            for rank, idx_r in enumerate(rank_elements):
                nodes = np.unique(connect[idx_r])
                node_owner[nodes[node_owner[nodes] < 0]] = rank
        return node_owner

    @staticmethod
    def __get_held_elements(
        connect: _types.IntArray,
        rank_elements: list[_types.IntArray],
        node_owner: _types.IntArray,
    ) -> tuple[_types.IntArray, list[_types.IntArray]]:
        """Owner of each element, and the elements each partition holds: its own plus, as ghosts, every other element touching a node it owns."""
        elements = np.arange(connect.shape[0], dtype=int)
        # an element on several partitions (interface entities of a lower dimension) goes to the lowest
        element_owner = np.full(elements.size, -1, dtype=int)
        for rank, idx_r in reversed(list(enumerate(rank_elements))):
            element_owner[idx_r] = rank
        held = []
        for rank, idx_r in enumerate(rank_elements):
            # assembly keeps the owned rows only, so every element touching an owned node must be local, whichever rank holds it
            others = np.setdiff1d(elements, idx_r, assume_unique=True)
            ghost_idx = others[(node_owner[connect[others]] == rank).any(axis=1)]
            held.append(np.union1d(idx_r, ghost_idx))
        return element_owner, held

    def __get_dict_group_elems(
        self, num_processes: int, coef: float
    ) -> list[dict[ElemType, "_GroupElem"]]:
        """Builds one `{elem_type: _GroupElem}` dict per partition from the current gmsh model.

        Works straight from the gmsh model — the global `Mesh` is never assembled, which is what keeps the partitioned path memory-bounded. `num_processes == 1` returns the unpartitioned mesh as a single-item list.

        Parameters
        ----------
        num_processes : int
            number of partitions, independent of mpi.SIZE
        coef : float
            coef applied to the node coordinates
        """

        tic = Tic()

        mesh_dim = gmsh.model.getDimension()
        element_types = gmsh.model.mesh.getElementTypes()

        coordinates, changes = self.__get_coordinates_and_changes()
        coordinates *= coef

        # Compute connect before partitioning: gmsh.model.mesh.partition adds
        # ghost / partition-boundary elements whose synthetic tags break
        # gmsh.model.mesh.getElementQualities inside __get_connect, and
        # would shift the connect-array indexing in __get_held_elements.
        dict_connect: dict[int, tuple[_types.IntArray, _types.IntArray]] = {
            gmsh_id: self.__get_connect(gmsh_id, changes) for gmsh_id in element_types
        }

        is_partitioned = num_processes > 1

        if is_partitioned:
            num_elements = np.concatenate(gmsh.model.mesh.getElements(mesh_dim)[1]).size
            assert num_processes <= num_elements, (
                f"num_processes must be less than or equal to {num_elements}!"
            )
            gmsh.model.mesh.partition(num_processes)
            tic.tac("Mesh", "gmsh.model.mesh.partition", self.__verbosity)
            dict_dim = {
                gmsh_id: gmsh.model.mesh.getElementProperties(gmsh_id)[1]
                for gmsh_id in element_types
            }
            rank_elements = {
                gmsh_id: self.__get_rank_elements(
                    gmsh_id, dict_dim[gmsh_id], tags, num_processes
                )
                for gmsh_id, (_, tags) in dict_connect.items()
            }
            # ownership comes from the main-dimension elements only: a lower-dimension element must not give a rank a node none of its volume elements uses
            node_owner = self.__get_node_owner(
                [
                    (connect, rank_elements[gmsh_id])
                    for gmsh_id, (connect, _) in dict_connect.items()
                    if dict_dim[gmsh_id] == mesh_dim
                ],
                coordinates.shape[0],
            )
            held = {
                gmsh_id: self.__get_held_elements(
                    connect, rank_elements[gmsh_id], node_owner
                )
                for gmsh_id, (connect, _) in dict_connect.items()
            }
            # each partition's nodes, sorted by global id: a node's local id is its position there; with their owners, one array of each shared by the partition's groups
            rank_nodes = []
            for rank in range(num_processes):
                connects = [np.empty(0, dtype=int)]
                for gmsh_id, (connect, _) in dict_connect.items():
                    held_elements = held[gmsh_id][1]
                    connects.append(connect[held_elements[rank]].ravel())
                rank_nodes.append(np.unique(np.concatenate(connects)))
            rank_owners = [node_owner[nodes] for nodes in rank_nodes]

        list_dict_group_elem: list[dict[ElemType, _GroupElem]] = [
            {} for _ in range(num_processes)
        ]

        for gmsh_id in element_types:
            connect, _ = dict_connect[gmsh_id]

            if is_partitioned:
                # each partition's elements in local ids, over its own coordinates
                element_owner, held_elements = held[gmsh_id]
                list_group_elem = []
                for rank, idx_r in enumerate(held_elements):
                    nodes = rank_nodes[rank]
                    group_elem = GroupElemFactory._create(
                        gmsh_id,
                        np.searchsorted(nodes, connect[idx_r]),
                        coordinates[nodes],
                    )
                    group_elem._set_partition(
                        idx_r,
                        element_owner[idx_r],
                        nodes,
                        rank_owners[rank],
                        rank,
                    )
                    list_group_elem.append(group_elem)
            else:
                # Note that each group of elements contains all coordinates.
                list_group_elem = [
                    GroupElemFactory._create(gmsh_id, connect, coordinates)
                ]

            # Here we'll retrieve the nodes and elements belonging to a group
            physical_groups = gmsh.model.getPhysicalGroups(list_group_elem[0].dim)

            for group in physical_groups:
                dim_g, tag = group

                name = gmsh.model.getPhysicalName(dim_g, tag)
                node_tags = gmsh.model.mesh.getNodesForPhysicalGroup(dim_g, tag)[0] - 1
                # If no node has been retrieved, move on to the nextPhysics group.
                if node_tags.size == 0:
                    continue
                # nodes associated with the group
                nodes_group = changes[node_tags]  # Apply change
                # add tag, on a partition its nodes in local ids
                for group_elem in list_group_elem:
                    if is_partitioned:
                        nodes = rank_nodes[group_elem.rank]
                        local = nodes_group[np.isin(nodes_group, nodes)]
                        group_elem.set_tag(np.searchsorted(nodes, local), name)
                    else:
                        group_elem.set_tag(nodes_group, name)

            for dict_group_elem, group_elem in zip(
                list_dict_group_elem, list_group_elem
            ):
                dict_group_elem[group_elem.elem_type] = group_elem

            elem_type = GroupElemFactory.get_elem_infos(gmsh_id)[0]
            tic.tac("Mesh", f"Create {elem_type}", self.__verbosity)

        tic.tac("Mesh", "Construct mesh object", self.__verbosity)

        return list_dict_group_elem

    def _get_mesh(self, coef: float = 1.0) -> Mesh:
        """Creates the mesh object from the created gmsh mesh.

        Under mpi the mesh is split into mpi.SIZE partitions on rank 0 and scattered, so the returned Mesh is this rank's view. Use `_get_meshes` to build a split of any size in a single process.
        """

        use_mpi = mpi.CAN_USE_MPI and mpi.SIZE > 1

        if mpi.RANK == 0:
            list_dict_group_elem = self.__get_dict_group_elems(
                mpi.SIZE if use_mpi else 1, coef
            )
        else:
            list_dict_group_elem = None

        gmsh.finalize()

        if use_mpi:
            # scatter requires one item per rank, hence num_processes == mpi.SIZE above
            dict_group_elem = mpi.scatter(list_dict_group_elem, mpi.COMM)
            for group_elem in dict_group_elem.values():
                group_elem.is_partitioned = True
        else:
            dict_group_elem = list_dict_group_elem[0]  # type: ignore[index]

        mesh = Mesh(dict_group_elem, self.__verbosity)

        return mesh

    def _get_meshes(self, num_processes: int, coef: float = 1.0) -> list[Mesh]:
        """Creates the `num_processes` partitioned meshes from the created gmsh mesh, without scattering them.

        Same inputs as `_get_mesh`, but the partition count is decoupled from mpi.SIZE and every piece is returned, so a split can be built and inspected in a single process (no mpirun, mpi4py not required).

        Parameters
        ----------
        num_processes : int
            number of partitions, must be less than or equal to the number of elements
        coef : float, optional
            coef applied to the node coordinates, by default 1.0

        Returns
        -------
        list[Mesh]
            one mesh per partition, each holding its owned and ghost elements
        """

        assert num_processes >= 1, "num_processes must be greater than or equal to 1."

        list_dict_group_elem = self.__get_dict_group_elems(num_processes, coef)

        gmsh.finalize()

        return [
            Mesh(dict_group_elem, self.__verbosity)
            for dict_group_elem in list_dict_group_elem
        ]
