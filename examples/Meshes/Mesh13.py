# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Mesh13
======

Mesh a heterogeneous RVE with cracks.
"""

# sphinx_gallery_thumbnail_number = 2

from easyfea import terminal, ElemType, viz
from easyfea.geoms import Point, Line, Domain, Circle

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # geom
    L = 1

    # mesh
    elem_type = ElemType.TRI3
    mesh_size = L / 20

    # ----------------------------------------------
    # Functions
    # ----------------------------------------------

    def create_crack(
        pt1: tuple[float, float], pt2: tuple[float, float], is_open=True
    ) -> Line:
        """Creates a crack.

        Parameters
        ----------
        pt1 : tuple[float, float]
            Point 1 (x, y)
        pt2 : tuple[float, float]
            Point 2 (x, y)
        is_open : bool, optional
            The crack is open, by default True

        Returns
        -------
        Line
            The crack
        """

        assert len(pt1) == 2, "Must give 2 coordinates"
        assert len(pt2) == 2, "Must give 2 coordinates"

        pt1 = Point(*pt1)
        pt2 = Point(*pt2)

        return Line(pt1, pt2, mesh_size, is_open)

    def create_circle(pt: tuple[float, float], diam: float, is_filled=True) -> Circle:
        """Creates a circle.

        Parameters
        ----------
        pt : tuple[float, float]
            center point (x, y)
        diam : float
            diameter
        is_filled : bool, optional
            the enclosed region is filled (solid inclusion), by default True

        Returns
        -------
        Circle
            The circle
        """

        assert len(pt) == 2, "Must give 2 coordinates"

        center = Point(*pt)

        return Circle(center, diam, mesh_size / 2, is_filled=is_filled)

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    # contour
    contour = Domain(Point(), Point(L, L), mesh_size)

    # circles
    circle1 = create_circle((L / 4, L / 4), L / 10)
    circle2 = create_circle((3 * L / 4, L / 4), L / 8)
    circle3 = create_circle((3 * L / 4, 3 * L / 4), L / 6)
    circle4 = create_circle((L / 4, 3 * L / 4), L / 5)
    circle5 = create_circle((L / 2, L / 2), L / 3, is_filled=False)
    circle6 = create_circle((L, L), L / 6, is_filled=False)

    inclusions = [circle1, circle2, circle3, circle4, circle5]

    # cracks
    crack1 = create_crack((3 * L / 5, L / 10), (4 * L / 5, L / 10))
    crack2 = create_crack((L / 10, L / 2), (2 * L / 10, L / 2 - L / 10))
    crack3 = create_crack(
        (8 * L / 10, 5 * L / 10), (8 * L / 10 + L / 20, 5 * L / 10 + L / 20)
    )

    cracks = [crack1, crack2, crack3]

    viz.pyvista.plot_geoms([contour, *inclusions, *cracks, circle6]).show()

    # mesh
    mesh = contour.create_mesh_2d(
        inclusions, elem_type, cracks, additional_surfaces=[circle6]
    )

    # ----------------------------------------------
    # Display
    # ----------------------------------------------

    viz.pyvista.plot_mesh(mesh).show()
    viz.pyvista.plot_tags(mesh).show()
