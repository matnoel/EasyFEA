# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Mesh7
=====

Meshing a 3D part in revolution.
"""

# sphinx_gallery_thumbnail_number = 2

import numpy as np

from easyfea import terminal, ElemType, viz
from easyfea.geoms import Point, Points, Circle, Line

if __name__ == "__main__":
    terminal.clear()

    width = 1
    height = 2
    radius = 1

    mesh_size = width / 5

    pt1 = Point(radius, 0, r=width / 3)
    pt2 = Point(radius + width, 0, r=width / 3)
    pt3 = Point(radius + width, height, r=-width / 3)
    pt4 = Point(radius, height, r=-width / 3)

    contour = Points([pt1, pt2, pt3, pt4], mesh_size)

    circle1 = Circle(Point(width / 2 + radius, height * 1 / 4), width / 3, width / 10)
    circle2 = Circle(Point(width / 2 + radius, height * 3 / 4), width / 3, width / 10)
    circle3 = Circle(
        Point(width / 2 + radius, height / 2), width / 3, width / 10, False
    )
    inclusions = [circle1, circle2, circle3]

    axis = Line(Point(), Point(radius / 3, height))
    axis.name = "rot axis"

    plotter = viz.pyvista.plot_geoms([contour, *inclusions, axis]).show()

    angle = 360 * 4 / 6

    perimeter = angle * np.pi / 180 * radius

    layers = [perimeter // mesh_size]

    mesh = contour.create_mesh_revolution(
        inclusions,
        axis.pt1,
        axis.pt2 - axis.pt1,
        angle,
        layers,
        ElemType.PRISM6,
    )
    viz.pyvista.plot_mesh(mesh).show()
