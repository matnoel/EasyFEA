# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Mesh4_2D
========

Meshing a 2D bracket.
"""

# sphinx_gallery_thumbnail_number = 2

from easyfea import terminal, ElemType, viz
from easyfea.geoms import Point, Points

if __name__ == "__main__":
    terminal.clear()

    L = 120
    h = L * 0.3
    N = 8

    pt1 = Point(is_open=True, r=-10)
    pt2 = Point(x=L)
    pt3 = Point(x=L, y=h)
    pt4 = Point(x=h, y=h, r=10)
    pt5 = Point(x=h, y=L)
    pt6 = Point(y=L)
    pt7 = Point(x=h, y=h)

    contour = Points([pt1, pt2, pt3, pt4, pt5, pt6], h / N)
    viz.pyvista.plot_geoms(contour).show()

    # "TRI3", "TRI6", "TRI10", "TRI15", "QUAD4", "QUAD8",  "QUAD9"
    elem_type = ElemType.TRI10
    mesh = contour.create_mesh_2d([], elem_type)
    viz.pyvista.plot_mesh(mesh).show()
