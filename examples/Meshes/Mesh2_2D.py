# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Mesh2_2D
========

Meshing a triangle.
"""

# sphinx_gallery_thumbnail_number = 2

from easyfea import terminal, ElemType, viz
from easyfea.geoms import Points

if __name__ == "__main__":
    terminal.clear()

    h = 180
    N = 5

    contour = Points([(0, 0), (h, 0), (0, h)], h / N)
    viz.pyvista.plot_geoms(contour).show()

    # "TRI3", "TRI6", "TRI10", "TRI15", "QUAD4", "QUAD8", "QUAD9"
    elem_type = ElemType.QUAD4
    mesh = contour.create_mesh_2d([], elem_type)
    plotter = viz.pyvista.plot_mesh(mesh)
    plotter.add_title(str(mesh))
    plotter.show()
