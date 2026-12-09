# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Mesh1_3D
========

Meshing a 3D domain.
"""

# sphinx_gallery_thumbnail_number = 2

from easyfea import terminal, ElemType, viz
from easyfea.geoms import Point, Domain

if __name__ == "__main__":
    terminal.clear()

    contour = Domain((0, 0), Point(1, 1))
    viz.pyvista.plot_geoms(contour).show()

    # "TETRA4", "TETRA10", "HEXA8", "HEXA20", "HEXA27", "PRISM6", "PRISM15", "PRISM18"
    elem_type = ElemType.HEXA8
    mesh = contour.create_mesh_extrusion([], [0, 0, 0.5], [3], elem_type)
    viz.pyvista.plot_mesh(mesh).show()
