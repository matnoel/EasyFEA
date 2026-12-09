# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Mesh3_3D
========

Meshing a 3D domain with hole.
"""

# sphinx_gallery_thumbnail_number = 2

from easyfea import terminal, ElemType, viz
from easyfea.geoms import Domain, Circle

if __name__ == "__main__":
    terminal.clear()

    contour = Domain((0, 0), (1, 1), 1 / 10)
    circle = Circle((1 / 2, 1 / 2), 1 / 3, 1 / 10, is_filled=False)
    viz.pyvista.plot_geoms([contour, circle]).show()

    # "TETRA4", "TETRA10", "HEXA8", "HEXA20", "HEXA27", "PRISM6", "PRISM15", "PRISM18"
    elem_type = ElemType.PRISM15
    mesh = contour.create_mesh_extrusion(
        [circle], [0, 0, 0.5], [3], elem_type, is_organised=True
    )
    viz.pyvista.plot_mesh(mesh).show()
