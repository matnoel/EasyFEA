# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
.. _Mesh11:

Mesh11
======

Meshing of a specimen for a spatially oriented tensile test.
"""

# sphinx_gallery_thumbnail_number = 2

import numpy as np

from easyfea import terminal, ElemType, viz
from easyfea.geoms import Point, Line, CircleArc, Contour, Domain

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # geom
    L = 1
    H = 2
    e = L * 0.5

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    p1 = Point(-L / 2)
    p2 = Point(L / 2)
    p3 = p2 + [0, H]
    p4 = p1 + [0, H]

    p5 = Point(e / 2, H / 2)
    p6 = Point(-e / 2, H / 2)

    l1 = Line(p1, p2)
    l2 = CircleArc(p2, p3, P=p5)
    l3 = Line(p3, p4)
    l4 = CircleArc(p4, p1, P=p6)

    contour = Contour([l1, l2, l3, l4])
    contour2 = Domain(p1 - [0, H / 2], p2, is_filled=True)
    contour3 = contour2.copy()
    contour3.translate(dy=H + H / 2)

    surfaces = [contour2, contour3]

    viz.pyvista.plot_geoms([contour, *surfaces]).show()

    mesh = contour.create_mesh_extrusion(
        [],
        [0, 0, e],
        [3],
        is_organised=True,
        elem_type=ElemType.HEXA8,
        additional_surfaces=surfaces,
    )

    # ----------------------------------------------
    # Update coords
    # ----------------------------------------------

    old_area = mesh.area
    mesh.rotate(-45, mesh.center)
    assert np.abs(mesh.area - old_area) / old_area <= 1e-12
    mesh.rotate(45, mesh.center, (1, 0))
    assert np.abs(mesh.area - old_area) / old_area <= 1e-12

    viz.pyvista.plot_mesh(mesh).show()
