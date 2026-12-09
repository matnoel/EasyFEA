# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Mesh5_3D
========

Mesh of a 3D cracked part.
"""

# sphinx_gallery_thumbnail_number = 3

import matplotlib.pyplot as plt

from easyfea import terminal, ElemType, models, simulations, viz
from easyfea.geoms import Point, Line, Points, Domain, Contour

if __name__ == "__main__":
    terminal.clear()

    L = 1
    open_crack = True

    contour = Domain(Point(), Point(L, L))

    # ----------------------------------------------
    # CRACK
    # ----------------------------------------------

    line1 = Line(Point(L / 4, L / 2), Point(3 * L / 4, L / 2), is_open=open_crack)
    line2 = Line(line1.pt2, line1.pt2 + [0, 0.25, L])
    line3 = Line(line2.pt2, line1.pt1 + [0, 0.25, L], is_open=open_crack)
    line4 = Line(line3.pt2, line1.pt1)
    crack1 = Points(
        [
            Point(L / 2, L / 5, L),
            Point(2 * L / 3, L / 5, L),
            Point(L, L / 2, L, is_open=True),
        ],
        is_open=True,
    )

    cracks = [Contour([line1, line2, line3, line4], is_open=open_crack), crack1]

    viz.pyvista.plot_geoms([contour, *cracks]).show()

    # WARNING:
    # only works with TETRA4 and TETRA10
    # only works with nLayers = []
    mesh = contour.mesh_extrude([], [0, 0, L], [], ElemType.TETRA4, cracks)

    viz.pyvista.plot_tags(mesh).show()

    # ----------------------------------------------
    # SIMU
    # ----------------------------------------------

    material = models.elastic.Isotropic(3)
    simu = simulations.Elastic(mesh, material)

    simu.add_dirichlet(
        mesh.get_nodes_conditions(lambda x, y, z: y == 0), [0] * 3, simu.get_unknowns()
    )
    simu.add_dirichlet(
        mesh.get_nodes_conditions(lambda x, y, z: y == L), [L * 0.05], ["y"]
    )
    simu.solve()
    viz.pyvista.plot(simu, "uy", 1, plot_mesh=True).show()

    plt.show()
