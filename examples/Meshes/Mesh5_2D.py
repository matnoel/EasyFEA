# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Mesh5_2D
========

Mesh of a 2D cracked part.
"""

# sphinx_gallery_thumbnail_number = 3

from EasyFEA import terminal, ElemType, Models, Simulations, PyVista
from EasyFEA.geoms import Point, Line, Points, Domain

if __name__ == "__main__":
    terminal.clear()

    L = 1
    openCrack = True

    contour = Domain(Point(), Point(L, L))

    # ----------------------------------------------
    # CRACK
    # ----------------------------------------------

    crack1 = Line(Point(L / 4, L / 2), Point(3 * L / 4, L / 2), is_open=openCrack)
    crack2 = Line(
        Point(0, L / 3, is_open=openCrack), Point(L / 2, L / 3), is_open=openCrack
    )
    crack3 = Line(
        Point(0, 2 * L / 3, is_open=openCrack),
        Point(L / 2, 2 * L / 3),
        is_open=openCrack,
    )
    crack4 = Line(Point(0, 4 * L / 5), Point(L, 4 * L / 5), is_open=False)
    crack5 = Points(
        [Point(L / 2, L / 5), Point(2 * L / 3, L / 5), Point(L, L / 10, is_open=True)],
        is_open=True,
    )

    cracks = [crack1, crack2, crack3, crack4, crack5]

    PyVista.Plot_Geoms([contour, *cracks]).show()

    mesh = contour.mesh_2d([], ElemType.TRI6, cracks)

    PyVista.Plot_Tags(mesh).show()

    # ----------------------------------------------
    # SIMU
    # ----------------------------------------------

    material = Models.Elastic.Isotropic(2)
    simu = Simulations.Elastic(mesh, material)

    simu.add_dirichlet(
        mesh.nodes_conditions(lambda x, y, z: y == 0), [0] * 2, simu.Get_unknowns()
    )
    simu.add_dirichlet(mesh.nodes_conditions(lambda x, y, z: y == L), [L * 0.05], ["y"])
    simu.Solve()
    PyVista.Plot(simu, "uy", 1, plotMesh=True).show()
