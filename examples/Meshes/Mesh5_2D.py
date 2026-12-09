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

from easyfea import terminal, ElemType, models, simulations, viz
from easyfea.geoms import Point, Line, Points, Domain

if __name__ == "__main__":
    terminal.clear()

    L = 1
    open_crack = True

    contour = Domain(Point(), Point(L, L))

    # ----------------------------------------------
    # CRACK
    # ----------------------------------------------

    crack1 = Line(Point(L / 4, L / 2), Point(3 * L / 4, L / 2), is_open=open_crack)
    crack2 = Line(
        Point(0, L / 3, is_open=open_crack), Point(L / 2, L / 3), is_open=open_crack
    )
    crack3 = Line(
        Point(0, 2 * L / 3, is_open=open_crack),
        Point(L / 2, 2 * L / 3),
        is_open=open_crack,
    )
    crack4 = Line(Point(0, 4 * L / 5), Point(L, 4 * L / 5), is_open=False)
    crack5 = Points(
        [Point(L / 2, L / 5), Point(2 * L / 3, L / 5), Point(L, L / 10, is_open=True)],
        is_open=True,
    )

    cracks = [crack1, crack2, crack3, crack4, crack5]

    viz.pyvista.plot_geoms([contour, *cracks]).show()

    mesh = contour.mesh_2d([], ElemType.TRI6, cracks)

    viz.pyvista.plot_tags(mesh).show()

    # ----------------------------------------------
    # SIMU
    # ----------------------------------------------

    material = models.elastic.Isotropic(2)
    simu = simulations.Elastic(mesh, material)

    simu.add_dirichlet(
        mesh.get_nodes_conditions(lambda x, y, z: y == 0), [0] * 2, simu.get_unknowns()
    )
    simu.add_dirichlet(
        mesh.get_nodes_conditions(lambda x, y, z: y == L), [L * 0.05], ["y"]
    )
    simu.solve()
    viz.pyvista.plot(simu, "uy", 1, plot_mesh=True).show()
