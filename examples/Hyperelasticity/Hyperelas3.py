# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Hyperelas3
==========

A L shape part undergoing bending deformation.
"""

# sphinx_gallery_thumbnail_number = -1

from easyfea import terminal, models, ElemType, simulations, viz
from easyfea.geoms import Point, Points

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------
    dim = 3

    # geom
    L = 250
    thickness = 50
    w = 50

    # load
    sig_max = 8 * 1e6 / (w * thickness)

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    mesh_size = L / 10

    p1 = Point(0, 0)
    p2 = Point(L, 0)
    p3 = Point(L, L, r=50)
    p4 = Point(2 * L - w, L)
    p5 = Point(2 * L, L)
    p6 = Point(2 * L, 2 * L)
    p7 = Point(2 * L - w, 2 * L)
    p8 = Point(0, 2 * L)

    contour = Points([p1, p2, p3, p4, p5, p6, p7, p8], mesh_size)

    if dim == 2:
        mesh = contour.create_mesh_2d([], ElemType.TRI3)
    else:
        mesh = contour.create_mesh_extrusion(
            [], [0, 0, -thickness], [3], ElemType.PRISM6
        )

    nodes_y0 = mesh.get_nodes_where(lambda x, y, z: y == 0)
    nodes_load = mesh.get_nodes_where(lambda x, y, z: x == 2 * L)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------
    elas = models.elastic.Isotropic(dim, E=210000, v=0.25, plane_stress=True)
    material = models.hyperelastic.SaintVenantKirchhoff(
        dim, elas.get_lambda(), elas.get_mu(), thickness=thickness
    )

    simu = simulations.Hyperelastic(mesh, material)

    simu.add_dirichlet(nodes_y0, [0] * dim, simu.get_unknowns())
    simu.add_surface_load(nodes_load, [sig_max], ["y"])

    simu.solve()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    viz.pyvista.plot_mesh(simu).show()
    viz.pyvista.plot_boundary_conditions(simu).show()
    viz.pyvista.plot(simu, "ux", deform_factor=1).show()
    viz.pyvista.plot(simu, "uy", deform_factor=1).show()

    print(simu)
