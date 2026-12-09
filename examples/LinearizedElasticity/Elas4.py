# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Elas4
=====

Plate with a hole subjected to uniform tensile loading.
"""

import matplotlib.pyplot as plt

from easyfea import terminal, viz, ElemType, models, simulations
from easyfea.geoms import Point, Points, Domain, Circle

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    dim = 2
    is_symmetric = True

    # geom
    a = 10
    L = 50
    h = 20
    thickness = 1

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    mesh_size = h / 4

    if is_symmetric:
        p0 = Point(0, 0, r=-a)
        p1 = Point(L, 0)
        p2 = Point(L, h)
        p3 = Point(0, h)
        contour = Points([p0, p1, p2, p3], mesh_size)
        inclusions = []
    else:
        p0 = Point(-L, -h)
        p1 = Point(L, h)
        contour = Domain(p0, p1, mesh_size)
        inclusions = [Circle(Point(), 2 * a, mesh_size)]

    if dim == 2:
        mesh = contour.mesh_2d(inclusions, elem_type=ElemType.TRI10)
    else:
        mesh = contour.mesh_extrude(
            inclusions, [0, 0, thickness], [1], ElemType.PRISM18
        )

    # ----------------------------------------------
    # Simu
    # ----------------------------------------------
    material = models.elastic.Isotropic(
        dim, E=210000, v=0.3, plane_stress=True, thickness=thickness
    )
    simu = simulations.Elastic(mesh, material)

    if is_symmetric:
        nodes_x0 = mesh.get_nodes_conditions(lambda x, y, z: x == 0)
        nodes_y0 = mesh.get_nodes_conditions(lambda x, y, z: y == 0)
        nodes_x_max = mesh.get_nodes_conditions(lambda x, y, z: x == L)
        simu.add_dirichlet(nodes_x0, [0], ["x"])
        simu.add_dirichlet(nodes_y0, [0], ["y"])
        simu.add_surface_load(nodes_x_max, [800 / 20], ["x"])
    else:
        nodes_x_max = mesh.get_nodes_conditions(lambda x, y, z: x == L)
        nodes_x_min = mesh.get_nodes_conditions(lambda x, y, z: x == -L)
        nodes_y0 = mesh.get_nodes_conditions(lambda x, y, z: y == 0)
        simu.add_dirichlet(nodes_y0, [0], ["y"])
        simu.add_surface_load(nodes_x_max, [800 / 20], ["x"])
        simu.add_surface_load(nodes_x_min, [-800 / 20], ["x"])

    simu.solve()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    ux_max = simu.result("ux").max()
    viz.matplotlib.plot_mesh(simu, deform_factor=2 / ux_max)
    viz.matplotlib.plot_boundary_conditions(simu)

    viz.matplotlib.plot(simu, "ux", num_colors=10)
    viz.matplotlib.plot(simu, "uy", num_colors=10)
    viz.matplotlib.plot(
        simu,
        "Svm",
        num_colors=10,
        at_nodes=False,
        plot_mesh=True,
    )

    print(simu)

    plt.show()
