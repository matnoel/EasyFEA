# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Elas2
=====

Bending bracket component.
"""

import matplotlib.pyplot as plt
import numpy as np

from easyfea import terminal, viz, models, ElemType, simulations
from easyfea.geoms import Point, Points

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # geom
    dim = 3
    L = 120  # mm
    h = L * 0.3

    # model
    E = 210000  # MPa (Young's modulus)
    v = 0.3  # Poisson's ratio
    coef = 1

    # load
    load = 800

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    # Define points and crack geometry for the mesh
    pt1 = Point(is_open=True, r=-10)
    pt2 = Point(x=L)
    pt3 = Point(x=L, y=h)
    pt4 = Point(x=h, y=h, r=10)
    pt5 = Point(x=h, y=L)
    pt6 = Point(y=L)
    pt7 = Point(x=h, y=h)

    contour = Points([pt1, pt2, pt3, pt4, pt5, pt6], h / 3)

    if dim == 2:
        mesh = contour.create_mesh_2d([], ElemType.TRI3)
    elif dim == 3:
        mesh = contour.create_mesh_extrusion(
            [], [0, 0, -h], [4], elem_type=ElemType.TETRA10
        )

    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_x_l = mesh.get_nodes_where(lambda x, y, z: x == L)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    material = models.elastic.Isotropic(dim, E, v, plane_stress=True, thickness=h)
    simu = simulations.Elastic(mesh, material)

    simu.add_dirichlet(nodes_x0, [0] * dim, simu.get_unknowns())
    simu.add_surface_load(nodes_x_l, [-800 / (h * h)], ["y"])

    sol = simu.solve()
    simu.save_iter()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    print(simu)

    viz.matplotlib.plot_mesh(simu, h / 2 / np.abs(sol).max())
    viz.matplotlib.plot_boundary_conditions(simu)
    viz.matplotlib.plot(
        simu,
        "Svm",
        at_nodes=True,
        coef=1 / coef,
        num_colors=20,
    )

    plt.show()
