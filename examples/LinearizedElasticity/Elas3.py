# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Elas3
=====

Hydraulic dam subjected to water pressure and its own weight.
"""

import matplotlib.pyplot as plt
import numpy as np

from easyfea import terminal, viz, models, ElemType, simulations
from easyfea.geoms import Points

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # geom
    dim = 2
    h = 180  # m (thickness)
    thickness = 2 * h

    # model
    coef = 1e6
    E = 15000 * coef  # Pa (Young's modulus)
    v = 0.25  # Poisson's ratio

    # load
    g = 9.81  # m/s^2 (acceleration due to gravity)
    ro = 2400  # kg/m^3 (density)
    w = 1000  # kg/m^3 (density)

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    contour = Points([(0, 0), (h, 0), (0, h)], h / 10)

    if dim == 2:
        mesh = contour.create_mesh_2d([], ElemType.QUAD8)
        print(f"err area = {np.abs(mesh.area - h**2 / 2) / mesh.area:.3e}")
    elif dim == 3:
        mesh = contour.create_mesh_extrusion(
            [], [0, 0, -thickness], [3], ElemType.HEXA20
        )
        print(
            f"error volume = {np.abs(mesh.volume - h**2 / 2 * thickness) / mesh.volume:.3e}"
        )

    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_y0 = mesh.get_nodes_where(lambda x, y, z: y == 0)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    material = models.elastic.Isotropic(
        dim, E, v, plane_stress=False, thickness=thickness
    )
    simu = simulations.Elastic(mesh, material)

    simu.add_dirichlet(nodes_y0, [0] * dim, simu.get_unknowns())
    simu.add_surface_load(
        nodes_x0, [lambda x, y, z: w * g * (h - y)], ["x"], description="[w*g*(h-y)]"
    )
    simu.add_volume_load(mesh.nodes, [-ro * g], ["y"], description="[-ro*g]")

    sol = simu.solve()
    simu.save_iter()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    print(simu)

    viz.matplotlib.plot_mesh(simu, h / 10 / np.abs(sol.max()))
    viz.matplotlib.plot_boundary_conditions(simu)
    viz.matplotlib.plot(
        simu,
        "Svm",
        at_nodes=True,
        coef=1 / coef,
        num_colors=20,
    )

    plt.show()
