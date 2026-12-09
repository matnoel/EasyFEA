# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Elas1
=====

A cantilever beam undergoing bending deformation.
"""

import matplotlib.pyplot as plt
import numpy as np

from easyfea import terminal, viz, models, ElemType, simulations
from easyfea.geoms import Domain

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # geom
    dim = 2
    L = 120  # mm
    h = 13
    Iz = h**4 / 12  # mm4

    # model
    E = 210000  # MPa (Young's modulus)
    v = 0.3  # Poisson's ratio
    coef = 1

    # load
    load = 800  # N

    # expected results
    W_an = 2 * load**2 * L / E / h**2 * (L**2 / h**2 + (1 + v) * 3 / 5)  # mJ
    uy_an = load * L**3 / (3 * E * Iz)

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    N = 3
    mesh_size = h / N

    domain = Domain((0, 0), (L, h), mesh_size)

    if dim == 2:
        mesh = domain.create_mesh_2d([], ElemType.QUAD9, is_organised=True)
    else:
        mesh = domain.create_mesh_extrusion(
            [], [0, 0, -h], [N], ElemType.HEXA27, is_organised=True
        )

    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_x_l = mesh.get_nodes_where(lambda x, y, z: x == L)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    material = models.elastic.Isotropic(dim, E, v, plane_stress=True, thickness=h)
    simu = simulations.Elastic(mesh, material)

    simu.add_dirichlet(nodes_x0, [0] * dim, simu.get_unknowns())
    simu.add_surface_load(nodes_x_l, [-load / h**2], ["y"])

    sol = simu.solve()
    simu.save_iter()

    uy_num = -simu.get_result("uy").min()
    W_num = simu.get_result("strain_energy")

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    print(simu)

    terminal.print_section("Result")

    print(f"err W : {np.abs(W_an - W_num) / W_an * 100:.2f} %")

    print(f"err uy : {np.abs(uy_an - uy_num) / uy_an * 100:.2f} %")

    viz.matplotlib.plot_mesh(simu, h / 2 / np.abs(sol).max())
    viz.matplotlib.plot_boundary_conditions(simu)
    viz.matplotlib.plot(
        simu,
        "uy",
        at_nodes=True,
        coef=1 / coef,
        num_colors=20,
    )
    viz.matplotlib.plot(simu, "Svm", plot_mesh=True, num_colors=11)

    plt.show()
