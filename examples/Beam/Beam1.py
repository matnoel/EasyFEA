# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Beam1
=====

Beam subjected to pure tensile loading.
"""

import matplotlib.pyplot as plt
import numpy as np

from easyfea import terminal, viz, models, Mesher, ElemType, simulations
from easyfea.geoms import Domain, Line

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # geom
    L = 10
    mesh_size = L / 10
    h = 0.1
    b = 0.1

    # model
    E = 200000e6
    v = 0.3
    rho = 7800
    beam_dim = 1

    # load
    g = 10
    q = rho * g * (h * b)
    F = 5000

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    # Create a section for the beam
    mesher = Mesher()
    section = mesher.create_mesh_2d(Domain((0, 0), (b, h)))

    p1 = (0, 0)
    p2 = (L, 0)
    line = Line(p1, p2, mesh_size)
    beam = models.beam.Isotropic(beam_dim, line, section, E, v)

    list_beam = [beam]
    mesh = mesher.create_mesh_beams(list_beam, elem_type=ElemType.SEG2)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    # Create the beam simulation
    simu = simulations.Beam(mesh, list_beam)
    dof_n = simu.get_num_dofs_per_node()

    # Apply boundary conditions
    simu.add_dirichlet(mesh.get_nodes_point(p1), [0] * dof_n, simu.get_unknowns())
    simu.add_line_load(mesh.nodes, [q], ["x"])
    simu.add_neumann(mesh.get_nodes_point(p2), [F], ["x"])

    # Solve the beam problem and get displacement results
    sol = simu.solve()
    simu.save_iter()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    viz.matplotlib.plot_mesh(simu, deform_factor=L / 10 / sol.max())
    viz.matplotlib.plot_boundary_conditions(simu)
    viz.matplotlib.plot(simu, "ux")

    # ------------------------
    # ux
    # ------------------------

    A = section.area
    x = np.linspace(0, L, 100)
    ux_x = lambda x: (F * x / (E * A)) + (rho * g * x / 2 / E * (2 * L - x))

    ux = simu.get_result("ux")
    x_n = mesh.coord[:, 0]
    err_ux = np.abs(ux_x(x_n) - ux).max() / np.abs(ux_x(L))
    terminal.print_color(f"\nerr ux: {err_ux * 100:.2e}%")

    ax_ux = viz.matplotlib.init_axes()
    ax_ux.plot(x, ux_x(x), label="Analytical", c="blue")
    ax_ux.scatter(x_n, ux, label="FE", c="red", marker="x", zorder=2)
    ax_ux.set_title("$u_x(x)$")
    ax_ux.legend()

    # ------------------------
    # N
    # ------------------------

    N_x = lambda x: F + q * (L - x)

    x_e = x_n[mesh.connect].mean(1)  # element centroid x-coords
    N = simu.get_result("N", at_nodes=False)
    err_n = np.abs(N_x(x_e) - N).max() / np.abs(N_x(x_e)).max()
    terminal.print_color(f"\nerr N: {err_n * 100:.2e}%")

    ax_n = viz.matplotlib.init_axes()
    ax_n.plot(x, N_x(x), label="Analytical", c="blue")
    ax_n.scatter(x_e, N, label="FE", c="red", marker="x", zorder=2)
    ax_n.set_title("$N(x)$")
    ax_n.legend()

    print(simu)

    plt.show()
