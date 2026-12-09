# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Beam5
=====

Frame with six beams
"""

import matplotlib.pyplot as plt
import numpy as np

from easyfea import (
    terminal,
    viz,
    models,
    Mesher,
    ElemType,
    simulations,
)
from easyfea.geoms import Domain, Line

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # geom
    L = 100  # mm

    # model
    E = 276  # MPa
    v = 0.3
    beam_dim = 3  # must be >= 2

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    p1 = (2 * L, 0)
    p2 = (L, 0)
    p3 = (L, L)
    p4 = (0, 0)
    p5 = (0, L)

    line1 = Line(p1, p3)
    line2 = Line(p1, p2)
    line3 = Line(p2, p3)
    line4 = Line(p3, p5)
    line5 = Line(p2, p4)
    line6 = Line(p2, p5)
    lines = [line1, line2, line3, line4, line5, line6]

    contour = Domain((-4 / 2, -8 / 2), (4 / 2, 8 / 2))
    section = Mesher().create_mesh_2d(contour)

    list_beam = [
        models.beam.Isotropic(
            beam_dim,
            line,
            section,
            E,
            v,
        )
        for line in lines
    ]

    mesh = Mesher().create_mesh_beams(list_beam, ElemType.SEG2)
    # viz.matplotlib.plot_mesh(mesh)
    # viz.matplotlib.plot_tags(mesh)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------
    simu = simulations.Beam(mesh, list_beam)

    nodes_rigi = mesh.get_nodes_point(p5)
    nodes_rigi = np.append(nodes_rigi, mesh.get_nodes_point(p4))
    nodes_a = mesh.get_nodes_point(p1)

    # link beams at specified points
    for point in [p1, p2, p3]:
        nodes = mesh.get_nodes_point(point)
        first_nodes = nodes[0]
        others = nodes[1:]
        [simu.add_connection_hinged([first_nodes, n]) for n in others]

    simu.add_dirichlet(nodes_rigi, [0, 0], ["x", "y"])
    simu.add_neumann(nodes_a, [-4 * 9.81], ["y"])

    simu.solve()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    matrix_dep = simu.get_results_displacement_matrix()
    dep_max = np.max(np.linalg.norm(matrix_dep, axis=1))

    viz.matplotlib.plot_mesh(simu, deform_factor=10 / dep_max)
    viz.matplotlib.plot_mesh(section, title="Cross section")
    viz.matplotlib.plot_boundary_conditions(simu)
    viz.matplotlib.plot(simu, "ux", deform_factor=5 / dep_max)
    viz.matplotlib.plot(simu, "uy", deform_factor=5 / dep_max)
    viz.matplotlib.plot(simu, "urz", deform_factor=5 / dep_max)
    viz.matplotlib.plot(simu, "fx", deform_factor=5 / dep_max)
    viz.matplotlib.plot(simu, "fy", deform_factor=5 / dep_max)

    Sxx_e = simu.get_result("Sxx", at_nodes=False)
    N_e = simu.get_result("N", at_nodes=False)
    viz.matplotlib.plot(simu, Sxx_e, title="Sxx")
    viz.matplotlib.plot(simu, N_e, title="N")

    ux, uy, rz = simu.get_result("ux"), simu.get_result("uy"), simu.get_result("urz")
    fx, fy, cz = simu.get_result("fx"), simu.get_result("fy"), simu.get_result("cz")

    for i in range(5):
        print(f"\nNode {i} at {simu.mesh.coord[i]}")
        print(f"  ux={ux[i]:.2e} mm, uy={uy[i]:.2e} mm, rz={rz[i]:.2e} rad")
        print(f"  fx={fx[i]:.2e} N, fy={fy[i]:.2e} N, cz={cz[i]:.2e} N.mm")

    plt.show()
