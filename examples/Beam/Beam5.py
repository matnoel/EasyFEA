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

    p_a = (2 * L, 0)
    p_b = (L, 0)
    p_c = (L, L)
    p_d = (0, 0)
    p_e = (0, L)

    line1 = Line(p_a, p_c)
    line2 = Line(p_a, p_b)
    line3 = Line(p_b, p_c)
    line4 = Line(p_c, p_e)
    line5 = Line(p_b, p_d)
    line6 = Line(p_b, p_e)
    lines = [line1, line2, line3, line4, line5, line6]

    contour = Domain((-4 / 2, -8 / 2), (4 / 2, 8 / 2))
    section = Mesher().mesh_2d(contour)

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

    mesh = Mesher().mesh_beams(list_beam, ElemType.SEG2)
    # viz.matplotlib.plot_mesh(mesh)
    # viz.matplotlib.plot_tags(mesh)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------
    simu = simulations.Beam(mesh, list_beam)

    nodes_rigi = mesh.nodes_point(p_e)
    nodes_rigi = np.append(nodes_rigi, mesh.nodes_point(p_d))
    nodes_a = mesh.nodes_point(p_a)

    # link beams at specified points
    for point in [p_a, p_b, p_c]:
        nodes = mesh.nodes_point(point)
        first_nodes = nodes[0]
        others = nodes[1:]
        [simu.add_connection_hinged([first_nodes, n]) for n in others]

    simu.add_dirichlet(nodes_rigi, [0, 0], ["x", "y"])
    simu.add_neumann(nodes_a, [-4 * 9.81], ["y"])

    simu.solve()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    matrix_dep = simu.results_displacement_matrix()
    dep_max = np.max(np.linalg.norm(matrix_dep, axis=1))

    viz.matplotlib.plot_mesh(simu, deform_factor=10 / dep_max)
    viz.matplotlib.plot_mesh(section, title="Cross section")
    viz.matplotlib.plot_boundary_conditions(simu)
    viz.matplotlib.plot(simu, "ux", deform_factor=5 / dep_max)
    viz.matplotlib.plot(simu, "uy", deform_factor=5 / dep_max)
    viz.matplotlib.plot(simu, "urz", deform_factor=5 / dep_max)
    viz.matplotlib.plot(simu, "fx", deform_factor=5 / dep_max)
    viz.matplotlib.plot(simu, "fy", deform_factor=5 / dep_max)

    Sxx_e = simu.result("Sxx", at_nodes=False)
    N_e = simu.result("N", at_nodes=False)
    viz.matplotlib.plot(simu, Sxx_e, title="Sxx")
    viz.matplotlib.plot(simu, N_e, title="N")

    ux, uy, rz = simu.result("ux"), simu.result("uy"), simu.result("urz")
    fx, fy, cz = simu.result("fx"), simu.result("fy"), simu.result("cz")

    for i in range(5):
        print(f"\nNode {i} at {simu.mesh.coord[i]}")
        print(f"  ux={ux[i]:.2e} mm, uy={uy[i]:.2e} mm, rz={rz[i]:.2e} rad")
        print(f"  fx={fx[i]:.2e} N, fy={fy[i]:.2e} N, cz={cz[i]:.2e} N.mm")

    plt.show()
