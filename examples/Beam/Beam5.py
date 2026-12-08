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
    beamDim = 3  # must be >= 2

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    pA = (2 * L, 0)
    pB = (L, 0)
    pC = (L, L)
    pD = (0, 0)
    pE = (0, L)

    line1 = Line(pA, pC)
    line2 = Line(pA, pB)
    line3 = Line(pB, pC)
    line4 = Line(pC, pE)
    line5 = Line(pB, pD)
    line6 = Line(pB, pE)
    lines = [line1, line2, line3, line4, line5, line6]

    contour = Domain((-4 / 2, -8 / 2), (4 / 2, 8 / 2))
    section = Mesher().mesh_2d(contour)

    list_beam = [
        models.beam.Isotropic(
            beamDim,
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

    nodesRigi = mesh.nodes_point(pE)
    nodesRigi = np.append(nodesRigi, mesh.nodes_point(pD))
    nodesA = mesh.nodes_point(pA)

    # link beams at specified points
    for point in [pA, pB, pC]:
        nodes = mesh.nodes_point(point)
        firstNodes = nodes[0]
        others = nodes[1:]
        [simu.add_connection_hinged([firstNodes, n]) for n in others]

    simu.add_dirichlet(nodesRigi, [0, 0], ["x", "y"])
    simu.add_neumann(nodesA, [-4 * 9.81], ["y"])

    simu.solve()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    matrixDep = simu.results_displacement_matrix()
    depMax = np.max(np.linalg.norm(matrixDep, axis=1))

    viz.matplotlib.plot_mesh(simu, deform_factor=10 / depMax)
    viz.matplotlib.plot_mesh(section, title="Cross section")
    viz.matplotlib.plot_boundary_conditions(simu)
    viz.matplotlib.plot(simu, "ux", deform_factor=5 / depMax)
    viz.matplotlib.plot(simu, "uy", deform_factor=5 / depMax)
    viz.matplotlib.plot(simu, "urz", deform_factor=5 / depMax)
    viz.matplotlib.plot(simu, "fx", deform_factor=5 / depMax)
    viz.matplotlib.plot(simu, "fy", deform_factor=5 / depMax)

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
