# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Beam4
=====

Frame with two beams.
"""

import matplotlib.pyplot as plt

from easyfea import terminal, viz, models, Mesher, ElemType, simulations
from easyfea.geoms import Domain, Line

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # geom
    L = 120
    h = 13
    b = 13

    # model
    E = 210000
    v = 0.3

    # load
    load = 800

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    elem_type = ElemType.SEG2

    # Create a section object for the beam mesh
    mesher = Mesher()
    section = mesher.create_mesh_2d(Domain((0, 0), (b, h)))

    p1 = (0, 0)
    p2 = (0, L)
    p3 = (L / 2, L)
    line1 = Line(p1, p2, L / 9)
    line2 = Line(p2, p3, L / 9)
    beam1 = models.beam.Isotropic(3, line1, section, E, v)
    beam2 = models.beam.Isotropic(3, line2, section, E, v)
    list_beam = [beam1, beam2]

    mesh = mesher.create_mesh_beams(list_beam, elem_type=elem_type)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    # Create the beam simulation
    simu = simulations.Beam(mesh, list_beam)
    dof_n = simu.get_num_dofs_per_node()

    # Apply boundary conditions
    simu.add_dirichlet(mesh.get_nodes_point(p1), [0] * dof_n, simu.get_unknowns())
    simu.add_neumann(mesh.get_nodes_point(p3), [-load, load], ["y", "z"])
    if len(list_beam) > 1:
        simu.add_connection_fixed(mesh.get_nodes_point(p2))

    # Solve the beam problem and get displacement results
    sol = simu.solve()
    simu.save_iter()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    viz.matplotlib.plot_mesh(simu, L / 10 / sol.max())
    viz.matplotlib.plot_boundary_conditions(simu)
    viz.matplotlib.plot(simu, "ux", L / 10 / sol.max())
    viz.matplotlib.plot(simu, "uy", L / 10 / sol.max())

    print(simu)

    plt.show()
