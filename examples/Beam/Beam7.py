# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Beam7
=====

Frame with two beams in dynamic.
"""

import matplotlib.pyplot as plt

from easyfea import (
    paths,
    terminal,
    viz,
    models,
    Mesher,
    ElemType,
    simulations,
    io,
)
from easyfea.geoms import Circle, Line

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # outputs
    folder = paths.get_results_dir()
    make_paraview = False
    make_movie = True
    result = "uy"

    # geom
    L = 120
    h = 13
    b = 13

    # model
    E = 210000
    v = 0.3
    rho = 7850 * 1e-9

    # load
    load = 800

    # time
    tmax = 1 / 4
    N = 50
    dt = tmax / N

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    # Create a section object for the beam mesh
    mesher = Mesher()
    section = mesher.create_mesh_2d(Circle((0, 0), h), elem_type=ElemType.TRI6)

    p1 = (0, 0)
    p2 = (0, L)
    p3 = (L / 2, L)
    line1 = Line(p1, p2, L / 9)
    line2 = Line(p2, p3, L / 9)
    beam1 = models.beam.Isotropic(3, line1, section, E, v)
    beam2 = models.beam.Isotropic(3, line2, section, E, v)
    list_beam = [beam1, beam2]

    mesh = mesher.create_mesh_beams(list_beam)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    # Create the beam simulation
    simu = simulations.Beam(mesh, list_beam)
    simu.rho = rho
    dof_n = simu.get_num_dofs_per_node()

    # Apply boundary conditions
    simu.add_dirichlet(mesh.get_nodes_point(p1), [0] * dof_n, simu.get_unknowns())
    simu.add_neumann(mesh.get_nodes_point(p3), [-load, load], ["y", "z"])
    if len(list_beam) > 1:
        simu.add_connection_fixed(mesh.get_nodes_point(p2))

    # Solve the beam problem and get displacement results
    sol = simu.solve()
    simu.save_iter()

    simu.set_solver_hyperbolic_algorithm(dt)
    simu.reset_bc()
    simu.add_dirichlet(mesh.get_nodes_point(p1), [0] * dof_n, simu.get_unknowns())
    if len(list_beam) > 1:
        simu.add_connection_fixed(mesh.get_nodes_point(p2))

    for _ in range(N):
        simu.solve()
        simu.save_iter()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    viz.matplotlib.plot_boundary_conditions(simu)

    if make_paraview:
        io.paraview.save_simu(simu, folder)

    deform = 10
    if make_movie:
        viz.pyvista.create_movie_simu(
            simu,
            f"{result}",
            folder,
            f"{result}.gif",
            num_samples=20,
            deform_factor=deform,
            plot_mesh=True,
        )

    print(simu)

    viz.matplotlib.plot(simu, result, deform_factor=deform)
    ax = viz.matplotlib.plot_mesh(section)
    ax.set_title("Section")
    viz.matplotlib.plot_mesh(simu, deform_factor=deform)

    plt.show()
