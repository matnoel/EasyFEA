# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Beam6
=====

A cantilever beam undergoing bending deformation in dynamic.
"""

import matplotlib.pyplot as plt

from easyfea import (
    paths,
    terminal,
    viz,
    models,
    Mesher,
    simulations,
    io,
)
from easyfea.geoms import Domain, Line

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
    mesh_size = L / 10
    h = 13
    b = 13
    e = 3

    # model
    E = 210000
    v = 0.3
    rho = 7850 * 1e-9
    beam_dim = 2  # must be >= 2

    # load
    load = 800

    # time
    tmax = 1 / 2
    N = 50
    dt = tmax / N

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    # Create a section object for the beam mesh
    domain1 = Domain((0, 0), (b, h), h / 10)
    domain2 = Domain((e, e), (b - e, h - e), h / 10)
    section = domain1.create_mesh_2d([domain2])

    p1 = (0, 0)
    p2 = (L, 0)
    line = Line(p1, p2, mesh_size)
    beam = models.beam.Isotropic(beam_dim, line, section, E, v)

    list_beam = [beam]
    mesh = Mesher().create_mesh_beams(list_beam)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    # Create the beam simulation
    simu = simulations.Beam(mesh, list_beam)
    simu.rho = rho
    dof_n = simu.get_num_dofs_per_node()

    # Apply boundary conditions
    simu.add_dirichlet(mesh.get_nodes_point(p1), [0] * dof_n, simu.get_unknowns())
    simu.add_neumann(mesh.get_nodes_point(p2), [-load], ["y"])

    # Solve the beam problem and get displacement results
    sol = simu.solve()
    simu.save_iter()

    simu.set_solver_hyperbolic_algorithm(dt)
    simu.reset_bc()
    simu.add_dirichlet(mesh.get_nodes_point(p1), [0] * dof_n, simu.get_unknowns())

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
