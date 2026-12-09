# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Thermal3
========

Transient thermal simulation.
"""

# sphinx_gallery_thumbnail_number = -1

import numpy as np

from easyfea import terminal, paths, models, ElemType, simulations, viz
from easyfea.geoms import Domain, Point

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # outputs
    folder = paths.get_results_dir()
    make_movie = True
    result = "thermal"

    # geom
    R = 10
    e = 2
    h = 10
    a = 1

    # load
    tmax = 5
    N = 50
    dt = tmax / N

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    domain = Domain(Point(R), Point(R + e, h), e / 2)

    # Generate the mesh based on the specified dimension
    angle = 360 * 3 / 4
    mesh = domain.create_mesh_revolution(
        [],
        (0, 0, 0),
        (0, 1, 0),
        angle,
        [angle * np.pi / 180 * R / domain.mesh_size],
        elem_type=ElemType.HEXA8,
        is_organised=True,
    )

    nodes_y0 = mesh.get_nodes_where(lambda x, y, z: y == 0)
    nodes_yh = mesh.get_nodes_where(lambda x, y, z: y == h)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------
    thermal_model = models.Thermal(k=1, c=1)
    simu = simulations.Thermal(mesh, thermal_model)
    simu.rho = 1

    simu.add_surface_load(nodes_y0, [5], ["t"])
    simu.add_surface_load(nodes_yh, [5], ["t"])

    # Set the parabolic algorithm for the solver
    simu.set_solver_parabolic_algorithm(alpha=0.5, dt=dt)

    simu._set_dofs_values(simu.problem_type, np.ones(mesh.num_nodes) * -10)

    print()
    t = -dt  # init time
    while t < tmax:
        t += dt

        simu.solve()
        simu.save_iter()

        print(f"{t:.3f} s", end="\r")

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    print(simu)

    viz.pyvista.plot(simu, result, plot_mesh=True, at_nodes=True)

    if make_movie:
        viz.pyvista.create_movie_simu(
            simu, result, folder, f"{result}.gif", plot_mesh=True
        )
