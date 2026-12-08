# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Thermal2
========

Transient thermal simulation.
"""

# sphinx_gallery_thumbnail_number = -1

from easyfea import terminal, paths, models, ElemType, simulations, viz
from easyfea.geoms import Circle, Domain, Point

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------
    dim = 3  # Set the simulation dimension (2D or 3D)

    # outputs
    folder = paths.results_dir() + f"{dim}D"
    makeMovie = True
    result = "thermal"

    # geom
    a = 1

    # load
    Tmax = 0.5
    N = 20
    dt = Tmax / N

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    domain = Domain(Point(), Point(a, a), a / 4)
    circle = Circle(Point(a / 2, a / 2), diam=a / 3, mesh_size=a / 4)

    if dim == 2:
        mesh = domain.mesh_2d([circle], ElemType.TRI6)
    else:
        mesh = domain.mesh_extrude([circle], [0, 0, -a], [4], ElemType.PRISM18)

    nodesX0 = mesh.nodes_conditions(lambda x, y, z: x == 0)
    nodesXa = mesh.nodes_conditions(lambda x, y, z: x == a)
    nodesCircle = mesh.nodes_cylinder(circle, direction=[0, 0, -1])

    if dim == 3:
        print(f"Volume: {mesh.volume:.3}")

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------
    thermalModel = models.Thermal(k=1, c=1, thickness=1)
    simu = simulations.Thermal(mesh, thermalModel)
    simu.rho = 1

    simu.add_dirichlet(nodesX0, [0], ["t"])
    simu.add_dirichlet(nodesXa, [40], ["t"])

    # Set the parabolic algorithm for the solver
    simu.solver_set_parabolic_algorithm(alpha=0.5, dt=dt)

    t = -dt  # init time
    while t < Tmax:
        t += dt

        simu.solve()
        simu.save_iter()

        print(f"{t:.3f} s", end="\r")

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    print(simu)

    viz.pyvista.plot(simu, result, plot_mesh=True, at_nodes=True).show()

    if makeMovie:
        viz.pyvista.movie_simu(simu, result, folder, f"{result}.gif", plot_mesh=True)
