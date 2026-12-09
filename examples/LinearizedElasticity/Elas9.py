# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Elas9
=====

A cantilever beam undergoing dynamic bending deformation.
"""

import matplotlib.pyplot as plt

from easyfea import (
    paths,
    terminal,
    viz,
    models,
    ElemType,
    simulations,
    io,
)
from easyfea.geoms import Domain

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------
    dim = 2

    # outputs
    folder = paths.get_results_dir()
    make_paraview = False
    make_movie = True
    result = "uy"

    # geom
    L = 120  # mm
    h = 13
    b = 13

    # time
    tmax = 0.5
    N = 25
    dt = tmax / N
    time = -dt

    # Dumping
    coef_m = 1e-3
    coef_k = 1e-3

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    mesh_size = h / 5

    if dim == 2:
        domain = Domain((0, -h / 2), (L, h / 2), mesh_size)
        mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)

        area = mesh.area - L * h

    elif dim == 3:
        domain = Domain((0, -h / 2, -b / 2), (L, h / 2, -b / 2), mesh_size=mesh_size)
        mesh = domain.create_mesh_extrusion(
            [], [0, 0, b], [3], ElemType.HEXA8, is_organised=True
        )

        volume = mesh.volume - L * b * h
        area = mesh.area - (L * h * 4 + 2 * b * h)

    nodes_0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_l = mesh.get_nodes_where(lambda x, y, z: x == L)
    nodes_h = mesh.get_nodes_where(lambda x, y, z: y == h / 2)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    material = models.elastic.Isotropic(dim, thickness=b)
    simu = simulations.Elastic(mesh, material)
    simu.rho = 8100 * 1e-9

    # static simulation
    simu.reset_bc()
    simu.add_dirichlet(nodes_0, [0] * dim, simu.get_unknowns(), description="Fixed")
    simu.add_dirichlet(nodes_l, [-10], ["y"], description="dep")
    simu.solve()
    simu.save_iter()
    viz.matplotlib.plot_mesh(simu, deform_factor=1)

    # dynamic simulation
    simu.set_solver_hyperbolic_algorithm(dt)
    simu.set_rayleigh_damping_coefs(coef_m=coef_m, coef_k=coef_k)

    simu.reset_bc()
    simu.add_dirichlet(nodes_0, [0] * dim, simu.get_unknowns(), description="Fixed")

    while time <= tmax:
        time += dt

        simu.solve()
        simu.save_iter()

        print(f"{time:.3f} s", end="\r")

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    viz.matplotlib.plot_boundary_conditions(simu)

    if make_paraview:
        io.paraview.save_simu(simu, folder)

    if make_movie:
        viz.pyvista.create_movie_simu(
            simu,
            f"{result}",
            folder,
            f"{result}.gif",
            deform_factor=1,
            plot_mesh=True,
        )

    print(simu)
    viz.matplotlib.plot(simu, f"{result}", deform_factor=1, at_nodes=False)
    viz.matplotlib.plot(simu, "Svm", plot_mesh=False, at_nodes=False)

    plt.show()
