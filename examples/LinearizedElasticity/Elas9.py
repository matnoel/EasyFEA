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
    folder = paths.results_dir()
    makeParaview = False
    makeMovie = True
    result = "uy"

    # geom
    L = 120  # mm
    h = 13
    b = 13

    # time
    Tmax = 0.5
    N = 25
    dt = Tmax / N
    time = -dt

    # Dumping
    coefM = 1e-3
    coefK = 1e-3

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    meshSize = h / 5

    if dim == 2:
        domain = Domain((0, -h / 2), (L, h / 2), meshSize)
        mesh = domain.mesh_2d([], ElemType.QUAD4, is_organised=True)

        area = mesh.area - L * h

    elif dim == 3:
        domain = Domain((0, -h / 2, -b / 2), (L, h / 2, -b / 2), mesh_size=meshSize)
        mesh = domain.mesh_extrude(
            [], [0, 0, b], [3], ElemType.HEXA8, is_organised=True
        )

        volume = mesh.volume - L * b * h
        area = mesh.area - (L * h * 4 + 2 * b * h)

    nodes_0 = mesh.nodes_conditions(lambda x, y, z: x == 0)
    nodes_L = mesh.nodes_conditions(lambda x, y, z: x == L)
    nodes_h = mesh.nodes_conditions(lambda x, y, z: y == h / 2)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    material = models.elastic.Isotropic(dim, thickness=b)
    simu = simulations.Elastic(mesh, material)
    simu.rho = 8100 * 1e-9

    # static simulation
    simu.bc_init()
    simu.add_dirichlet(nodes_0, [0] * dim, simu.get_unknowns(), description="Fixed")
    simu.add_dirichlet(nodes_L, [-10], ["y"], description="dep")
    simu.solve()
    simu.save_iter()
    viz.matplotlib.plot_mesh(simu, deform_factor=1)

    # dynamic simulation
    simu.solver_set_hyperbolic_algorithm(dt)
    simu.set_rayleigh_damping_coefs(coef_m=coefM, coef_k=coefK)

    simu.bc_init()
    simu.add_dirichlet(nodes_0, [0] * dim, simu.get_unknowns(), description="Fixed")

    while time <= Tmax:
        time += dt

        simu.solve()
        simu.save_iter()

        print(f"{time:.3f} s", end="\r")

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    viz.matplotlib.plot_boundary_conditions(simu)

    if makeParaview:
        io.paraview.save_simu(simu, folder)

    if makeMovie:
        viz.pyvista.movie_simu(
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
