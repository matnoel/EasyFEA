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

from EasyFEA import (
    paths,
    terminal,
    Matplotlib,
    models,
    ElemType,
    Simulations,
    PyVista,
    IO,
)
from EasyFEA.geoms import Domain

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
    simu = Simulations.Elastic(mesh, material)
    simu.rho = 8100 * 1e-9

    # static simulation
    simu.Bc_Init()
    simu.add_dirichlet(nodes_0, [0] * dim, simu.Get_unknowns(), description="Fixed")
    simu.add_dirichlet(nodes_L, [-10], ["y"], description="dep")
    simu.Solve()
    simu.Save_Iter()
    Matplotlib.Plot_Mesh(simu, deformFactor=1)

    # dynamic simulation
    simu.Solver_Set_Hyperbolic_Algorithm(dt)
    simu.Set_Rayleigh_Damping_Coefs(coefM=coefM, coefK=coefK)

    simu.Bc_Init()
    simu.add_dirichlet(nodes_0, [0] * dim, simu.Get_unknowns(), description="Fixed")

    while time <= Tmax:
        time += dt

        simu.Solve()
        simu.Save_Iter()

        print(f"{time:.3f} s", end="\r")

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    Matplotlib.Plot_BoundaryConditions(simu)

    if makeParaview:
        IO.Paraview.Save_simu(simu, folder)

    if makeMovie:
        PyVista.Movie_simu(
            simu,
            f"{result}",
            folder,
            f"{result}.gif",
            deformFactor=1,
            plotMesh=True,
        )

    print(simu)
    Matplotlib.Plot(simu, f"{result}", deformFactor=1, nodeValues=False)
    Matplotlib.Plot(simu, "Svm", plotMesh=False, nodeValues=False)

    plt.show()
