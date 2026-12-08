# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
MeshConvergence
===============

Verification of energy convergence for a bending beam for all available elements.
"""

import matplotlib.pyplot as plt
import numpy as np

from easyfea import (
    paths,
    terminal,
    viz,
    models,
    Tic,
    ElemType,
    simulations,
    io,
)
from easyfea.geoms import Domain, Point

from MeshOptim1 import ZZ1

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------
    dim = 2  # Define the dimension of the problem (2D or 3D)

    # outputs
    folder = paths.results_dir() + f"{dim}D"
    plotResult = True
    makeParaview = False

    # geom
    L = 120  # mm
    h = 13  # Height
    b = 13  # Width

    # model
    E = 210000  # MPa (Young's modulus)
    v = 0.25  # Poisson's ratio
    material = models.elastic.Isotropic(dim, thickness=b, E=E, v=v, plane_stress=True)

    # load
    P = 800  # N

    # expected energy
    WdefRef = 2 * P**2 * L / E / h / b * (L**2 / h / b + (1 + v) * 3 / 5)

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    isOrganised = True

    # List of mesh sizes (number of elements) to investigate convergence
    if dim == 2:
        list_N = np.arange(1, 10, 1)
    else:
        list_N = np.arange(1, 8, 2)

    # Lists to store data for plotting
    times_elem_N = []  # times for element type and N size
    wDef_elem_N = []  # energy
    dofs_elem_N = []  # dofs
    zz1_elem_N = []  # zz1

    # ----------------------------------------------
    # Simulations
    # ----------------------------------------------

    # Loop over each element type for both 2D and 3D simulations
    elemTypes = ElemType.get_2d()[:] if dim == 2 else ElemType.get_3d()

    # elemTypes = [elem.name for elem in elemTypes.copy()]

    for e, elemType in enumerate(elemTypes):
        times_N = []
        wDef_N = []
        dofs_N = []
        zz1_N = []

        # Loop over each mesh size (number of elements)
        for N in list_N:
            meshSize = b / N

            # Define the domain for the mesh
            domain = Domain(Point(), Point(x=L, y=h), meshSize)

            # Generate the mesh using Gmsh
            if dim == 2:
                mesh = domain.mesh_2d([], elemType, is_organised=isOrganised)
                volume = mesh.area * material.thickness
            else:
                mesh = domain.mesh_extrude(
                    [],
                    elem_type=elemType,
                    extrude=[0, 0, b],
                    layers=[4],
                    is_organised=isOrganised,
                )
                volume = mesh.volume
            # Ensure that the volume matches the expected value (L * h * b)
            assert np.abs(volume - (L * h * b)) / volume <= 1e-10

            # Define nodes on the left boundary (x=0) and right boundary (x=L)
            nodes_x0 = mesh.nodes_conditions(lambda x, y, z: x == 0)
            nodes_xL = mesh.nodes_conditions(lambda x, y, z: x == L)

            # Create or update the simulation object with the current mesh
            if e == 0 and N == list_N[0]:
                simu = simulations.Elastic(mesh, material)
            else:
                simu.bc_init()
                simu.mesh = mesh

            # Set displacement boundary conditions
            simu.add_dirichlet(nodes_x0, [0] * dim, simu.get_unknowns())
            # Set surface load on the right boundary (y-direction)
            simu.add_surf_load(nodes_xL, [-P / h / b], ["y"])

            tic = Tic()

            # Solve the simulation
            simu.solve()
            simu.save_iter()

            time = tic.tac("Resolutions", "Total time", False)

            # Get the computed deformation energy
            Wdef = simu.result("Wdef")

            # Store the results for the current mesh size
            times_N.append(time)
            wDef_N.append(Wdef)
            dofs_N.append(mesh.num_nodes * dim)
            zz1_N.append(ZZ1(simu)[0])

            if elemType != mesh.elem_type:
                print("Error in mesh generation")

            print(
                f"Elem: {mesh.elem_type}, nby: {N:2}, Wdef = {np.round(Wdef, 3)}, "
                f"error = {np.abs(WdefRef - Wdef) / WdefRef:.2e}"
            )

        # Store the results for the current element type
        times_elem_N.append(times_N)
        wDef_elem_N.append(wDef_N)
        dofs_elem_N.append(dofs_N)
        zz1_elem_N.append(zz1_N)

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    # Display the convergence of deformation energy
    ax_Wdef = viz.matplotlib.init_axes()
    ax_error = viz.matplotlib.init_axes()
    ax_times = viz.matplotlib.init_axes()
    ax_zz1 = viz.matplotlib.init_axes()

    print(f"\nWSA = {np.round(WdefRef, 4)} mJ")

    for e, elemType in enumerate(elemTypes):
        # Convergence of deformation energy
        ax_Wdef.plot(dofs_elem_N[e], wDef_elem_N[e])

        # Error in deformation energy
        Wdef = np.array(wDef_elem_N[e])
        error = (WdefRef - Wdef) / WdefRef * 100
        ax_error.loglog(dofs_elem_N[e], error)

        # Computation time
        ax_times.loglog(dofs_elem_N[e], times_elem_N[e])
        # ax_Times.plot(listDofs_e_nb[e], listTimes_e_nb[e])
        # ax_Times.set_xscale('log')

        # ZZ1
        if elemType == elemTypes[0]:
            last = ax_zz1.loglog(dofs_elem_N[e], error, label=f"{elemType}")
            ax_zz1.loglog(
                dofs_elem_N[e],
                zz1_elem_N[e],
                ls="--",
                color=last[0]._color,
                label=f"{elemType} (ZZ1)",
            )

    WdefRefArray = np.ones_like(dofs_elem_N[0]) * WdefRef
    WdefRefArray5 = WdefRefArray * 0.95
    # WdefRefArray5 = WdefRefArray * 1

    # Deformation energy
    ax_Wdef.grid()
    ax_Wdef.set_xlim([-10, np.max(dofs_elem_N[0])])
    ax_Wdef.set_xlabel("Degrees of Freedom (DOF)")
    ax_Wdef.set_ylabel("Strain energy W [mJ]")
    ax_Wdef.legend(elemTypes)
    # ax_Wdef.fill_between(dofs_N, WdefRefArray, WdefRefArray5, alpha=0.5, color='red')
    ax_Wdef.fill_between(dofs_N, WdefRefArray, WdefRefArray5, alpha=0.5, color="red")
    plt.figure(ax_Wdef.figure)
    viz.matplotlib.save_fig(folder, "Energy")

    # Error in deformation energy
    ax_error.grid()
    ax_error.set_xlabel("Degrees of Freedom (DOF)")
    ax_error.set_ylabel("Error W [%]")
    ax_error.legend(elemTypes)
    plt.figure(ax_error.figure)
    viz.matplotlib.save_fig(folder, "Error")

    # Error in deformation energy
    ax_zz1.grid()
    ax_zz1.set_xlabel("Degrees of Freedom (DOF)")
    ax_zz1.set_ylabel("Error [%]")
    ax_zz1.legend()
    plt.figure(ax_zz1.figure)
    viz.matplotlib.save_fig(folder, "Error ZZ1")

    # Computation time
    ax_times.grid()
    ax_times.set_xlabel("Degrees of Freedom (DOF)")
    ax_times.set_ylabel("Computation Time [s]")
    ax_times.legend(elemTypes)
    plt.figure(ax_times.figure)
    viz.matplotlib.save_fig(folder, "Time")

    # Plot the von Mises stress result using 20 color levels
    viz.matplotlib.plot(simu, "Svm", num_colors=20)

    if makeParaview:
        # Generate Paraview files for visualization
        io.paraview.save_simu(simu, folder, details=True)

    # Show the total computation time
    print()
    Tic.resume()

    # Display the computation time history
    # viz.matplotlib.plot_tic_history(folder)

    # Show all plots
    plt.show()
