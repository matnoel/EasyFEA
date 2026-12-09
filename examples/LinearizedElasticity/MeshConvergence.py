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

from MeshOptim1 import zz1_error

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------
    dim = 2  # Define the dimension of the problem (2D or 3D)

    # outputs
    folder = paths.get_results_dir() + f"{dim}D"
    plot_result = True
    make_paraview = False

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
    wdef_ref = 2 * P**2 * L / E / h / b * (L**2 / h / b + (1 + v) * 3 / 5)

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    is_organised = True

    # List of mesh sizes (number of elements) to investigate convergence
    if dim == 2:
        list_divisions = np.arange(1, 10, 1)
    else:
        list_divisions = np.arange(1, 8, 2)

    # Lists to store data for plotting
    times_elem_div = []  # times for element type and N size
    w_def_elem_n = []  # energy
    dofs_elem_div = []  # dofs
    zz1_elem_div = []  # zz1

    # ----------------------------------------------
    # Simulations
    # ----------------------------------------------

    # Loop over each element type for both 2D and 3D simulations
    elem_types = (
        ElemType.get_list_elem_type(2)[:]
        if dim == 2
        else ElemType.get_list_elem_type(3)
    )

    # elem_types = [elem.name for elem in elem_types.copy()]

    for e, elem_type in enumerate(elem_types):
        times_div = []
        w_def_n = []
        dofs_div = []
        zz1_div = []

        # Loop over each mesh size (number of elements)
        for N in list_divisions:
            mesh_size = b / N

            # Define the domain for the mesh
            domain = Domain(Point(), Point(x=L, y=h), mesh_size)

            # Generate the mesh using Gmsh
            if dim == 2:
                mesh = domain.create_mesh_2d([], elem_type, is_organised=is_organised)
                volume = mesh.area * material.thickness
            else:
                mesh = domain.create_mesh_extrusion(
                    [],
                    elem_type=elem_type,
                    extrude=[0, 0, b],
                    layers=[4],
                    is_organised=is_organised,
                )
                volume = mesh.volume
            # Ensure that the volume matches the expected value (L * h * b)
            assert np.abs(volume - (L * h * b)) / volume <= 1e-10

            # Define nodes on the left boundary (x=0) and right boundary (x=L)
            nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
            nodes_x_l = mesh.get_nodes_where(lambda x, y, z: x == L)

            # Create or update the simulation object with the current mesh
            if e == 0 and N == list_divisions[0]:
                simu = simulations.Elastic(mesh, material)
            else:
                simu.reset_bc()
                simu.mesh = mesh

            # Set displacement boundary conditions
            simu.add_dirichlet(nodes_x0, [0] * dim, simu.get_unknowns())
            # Set surface load on the right boundary (y-direction)
            simu.add_surface_load(nodes_x_l, [-P / h / b], ["y"])

            tic = Tic()

            # Solve the simulation
            simu.solve()
            simu.save_iter()

            time = tic.tac("Resolutions", "Total time", False)

            # Get the computed deformation energy
            wdef = simu.get_result("strain_energy")

            # Store the results for the current mesh size
            times_div.append(time)
            w_def_n.append(wdef)
            dofs_div.append(mesh.num_nodes * dim)
            zz1_div.append(zz1_error(simu)[0])

            if elem_type != mesh.elem_type:
                print("Error in mesh generation")

            print(
                f"Elem: {mesh.elem_type}, nby: {N:2}, Wdef = {np.round(wdef, 3)}, "
                f"error = {np.abs(wdef_ref - wdef) / wdef_ref:.2e}"
            )

        # Store the results for the current element type
        times_elem_div.append(times_div)
        w_def_elem_n.append(w_def_n)
        dofs_elem_div.append(dofs_div)
        zz1_elem_div.append(zz1_div)

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    # Display the convergence of deformation energy
    ax_wdef = viz.matplotlib.init_axes()
    ax_error = viz.matplotlib.init_axes()
    ax_times = viz.matplotlib.init_axes()
    ax_zz1 = viz.matplotlib.init_axes()

    print(f"\nWSA = {np.round(wdef_ref, 4)} mJ")

    for e, elem_type in enumerate(elem_types):
        # Convergence of deformation energy
        ax_wdef.plot(dofs_elem_div[e], w_def_elem_n[e])

        # Error in deformation energy
        wdef = np.array(w_def_elem_n[e])
        error = (wdef_ref - wdef) / wdef_ref * 100
        ax_error.loglog(dofs_elem_div[e], error)

        # Computation time
        ax_times.loglog(dofs_elem_div[e], times_elem_div[e])
        # ax_Times.plot(listDofs_e_nb[e], listTimes_e_nb[e])
        # ax_Times.set_xscale('log')

        # ZZ1
        if elem_type == elem_types[0]:
            last = ax_zz1.loglog(dofs_elem_div[e], error, label=f"{elem_type}")
            ax_zz1.loglog(
                dofs_elem_div[e],
                zz1_elem_div[e],
                ls="--",
                color=last[0]._color,
                label=f"{elem_type} (ZZ1)",
            )

    wdef_ref_array = np.ones_like(dofs_elem_div[0]) * wdef_ref
    wdef_ref_array5 = wdef_ref_array * 0.95
    # wdef_ref_array5 = wdef_ref_array * 1

    # Deformation energy
    ax_wdef.grid()
    ax_wdef.set_xlim([-10, np.max(dofs_elem_div[0])])
    ax_wdef.set_xlabel("Degrees of Freedom (DOF)")
    ax_wdef.set_ylabel("Strain energy W [mJ]")
    ax_wdef.legend(elem_types)
    # ax_wdef.fill_between(dofs_div, wdef_ref_array, wdef_ref_array5, alpha=0.5, color='red')
    ax_wdef.fill_between(
        dofs_div, wdef_ref_array, wdef_ref_array5, alpha=0.5, color="red"
    )
    plt.figure(ax_wdef.figure)
    viz.matplotlib.save_fig(folder, "Energy")

    # Error in deformation energy
    ax_error.grid()
    ax_error.set_xlabel("Degrees of Freedom (DOF)")
    ax_error.set_ylabel("Error W [%]")
    ax_error.legend(elem_types)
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
    ax_times.legend(elem_types)
    plt.figure(ax_times.figure)
    viz.matplotlib.save_fig(folder, "Time")

    # Plot the von Mises stress result using 20 color levels
    viz.matplotlib.plot(simu, "Svm", num_colors=20)

    if make_paraview:
        # Generate Paraview files for visualization
        io.paraview.save_simu(simu, folder, details=True)

    # Show the total computation time
    print()
    Tic.get_summary()

    # Display the computation time history
    # viz.matplotlib.plot_tic_history(folder)

    # Show all plots
    plt.show()
