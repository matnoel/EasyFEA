# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
PlateWithHole
=============

Damage simulation for a plate with a hole subjected to compression.
"""

import matplotlib.pyplot as plt
import numpy as np

from easyfea import (
    paths,
    terminal,
    viz,
    models,
    ElemType,
    simulations,
    io,
)
from easyfea.geoms import Domain, Circle

if __name__ == "__main__":
    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # simu options
    do_simu = True
    mesh_test = True
    optim_mesh = True

    # outputs
    folder = paths.get_results_dir()
    plot_mesh = False
    plot_iter = False
    plot_energy = False

    make_paraview = False
    make_movie = True

    # Available splits: Bourdin, Amor, Miehe, Stress (isotropic)
    #                   He, AnisotStrain, AnisotStress, Zhang (anisotropic)
    split = models.PhaseField.SplitType.MIEHE

    # Available regus: AT1, AT2
    regu = models.PhaseField.ReguType.AT1

    l0 = 0.12e-3  # m

    # convergence
    solver = (
        models.PhaseField.SolverType.HISTORY
    )  # HISTORY, HISTORY_DAMAGE, BOUND_CONSTRAIN
    max_iter = 1000
    tol_conv = 1e-0

    # load units
    unit_u = "μm"
    unit_f = "kN/mm"
    unit = 1e6

    # ----------------------------------------------
    # Geometry
    # ----------------------------------------------
    L = 15e-3  # m
    h = 30e-3  # m
    diam = 6e-3  # m
    thickness = 1

    # ----------------------------------------------
    # Material
    # ----------------------------------------------
    E = 12e9  # Pa
    v = 0.3
    Gc = 1.4  # J/m2

    folder_save = simulations.PhaseField.get_folder(
        folder, "", split, regu, "", tol_conv, solver, mesh_test, optim_mesh
    )
    terminal.print_color(folder_save, "green", end="\n")

    if do_simu:
        # ----------------------------------------------
        # Mesh
        # ----------------------------------------------
        cl1 = l0 * 2 if mesh_test else l0 / 2
        if optim_mesh:
            cl2 = l0 * 4
            refine_zone = diam * 1.5 / 2
            if split in (
                models.PhaseField.SplitType.BOURDIN,
                models.PhaseField.SplitType.AMOR,
            ):
                refine_geom = Domain(
                    (0, h / 2 - refine_zone), (L, h / 2 + refine_zone), cl1
                )
            else:
                refine_geom = Domain(
                    (L / 2 - refine_zone, 0), (L / 2 + refine_zone, h), cl1
                )
        else:
            cl2 = l0 if mesh_test else l0 / 2
            refine_geom = None

        domain = Domain((0, 0), (L, h), cl2)
        circle = Circle((L / 2, h / 2), diam, cl2)
        mesh = domain.create_mesh_2d(
            [circle], ElemType.TRI3, refine_geoms=[refine_geom]
        )

        # Nodes
        nodes_lower = mesh.get_nodes_where(lambda x, y, z: y == 0)
        nodes_upper = mesh.get_nodes_where(lambda x, y, z: y == h)
        nodes_x0y0 = mesh.get_nodes_where(lambda x, y, z: (x == 0) & (y == 0))
        nodes_edges = mesh.get_nodes_tags(["L0", "L1", "L2", "L3"])

        # ----------------------------------------------
        # Material
        # ----------------------------------------------
        material = models.elastic.Isotropic(
            2, E, v, plane_stress=False, thickness=thickness
        )
        pfm = models.PhaseField(material, split, regu, Gc, l0, solver=solver)

        # ----------------------------------------------
        # Boundary conditions
        # ----------------------------------------------
        threshold = 0.6
        u_max = 25e-6
        uinc0 = 8e-7 if mesh_test else 8e-8
        uinc1 = 2e-7 if mesh_test else 2e-8

        config = f"""
        uinc0 = {uinc0:.1e};  uinc1 = {uinc1:.1e}

        while ud <= u_max = {u_max:.2e}:

            ud += uinc0 if simu.damage.max() < {threshold} else uinc1

            simu.add_dirichlet(nodes_lower, [0], ["y"])
            simu.add_dirichlet(nodes_x0y0, [0], ["x"])
            simu.add_dirichlet(nodes_upper, [-ud], ["y"])
        """

        # ----------------------------------------------
        # Simulation
        # ----------------------------------------------
        simu = simulations.PhaseField(mesh, pfm, folder=folder_save)
        simu.set_results_bc_summary(config)

        dofs_y_upper = simu.get_nodes_dofs(nodes_upper, ["y"])

        def apply_bc(ud: float):
            simu.reset_bc()
            simu.add_dirichlet(nodes_lower, [0], ["y"])
            simu.add_dirichlet(nodes_x0y0, [0], ["x"])
            simu.add_dirichlet(nodes_upper, [-ud], ["y"])

        list_dep = []
        list_f = []
        ud = -uinc0
        iter = 0
        num_detect = 0

        if plot_iter:
            ax_iter = viz.matplotlib.plot(simu, "damage", at_nodes=True)
            _, ax_load = plt.subplots()
            ax_load.set_xlabel(f"ud [{unit_u}]")
            ax_load.set_ylabel(f"f [{unit_f}]")
            ax_load.grid()

        while ud <= u_max:
            iter += 1
            ud += uinc0 if simu.damage.max() < threshold else uinc1

            apply_bc(ud)

            u, d, convergence = simu.solve(tol_conv, max_iter)
            simu.save_iter()

            if not convergence:
                break

            f = simu.compute_resultant(dofs_y_upper)
            simu.set_results_iteration_summary(
                iter, ud * unit, unit_u, ud / u_max, True
            )

            if simu.detect_damage(nodes_edges, 1):
                num_detect += 1
                if num_detect == 10:
                    break

            list_dep.append(ud)
            list_f.append(f)

            if plot_iter:
                viz.matplotlib.plot(simu, "damage", at_nodes=True, ax=ax_iter)
                plt.figure(ax_iter.figure)
                plt.pause(1e-12)
                ax_load.clear()
                ax_load.plot(np.abs(list_dep * unit), np.abs(list_f / unit), c="blue")
                ax_load.set_xlabel(f"ud [{unit_u}]")
                ax_load.set_ylabel(f"f [{unit_f}]")
                ax_load.grid()
                plt.figure(ax_load.figure)
                plt.pause(1e-12)

        # ----------------------------------------------
        # Saving
        # ----------------------------------------------
        print()
        simulations.save_pickle((list_f, list_dep), folder_save, "force-displacement")
        simu.save(folder_save)

    else:
        simu: simulations.PhaseField = simulations.load_simu(folder_save)
        list_f, list_dep = simulations.load_pickle(folder_save, "force-displacement")

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    if plot_energy:
        viz.matplotlib.plot_energy(
            simu, list_f, list_dep, num_samples=400, folder=folder_save
        )

    viz.matplotlib.plot(
        simu,
        "damage",
        at_nodes=True,
        colorbar_is_close=True,
        folder=folder_save,
        filename="damage",
    )
    viz.matplotlib.plot_mesh(simu)
    viz.matplotlib.plot_boundary_conditions(simu)
    viz.matplotlib.plot_iter_summary(simu, folder_save, None, None)

    ax = viz.matplotlib.init_axes()
    ax.plot(np.abs(list_dep) * unit, np.abs(list_f) / unit, c="blue")
    ax.set_xlabel(f"ud [{unit_u}]")
    ax.set_ylabel(f"f [{unit_f}]")
    ax.grid()
    viz.matplotlib.save_fig(folder_save, "force-displacement")

    if plot_mesh:
        viz.matplotlib.plot_mesh(simu.mesh)

    if make_paraview:
        io.paraview.save_simu(simu, folder_save)

    if make_movie:
        simu.set_iter(-1)
        deform_factor = L * 0.05 / simu.get_result("displacement_norm").max()

        num_iterations = simu.num_iterations
        iterations = np.arange(0, num_iterations, num_iterations // 20)

        def func(plotter, iter):
            simu.set_iter(iterations[iter])
            thresh = viz.pyvista._create_pv_mesh(
                simu, "damage", deform_factor
            ).threshold((0, 0.8))
            viz.pyvista.plot(
                thresh, "damage", plot_mesh=True, plotter=plotter, clim=(0, 1)
            )

        viz.pyvista.create_movie_func(func, iterations.size, folder_save, "damage.gif")

    if do_simu:
        viz.matplotlib.plot_tic_history(folder_save, details=False)

    plt.show()
