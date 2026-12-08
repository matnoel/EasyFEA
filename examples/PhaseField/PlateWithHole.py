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
    doSimu = True
    meshTest = True
    optimMesh = True

    # outputs
    folder = paths.results_dir()
    plotMesh = False
    plotIter = False
    plotEnergy = False

    makeParaview = False
    makeMovie = True

    # Available splits: Bourdin, Amor, Miehe, Stress (isotropic)
    #                   He, AnisotStrain, AnisotStress, Zhang (anisotropic)
    split = models.PhaseField.SplitType.Miehe

    # Available regus: AT1, AT2
    regu = models.PhaseField.ReguType.AT1

    l0 = 0.12e-3  # m

    # convergence
    solver = (
        models.PhaseField.SolverType.History
    )  # History, HistoryDamage, BoundConstrain
    maxIter = 1000
    tolConv = 1e-0

    # load units
    unitU = "μm"
    unitF = "kN/mm"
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

    folder_save = simulations.PhaseField.folder(
        folder, "", split, regu, "", tolConv, solver, meshTest, optimMesh
    )
    terminal.print_color(folder_save, "green", end="\n")

    if doSimu:
        # ----------------------------------------------
        # Mesh
        # ----------------------------------------------
        clC = l0 * 2 if meshTest else l0 / 2
        if optimMesh:
            clD = l0 * 4
            refineZone = diam * 1.5 / 2
            if split in (
                models.PhaseField.SplitType.Bourdin,
                models.PhaseField.SplitType.Amor,
            ):
                refineGeom = Domain(
                    (0, h / 2 - refineZone), (L, h / 2 + refineZone), clC
                )
            else:
                refineGeom = Domain(
                    (L / 2 - refineZone, 0), (L / 2 + refineZone, h), clC
                )
        else:
            clD = l0 if meshTest else l0 / 2
            refineGeom = None

        domain = Domain((0, 0), (L, h), clD)
        circle = Circle((L / 2, h / 2), diam, clD)
        mesh = domain.mesh_2d([circle], ElemType.TRI3, refine_geoms=[refineGeom])

        # Nodes
        nodes_lower = mesh.nodes_conditions(lambda x, y, z: y == 0)
        nodes_upper = mesh.nodes_conditions(lambda x, y, z: y == h)
        nodes_x0y0 = mesh.nodes_conditions(lambda x, y, z: (x == 0) & (y == 0))
        nodes_edges = mesh.nodes_tags(["L0", "L1", "L2", "L3"])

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
        uinc0 = 8e-7 if meshTest else 8e-8
        uinc1 = 2e-7 if meshTest else 2e-8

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
        simu.results_set_bc_summary(config)

        dofsY_upper = simu.bc_dofs_nodes(nodes_upper, ["y"])

        def Apply_BC(ud: float):
            simu.bc_init()
            simu.add_dirichlet(nodes_lower, [0], ["y"])
            simu.add_dirichlet(nodes_x0y0, [0], ["x"])
            simu.add_dirichlet(nodes_upper, [-ud], ["y"])

        list_dep = []
        list_f = []
        ud = -uinc0
        iter = 0
        nDetect = 0

        if plotIter:
            axIter = viz.matplotlib.plot(simu, "damage", at_nodes=True)
            _, axLoad = plt.subplots()
            axLoad.set_xlabel(f"ud [{unitU}]")
            axLoad.set_ylabel(f"f [{unitF}]")
            axLoad.grid()

        while ud <= u_max:
            iter += 1
            ud += uinc0 if simu.damage.max() < threshold else uinc1

            Apply_BC(ud)

            u, d, convergence = simu.solve(tolConv, maxIter)
            simu.save_iter()

            if not convergence:
                break

            f = simu.compute_resultant(dofsY_upper)
            simu.results_set_iteration_summary(iter, ud * unit, unitU, ud / u_max, True)

            if simu.detect_damage(nodes_edges, 1):
                nDetect += 1
                if nDetect == 10:
                    break

            list_dep.append(ud)
            list_f.append(f)

            if plotIter:
                viz.matplotlib.plot(simu, "damage", at_nodes=True, ax=axIter)
                plt.figure(axIter.figure)
                plt.pause(1e-12)
                axLoad.clear()
                axLoad.plot(np.abs(list_dep * unit), np.abs(list_f / unit), c="blue")
                axLoad.set_xlabel(f"ud [{unitU}]")
                axLoad.set_ylabel(f"f [{unitF}]")
                axLoad.grid()
                plt.figure(axLoad.figure)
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
    if plotEnergy:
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
    ax.set_xlabel(f"ud [{unitU}]")
    ax.set_ylabel(f"f [{unitF}]")
    ax.grid()
    viz.matplotlib.save_fig(folder_save, "force-displacement")

    if plotMesh:
        viz.matplotlib.plot_mesh(simu.mesh)

    if makeParaview:
        io.paraview.save_simu(simu, folder_save)

    if makeMovie:
        simu.set_iter(-1)
        deformFactor = L * 0.05 / simu.result("displacement_norm").max()

        num_iterations = simu.num_iterations
        iterations = np.arange(0, num_iterations, num_iterations // 20)

        def Func(plotter, iter):
            simu.set_iter(iterations[iter])
            thresh = viz.pyvista._pv_mesh(simu, "damage", deformFactor).threshold(
                (0, 0.8)
            )
            viz.pyvista.plot(
                thresh, "damage", plot_mesh=True, plotter=plotter, clim=(0, 1)
            )

        viz.pyvista.movie_func(Func, iterations.size, folder_save, "damage.gif")

    if doSimu:
        viz.matplotlib.plot_tic_history(folder_save, details=False)

    plt.show()
