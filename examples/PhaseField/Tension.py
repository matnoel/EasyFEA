# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Tension
=======

Damage simulation for a plate subjected to tension.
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
from easyfea.geoms import Point, Points, Domain, Line, Contour

if __name__ == "__main__":
    # ----------------------------------------------
    # Configurations
    # ----------------------------------------------
    dim = 2

    # simu options
    doSimu = True
    meshTest = True
    openCrack = True
    optimMesh = True

    # outputs
    folder = paths.results_dir() + f"{dim}D"
    plotMesh = False
    plotEnergy = False
    makeParaview = False
    makeMovie = True

    # phasefield
    maxIter = 1000
    tolConv = 1e-0  # 1e-1, 1e-2, 1e-3
    pfmSolver = models.PhaseField.SolverType.History

    # Available splits: Bourdin, Amor, Miehe, Stress (isotropic)
    #                   He, AnisotStrain, AnisotStress, Zhang (anisotropic)
    split = models.PhaseField.SplitType.Bourdin

    # Available regus: AT1, AT2
    regu = models.PhaseField.ReguType.AT1

    # ----------------------------------------------
    # Geometry
    # ----------------------------------------------
    L = 1e-3  # m
    l0 = 8.5e-6
    thickness = 1 if dim == 2 else 0.1 / 1000

    # ----------------------------------------------
    # Material
    # ----------------------------------------------
    E = 210e9  # Pa
    v = 0.3
    Gc = 2.7e3  # J/m2

    folder_save = simulations.PhaseField.folder(
        folder,
        "",
        split,
        regu,
        "",
        tolConv,
        pfmSolver,
        meshTest,
        optimMesh,
        not openCrack,
    )
    terminal.print_color(folder_save, "green", end="\n")

    if doSimu:
        # ----------------------------------------------
        # Mesh
        # ----------------------------------------------
        clC = l0 * 2 if meshTest else l0 / 2
        if optimMesh:
            clD = clC * 4
            gap = L * 0.05
            refineDomain = Domain(
                Point(L / 2 - gap, L / 2 - gap),
                Point(L, L / 2 + gap, thickness),
                clC,
            )
        else:
            clD = clC
            refineDomain = None

        pt1 = Point()
        pt2 = Point(L)
        pt3 = Point(L, L)
        pt4 = Point(0, L)
        contour = Points([pt1, pt2, pt3, pt4], clD)

        if dim == 2:
            ptC1 = Point(0, L / 2, is_open=openCrack)
            ptC2 = Point(L / 2, L / 2)
            cracks = [Line(ptC1, ptC2, clC, is_open=openCrack)]
        elif dim == 3:
            meshSize = clD if optimMesh else clC
            ptC1 = Point(0, L / 2, 0, is_open=openCrack)
            ptC2 = Point(L / 2, L / 2, 0)
            ptC3 = Point(L / 2, L / 2, thickness)
            ptC4 = Point(0, L / 2, thickness, is_open=openCrack)
            l1 = Line(ptC1, ptC2, meshSize, openCrack)
            l2 = Line(ptC2, ptC3, meshSize, False)
            l3 = Line(ptC3, ptC4, meshSize, openCrack)
            l4 = Line(ptC4, ptC1, meshSize, openCrack)
            cracks = [Contour([l1, l2, l3, l4])]

        if dim == 2:
            mesh = contour.mesh_2d([], ElemType.TRI3, cracks, [refineDomain])
        elif dim == 3:
            mesh = contour.mesh_extrude(
                [], [0, 0, thickness], [3], ElemType.TETRA4, cracks, [refineDomain]
            )

        # Nodes
        nodes_upper = mesh.nodes_conditions(lambda x, y, z: y == L)
        nodes_lower = mesh.nodes_conditions(lambda x, y, z: y == 0)
        nodes_right = mesh.nodes_conditions(
            lambda x, y, z: (x == L) & (y > 0) & (y < L)
        )
        nodes_crack = mesh.nodes_conditions(lambda x, y, z: (y == L / 2) & (x <= L / 2))
        if openCrack:
            nodes_detect = mesh.nodes.copy()
        else:
            nodes_detect = np.array(list(set(mesh.nodes) - set(nodes_crack)))

        # Builds edge nodes
        nodes_edges = []
        for nodes in [nodes_lower, nodes_right, nodes_upper]:
            nodes_edges.extend(nodes)

        # ----------------------------------------------
        # Material
        # ----------------------------------------------
        material = models.elastic.Isotropic(
            dim, E=E, v=v, plane_stress=False, thickness=thickness
        )
        pfm = models.PhaseField(material, split, regu, Gc=Gc, l0=l0, solver=pfmSolver)

        # ----------------------------------------------
        # Boundary conditions
        # ----------------------------------------------
        uinc0 = 1e-7 if meshTest else 1e-8
        num_increments = 40 if meshTest else 400
        uinc1 = 1e-8 if meshTest else 1e-9
        N1 = 400 if meshTest else 4000
        threshold = uinc0 * num_increments
        dep0 = threshold
        dep1 = dep0 + uinc1 * N1
        config = f"""
        uinc0 = {uinc0:.1e} (dep < threshold={threshold:.2e})
        uinc1 = {uinc1:.1e}
        
        while True:
            if not openCrack:
                simu.add_dirichlet(nodes_crack, [1], ["d"], simu.D)
            simu.add_dirichlet(nodes_upper, [0, dep], ["x", "y"])
            simu.add_dirichlet(nodes_lower, [0], ["y"])
        """

        def Loading(dep):
            simu.bc_init()
            if not openCrack:
                simu.add_dirichlet(nodes_crack, [1], ["d"], simu.D)
            if dim == 2:
                simu.add_dirichlet(nodes_upper, [0, dep], ["x", "y"])
            elif dim == 3:
                simu.add_dirichlet(nodes_upper, [0, dep, 0], ["x", "y", "z"])
            simu.add_dirichlet(nodes_lower, [0], ["y"])

        # ----------------------------------------------
        # Simulation
        # ----------------------------------------------
        simu = simulations.PhaseField(mesh, pfm, folder=folder_save)
        simu.results_set_bc_summary(config)

        dofsY_upper = simu.bc_dofs_nodes(nodes_upper, ["y"])

        nDetect = 0
        list_dep = []
        list_f = []
        dep = -uinc0
        iter = -1
        while True:
            iter += 1
            dep += uinc0 if dep < threshold else uinc1

            Loading(dep)

            u, _, converg = simu.solve(tolConv, maxIter, conv_option=1)
            simu.save_iter()

            simu.results_set_iteration_summary(iter, dep * 1e6, "µm", 0, True)

            if not converg:
                break

            f = simu.compute_resultant(dofsY_upper)
            list_dep.append(dep)
            list_f.append(f)

            if simu.detect_damage(nodes_edges, 1):
                nDetect += 1
                if nDetect == 10:
                    break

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
    viz.matplotlib.plot(
        simu,
        "damage",
        at_nodes=True,
        plot_mesh=False,
        folder=folder_save,
        filename="damage",
    )
    viz.matplotlib.plot_mesh(simu)
    viz.matplotlib.plot_iter_summary(simu, folder_save, None, None)
    viz.matplotlib.plot_boundary_conditions(simu)

    # ax = viz.matplotlib.init_axes()
    # ax.plot(np.abs(list_dep) * 1e6, np.abs(list_f) * 1e-6, c="blue")
    # ax.set_xlabel("ud [µm]")
    # ax.set_ylabel("f [kN/mm]")
    # ax.grid()
    # viz.matplotlib.save_fig(folder_save, "force-displacement")

    if plotMesh:
        viz.matplotlib.plot_mesh(simu.mesh)

    if plotEnergy:
        viz.matplotlib.plot_energy(simu, num_samples=400, folder=folder_save)

    if makeParaview:
        io.paraview.save_simu(simu, folder_save, 400)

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

    Tic.resume()

    if doSimu:
        viz.matplotlib.plot_tic_history(folder_save, False)

    plt.show()
