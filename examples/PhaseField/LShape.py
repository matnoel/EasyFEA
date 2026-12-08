# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
LShape
======

Damage simulation for a L-part.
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
from easyfea.geoms import Point, Points, Domain, Circle

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # simu options
    doSimu = True
    meshTest = True
    optimMesh = True

    # outputs
    folder = paths.results_dir()
    pltIter = False
    pltLoad = False
    makeMovie = True
    makeParaview = False

    # geom
    dim = 2
    L = 250  # mm
    nL = 50
    ep = 100

    # model
    E = 2e4  # MPa
    v = 0.18

    split = models.PhaseField.SplitType.Miehe
    regu = models.PhaseField.ReguType.AT1
    Gc = 130  # J/m2
    Gc *= 1000 / 1e6  # mJ/mm2

    # convergence
    tolConv = 1e-0
    convOption = 2

    # load
    uMax = 1  # mm
    inc0 = uMax / 25
    inc1 = inc0 / 2

    config = f"""
    uMax = {uMax}
    inc0 = {inc0}
    inc1 = {inc1}

    while ud <= uMax:
    
        ud += inc0 if simu.damage.max() < 0.6 else inc1

        simu.add_dirichlet(nodes_circle, [0], ['d'], simu.D)
        simu.add_dirichlet(nodes_y0, [0]*dim, simu.get_dofs())
        simu.add_dirichlet(nodes_load, [ud], ['y'])
    """

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    l0 = L / nL

    if meshTest:
        hC = l0
    else:
        hC = 0.5
        # hC = 0.25

    p1 = Point()
    p2 = Point(L, 0)
    p3 = Point(L, L)
    p4 = Point(2 * L - 30, L)
    p5 = Point(2 * L, L)
    p6 = Point(2 * L, 2 * L)
    p7 = Point(0, 2 * L)
    if optimMesh:
        h = 100
        refineDomain = Domain(Point(0, L - h / 3), Point(L + h / 3, L + h), hC)
        hD = hC * 5
    else:
        refineDomain = None
        hD = hC

    contour = Points([p1, p2, p3, p4, p5, p6, p7], hD)

    circle = Circle(p5, 100)

    if dim == 2:
        mesh = contour.mesh_2d([], ElemType.TRI3, refine_geoms=[refineDomain])
    else:
        mesh = contour.mesh_extrude(
            [], [0, 0, -ep], [3], ElemType.HEXA8, refine_geoms=[refineDomain]
        )

    # viz.matplotlib.plot_mesh(mesh)
    # viz.matplotlib.plot_tags(mesh)
    # from easyfea import viz
    # viz.pyvista.plot_mesh(mesh).show()

    nodes_y0 = mesh.nodes_conditions(lambda x, y, z: y == 0)
    nodes_load = mesh.nodes_conditions(lambda x, y, z: (y == L) & (x >= 2 * L - 30))
    node3 = mesh.nodes_point(p3)
    node4 = mesh.nodes_point(p4)
    nodes_circle = mesh.nodes_cylinder(circle, direction=[0, 0, ep])
    nodes_edges = mesh.nodes_conditions(lambda x, y, z: (x == 0) | (y == 0))

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------
    material = models.elastic.Isotropic(dim, E, v, True, ep)
    pfm = models.PhaseField(material, split, regu, Gc, l0)

    folder_save = simulations.PhaseField.folder(
        f"{folder}{dim}D",
        "",
        pfm.split,
        pfm.regularization,
        "",
        tolConv,
        "",
        meshTest,
        optimMesh,
        num_l0=nL,
    )

    terminal.print_color(folder_save, "green", end="\n")

    if doSimu:
        simu = simulations.PhaseField(mesh, pfm, folder=folder_save)
        simu.results_set_bc_summary(config)

        dofsY_load = simu.bc_dofs_nodes(nodes_load, ["y"])

        if pltIter:
            axIter = viz.matplotlib.plot(simu, "damage")

            axLoad = viz.matplotlib.init_axes()
            axLoad.set_xlabel("displacement [mm]")
            axLoad.set_ylabel("load [kN]")

        list_ud = []
        list_f = []
        ud = -inc0
        iter = -1

        while ud <= uMax:
            # update displacement
            iter += 1
            ud += inc0 if simu.damage.max() < 0.6 else inc1

            # update boundary conditions
            simu.bc_init()
            simu.add_dirichlet(nodes_circle, [0], ["d"], simu.D)
            simu.add_dirichlet(nodes_y0, [0] * dim, simu.get_unknowns())
            simu.add_dirichlet(nodes_load, [ud], ["y"])

            # solve
            u, d, convergence = simu.solve(tolConv, 500, convOption)
            # calc load
            f = simu.compute_resultant(dofsY_load)

            # saves load and displacement
            list_ud.append(ud)
            list_f.append(f)

            # print iter
            simu.results_set_iteration_summary(iter, ud, "mm", ud / uMax, True)

            # saves iteration
            simu.save_iter()

            if pltIter:
                plt.figure(axIter.figure)
                viz.matplotlib.plot(simu, "damage", ax=axIter)
                plt.pause(1e-12)

                plt.figure(axLoad.figure)
                axLoad.scatter(ud, f / 1000, c="black")
                plt.pause(1e-12)

            if not convergence or simu.detect_damage(nodes_edges):
                # stops simulation if damage occurs on edges or convergence has not been reached
                break

        # saves load and displacement
        simulations.save_pickle((list_f, list_ud), folder_save, "force-displacement")

        # saves the simulation
        simu.save(folder_save)

    else:
        simu = simulations.load_simu(folder_save)
        mesh = simu.mesh

    list_f, list_ud = simulations.load_pickle(folder_save, "force-displacement")

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    viz.matplotlib.plot(simu, "damage", folder=folder_save)
    viz.matplotlib.plot_mesh(simu)
    viz.matplotlib.plot_boundary_conditions(simu)

    axLoad = viz.matplotlib.init_axes()
    axLoad.set_xlabel("displacement [mm]")
    axLoad.set_ylabel("load [kN]")
    axLoad.plot(list_ud, np.abs(list_f) / 1000, c="blue")
    viz.matplotlib.save_fig(folder_save, "forcedep")

    viz.matplotlib.plot_iter_summary(simu, folder_save)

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

    if makeParaview:
        io.paraview.save_simu(simu, folder_save)

    plt.show()
