# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
CT
==

Performs damage simulation on a CT specimen.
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
from easyfea.geoms import Point, Points, Circle, Line, Contour, Domain

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Config
    # ----------------------------------------------

    dim = 2

    # simu options
    do_simu = True
    mesh_test = True
    optim_mesh = True

    # outputs
    folder = paths.get_results_dir()
    plot_geom = False
    plot_iter = False
    make_paraview = False
    make_movie = True

    # geom
    L = 60  # mm
    e = 4
    t = 30
    r = 2
    t2 = 15
    diam = 8
    thickness = 8

    # model
    Gc = 100
    num_l0 = 100
    l0 = L / num_l0
    split = models.PhaseField.SplitType.MIEHE
    regu = models.PhaseField.ReguType.AT1

    folder_save = simulations.PhaseField.get_folder(
        f"{folder}{dim}D",
        "",
        split,
        regu,
        "",
        1,
        "",
        mesh_test,
        optim_mesh,
        num_l0=num_l0,
    )

    terminal.print_color(folder_save, "green", end="\n")

    # ----------------------------------------------
    # Geom
    # ----------------------------------------------
    cl1 = l0 if mesh_test else l0 / 2  # meshSize on the crack
    cl2 = l0 * 2 if optim_mesh else cl1
    mesh_size = l0 / 2

    pt1 = Point(0, -L / 2)
    pt2 = Point(L, -L / 2)
    pt3 = Point(L, L / 2)
    pt4 = Point(0, L / 2)
    pt5 = Point(0, e / 2)
    pt6 = Point(t + r, e / 2, r=r)
    pt7 = Point(t + r, -e / 2, r=r)
    pt8 = Point(0, -e / 2)
    points = Points([pt1, pt2, pt3, pt4, pt5, pt6, pt7, pt8], cl2)

    contour = points.get_contour()

    circle1 = Circle(Point(t2, -L / 2 + t2), diam, cl2)
    circle2 = Circle(Point(t2, L / 2 - t2), diam, cl2)

    if plot_geom:
        ax = viz.matplotlib.plot_geoms(contour)
        viz.matplotlib.plot_geoms([circle1, circle2], ax=ax)

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    refine_geom = (
        Domain(Point(t, -e * 1.5), Point(L, e * 1.5, thickness), cl1)
        if optim_mesh
        else None
    )

    if plot_geom:
        viz.matplotlib.plot_geoms(refine_geom, ax=ax)

    if dim == 2:
        crack = Line(
            Point(t + r, 0, is_open=True), Point(t + r + 6, 0), cl1, is_open=True
        )

        mesh = contour.create_mesh_2d(
            [circle1, circle2],
            ElemType.TRI3,
            cracks=[crack],
            refine_geoms=[refine_geom],
        )
    else:
        elem_type = ElemType.PRISM6

        pc1 = Point(t + r, 0, 0, True)
        pc2 = Point(t + r + 6, 0, 0)
        pc3 = pc2 + [0, 0, thickness]
        pc4 = Point(t + r, 0, thickness, True)
        line1 = Line(pc1, pc2, cl1, True)
        line2 = Line(pc2, pc3, cl1, False)
        line3 = Line(pc3, pc4, cl1, True)
        line4 = Line(pc4, pc1, cl1, True)
        crack = Contour([line1, line2, line3, line4], is_open=True)
        cracks = [crack]

        if plot_geom:
            viz.matplotlib.plot_geoms(crack, ax=ax)

        mesh = contour.create_mesh_extrusion(
            [circle1, circle2],
            [0, 0, thickness],
            [4],
            elem_type,
            cracks=cracks,
            additional_lines=[line1],
            refine_geoms=[refine_geom],
        )

    # viz.pyvista.plot_mesh(mesh).show()

    nodes_1 = mesh.get_nodes_cylinder(circle1)
    nodes_2 = mesh.get_nodes_cylinder(circle2)

    nodes_x_l = mesh.get_nodes_where(lambda x, y, z: x == L)

    # ----------------------------------------------
    # Simu
    # ----------------------------------------------

    mat = models.elastic.Isotropic(dim, thickness=thickness, plane_stress=True)

    pfm = models.PhaseField(mat, split, regu, Gc, l0)

    if do_simu:
        displacements = np.linspace(0, L / 40, 30)

        config = """
        displacements = np.linspace(0, L/40, 30)

        for i, dep in enumerate(displacements):

            if dim == 2:
                simu.add_dirichlet(nodes_1, [0,-dep], ["x","y"])
                simu.add_dirichlet(nodes_2, [0,dep], ["x","y"])
            else:
                simu.add_dirichlet(nodes_1, [0,-dep, 0], ["x", "y", "z"])
                simu.add_dirichlet(nodes_2, [0,dep, 0], ["x", "y", "z"])
        """

        simu = simulations.PhaseField(mesh, pfm, folder=folder_save)
        simu.set_results_bc_summary(config)

        if plot_iter:
            ax = viz.matplotlib.plot(simu, "damage", 1, plot_mesh=True)

        for i, dep in enumerate(displacements):
            simu.reset_bc()

            if dim == 2:
                simu.add_dirichlet(nodes_1, [0, -dep], ["x", "y"])
                simu.add_dirichlet(nodes_2, [0, dep], ["x", "y"])
            else:
                simu.add_dirichlet(nodes_1, [0, -dep, 0], ["x", "y", "z"])
                simu.add_dirichlet(nodes_2, [0, dep, 0], ["x", "y", "z"])

            # viz.pyvista.plot_boundary_conditions(simu).show()

            u, d, converg = simu.solve()

            simu.set_results_iteration_summary(
                i, dep, "mm", i / displacements.size, remove=True
            )

            assert converg

            simu.save_iter()

            if simu.detect_damage(nodes_x_l, 1):
                break

            if plot_iter:
                viz.matplotlib.plot(simu, "damage", 1, plot_mesh=True, ax=ax)
                plt.pause(1e-12)

        simu.save(folder_save)

    else:
        simu: simulations.PhaseField = simulations.load_simu(folder_save)

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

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

    viz.matplotlib.plot(simu, "damage", folder=folder_save)
    viz.matplotlib.plot(simu, "uy", deform_factor=1)
    viz.matplotlib.plot_mesh(mesh)
    viz.matplotlib.plot_tags(mesh, folder=folder_save)

    plt.show()
