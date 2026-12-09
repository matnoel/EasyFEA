# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


"""
Shear
=====

Damage simulation for a plate subjected to shear.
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
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------
    dim = 2

    # simu options
    do_simu = True
    mesh_test = True
    open_crack = True
    optim_mesh = True

    # outputs
    folder = paths.results_dir() + f"{dim}D"
    plot_mesh = False
    plot_energy = False
    make_paraview = False
    make_movie = True

    # phasefield
    max_iter = 1000

    tol_conv = 1e-0  # 1e-1, 1e-2, 1e-3

    pfm_solver = models.PhaseField.SolverType.HISTORY

    # Available splits: Bourdin, Amor, Miehe, Stress (isotropic)
    #                   He, AnisotStrain, AnisotStress, Zhang (anisotropic)
    split = models.PhaseField.SplitType.MIEHE

    # Available regus: AT1, AT2
    regu = models.PhaseField.ReguType.AT1

    # ----------------------------------------------
    # Geometry
    # ----------------------------------------------
    L = 1e-3  # m
    l0 = 1e-5  # m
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
        tol_conv,
        pfm_solver,
        mesh_test,
        optim_mesh,
        not open_crack,
    )
    terminal.print_color(folder_save, "green", end="\n")

    if do_simu:
        # ----------------------------------------------
        # Mesh
        # ----------------------------------------------
        cl1 = l0 * 2 if mesh_test else l0 / 2
        if optim_mesh:
            cl2 = cl1 * 4
            gap = L * 0.05
            h = L if split == models.PhaseField.SplitType.BOURDIN else L / 2 + gap
            refine_domain = Domain(Point(L / 2 - gap, 0), Point(L, h, thickness), cl1)
        else:
            cl2 = cl1
            refine_domain = None

        pt1 = Point()
        pt2 = Point(L)
        pt3 = Point(L, L)
        pt4 = Point(0, L)
        contour = Points([pt1, pt2, pt3, pt4], cl2)

        if dim == 2:
            pt_c1 = Point(0, L / 2, is_open=open_crack)
            pt_c2 = Point(L / 2, L / 2)
            cracks = [Line(pt_c1, pt_c2, cl1, is_open=open_crack)]
        elif dim == 3:
            mesh_size = cl2 if optim_mesh else cl1
            pt_c1 = Point(0, L / 2, 0, is_open=open_crack)
            pt_c2 = Point(L / 2, L / 2, 0)
            pt_c3 = Point(L / 2, L / 2, thickness)
            pt_c4 = Point(0, L / 2, thickness, is_open=open_crack)
            l1 = Line(pt_c1, pt_c2, mesh_size, open_crack)
            l2 = Line(pt_c2, pt_c3, mesh_size, False)
            l3 = Line(pt_c3, pt_c4, mesh_size, open_crack)
            l4 = Line(pt_c4, pt_c1, mesh_size, open_crack)
            cracks = [Contour([l1, l2, l3, l4], is_open=open_crack)]

        if dim == 2:
            mesh = contour.mesh_2d([], ElemType.TRI3, cracks, [refine_domain])
        elif dim == 3:
            mesh = contour.mesh_extrude(
                [],
                [0, 0, thickness],
                [4],
                ElemType.PRISM6,
                cracks,
                [refine_domain],
                additional_lines=[l1],
            )

        # Nodes
        nodes_crack = mesh.get_nodes_conditions(
            lambda x, y, z: (y == L / 2) & (x <= L / 2)
        )
        nodes_upper = mesh.get_nodes_conditions(lambda x, y, z: y == L)
        nodes_lower = mesh.get_nodes_conditions(lambda x, y, z: y == 0)
        nodes_left = mesh.get_nodes_conditions(
            lambda x, y, z: (x == 0) & (y > 0) & (y < L)
        )
        nodes_right = mesh.get_nodes_conditions(
            lambda x, y, z: (x == L) & (y > 0) & (y < L)
        )
        nodes_edges = np.concatenate([nodes_lower, nodes_right, nodes_upper])

        # ----------------------------------------------
        # Material
        # ----------------------------------------------
        material = models.elastic.Isotropic(
            dim, E=E, v=v, plane_stress=False, thickness=thickness
        )
        pfm = models.PhaseField(material, split, regu, Gc, l0, pfm_solver)

        # ----------------------------------------------
        # Boundary conditions
        # ----------------------------------------------
        u_inc = 1e-7 if mesh_test else 1e-8
        N = 200 if mesh_test else 2000
        loadings = np.linspace(u_inc, u_inc * N, N, endpoint=True)

        config = f"""
        u_inc = {u_inc:.1e};  N = {N}
        loadings = np.linspace(u_inc, u_inc*N, N, endpoint=True)

        for iter, dep in enumerate(loadings):

            if not openCrack:
                simu.add_dirichlet(nodes_crack, [1], ["d"], simu.D)
            simu.add_dirichlet(nodes_left, [0], ["y"])
            simu.add_dirichlet(nodes_right, [0], ["y"])
            simu.add_dirichlet(nodes_upper, [dep, 0], ["x", "y"])
            simu.add_dirichlet(nodes_lower, [0]*dim, simu.get_unknowns())
        """

        def loading(dep):
            simu.reset_bc()
            if not open_crack:
                simu.add_dirichlet(nodes_crack, [1], ["d"], simu.D)
            simu.add_dirichlet(nodes_left, [0], ["y"])
            simu.add_dirichlet(nodes_right, [0], ["y"])
            simu.add_dirichlet(nodes_upper, [dep, 0], ["x", "y"])
            simu.add_dirichlet(nodes_lower, [0] * dim, simu.get_unknowns())

        # ----------------------------------------------
        # Simulation
        # ----------------------------------------------
        simu = simulations.PhaseField(mesh, pfm, folder=folder_save)
        simu.results_set_bc_summary(config)

        dofs_x_upper = simu.get_nodes_dofs(nodes_upper, ["x"])

        N = len(loadings)
        num_detect = 0
        list_dep = []
        list_f = []
        for iter, dep in enumerate(loadings):
            loading(dep)

            u, _, converg = simu.solve(tol_conv, max_iter, conv_option=2)
            simu.save_iter()

            simu.results_set_iteration_summary(iter, dep * 1e6, "µm", iter / N, True)

            if not converg:
                break

            f = simu.compute_resultant(dofs_x_upper)
            list_dep.append(dep)
            list_f.append(f)

            if simu.detect_damage(nodes_edges, 1):
                num_detect += 1
                if num_detect == 10:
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
        num_colors=25,
    )
    viz.matplotlib.plot_mesh(simu)
    viz.matplotlib.plot_iter_summary(simu, folder_save, None, None)
    viz.matplotlib.plot_boundary_conditions(simu)

    ax = viz.matplotlib.init_axes()
    ax.plot(np.abs(list_dep) * 1e6, np.abs(list_f) * 1e-6, c="blue")
    ax.set_xlabel("ud [µm]")
    ax.set_ylabel("f [kN/mm]")
    ax.grid()
    viz.matplotlib.save_fig(folder_save, "force-displacement")

    if plot_mesh:
        ax = viz.matplotlib.plot_mesh(simu.mesh, linewidth=0.3, color="white")
        ax.axis("off")
        ax.set_title("")
        viz.matplotlib.save_fig(folder_save, "mesh", transparent=True)

    if make_paraview:
        io.paraview.save_simu(simu, folder_save, 400)

    if make_movie:
        simu.set_iter(-1)
        deform_factor = L * 0.05 / simu.result("displacement_norm").max()

        num_iterations = simu.num_iterations
        iterations = np.arange(0, num_iterations, num_iterations // 20)

        def func(plotter, iter):
            simu.set_iter(iterations[iter])
            thresh = viz.pyvista._pv_mesh(simu, "damage", deform_factor).threshold(
                (0, 0.8)
            )
            viz.pyvista.plot(
                thresh, "damage", plot_mesh=True, plotter=plotter, clim=(0, 1)
            )

        viz.pyvista.movie_func(func, iterations.size, folder_save, "damage.gif")

    if plot_energy:
        viz.matplotlib.plot_energy(simu, num_samples=400, folder=folder_save)

    Tic.resume()

    if do_simu:
        viz.matplotlib.plot_tic_history(folder_save, False)

    plt.show()
