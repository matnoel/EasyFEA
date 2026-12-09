# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
MeshOptim3
==========

Mesh optimization using the ZZ1 criterion for a letter weigher.
"""

# sphinx_gallery_thumbnail_number = -2

import matplotlib.pyplot as plt
import numpy as np

from easyfea import (
    paths,
    terminal,
    viz,
    models,
    ElemType,
    Mesh,
    simulations,
    io,
)
from easyfea.geoms import Point, Points
from easyfea.fem import assemble_projector, optimize_mesh

from MeshOptim1 import zz1_error

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------
    dim = 2

    # outputs
    folder = paths.get_results_dir()
    plot_proj = False
    make_movie = True
    make_paraview = False

    # geom
    L = 80
    h1 = L / 4
    e1 = h1 * 0.1
    h2 = (h1 - e1) * 0.95
    e2 = (h1 - e1 - h2) / 2
    r = h2 / 4
    opening_width = L / 2
    b = h1

    # load
    P = 800  # N
    line_load = P / h1  # N/mm
    surf_load = P / h1 / b  # N/mm2

    # criteria
    threshold = 0.04  # Target error for the optimization process
    iter_max = 20  # Maximum number of iterations
    coef = 1 / 10  # Scaling coefficient for the optimization process

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    if dim == 2:
        elem_type = ElemType.TRI3
    else:
        elem_type = ElemType.TETRA4
    mesh_size = r / 3

    pt1 = Point()
    pt2 = Point(L - h1)
    pt3 = pt2 + [e1, -e1]
    pt4 = Point(L, -e1)
    pt5 = pt4 + [0, h1]
    pt6 = Point(h1, h1 - e1)
    pt7 = pt6 + [-e1, e1]
    pt8 = pt1 + [0, h1]

    points = Points([pt1, pt2, pt3, pt4, pt5, pt6, pt7, pt8], mesh_size)

    p1 = Point(L / 2 - opening_width / 2, e2, r=r)
    p2 = Point(L / 2 - opening_width / 2 + 2 * r, e2, r=r)
    p3 = Point(L / 2 - opening_width / 2 + 2 * r, e2 + r)
    p4 = p3.copy()
    p4.mirror((L / 2, (h1 - e1) / 2), (1, 0))
    p5 = p2.copy()
    p5.mirror((L / 2, (h1 - e1) / 2), (1, 0))
    p6 = p1.copy()
    p6.mirror((L / 2, (h1 - e1) / 2), (1, 0))
    p7 = p6.copy()
    p7.mirror((L / 2, (h1 - e1) / 2), (0, 1))
    p8 = p5.copy()
    p8.mirror((L / 2, (h1 - e1) / 2), (0, 1))
    p9 = p4.copy()
    p9.mirror((L / 2, (h1 - e1) / 2), (0, 1))
    p10 = p3.copy()
    p10.mirror((L / 2, (h1 - e1) / 2), (0, 1))
    p11 = p2.copy()
    p11.mirror((L / 2, (h1 - e1) / 2), (0, 1))
    p12 = p1.copy()
    p12.mirror((L / 2, (h1 - e1) / 2), (0, 1))

    inclusion = Points(
        [p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12], mesh_size, is_filled=False
    )
    inclusions = [inclusion]

    viz.pyvista.plot_geoms([points.get_contour(), inclusion.get_contour()]).show()

    def do_mesh(refine_geom=None) -> Mesh:
        """Function used to generate the mesh."""
        if dim == 2:
            return points.create_mesh_2d(inclusions, elem_type, [], [refine_geom])
        else:
            return points.create_mesh_extrusion(
                inclusions, [0, 0, b], [], elem_type, [], [refine_geom]
            )

    # Construct the initial mesh
    mesh = do_mesh()
    viz.pyvista.plot_mesh(mesh).show()

    # ----------------------------------------------
    # Material and Simulation
    # ----------------------------------------------
    material = models.elastic.Isotropic(dim, E=210000, v=0.3, thickness=b)
    simu = simulations.Elastic(mesh, material)
    simu.rho = 8100 * 1e-9

    def solve_on(mesh: Mesh) -> tuple[bool, np.ndarray]:
        """Solves on `mesh`; converged once the ZZ1 error is below `threshold`."""
        simu.mesh = mesh

        # get the nodes
        nodes_Fixed = mesh.get_nodes_where(lambda x, y, z: x == 0)
        nodes_Load = mesh.get_nodes_where(lambda x, y, z: x == L)

        # do the simulation
        simu.reset_bc()
        simu.add_dirichlet(
            nodes_Fixed, [0] * dim, simu.get_unknowns(), description="Fixed"
        )
        simu.add_surface_load(nodes_Load, [-surf_load], ["y"])

        simu.solve()

        simu.save_iter()

        error, error_e = zz1_error(simu)
        print(f"error = {error * 100:.3f} %")
        return error < threshold, error_e

    mesh = optimize_mesh(do_mesh, solve_on, iter_max, coef)
    viz.pyvista.plot_boundary_conditions(simu).show()

    # ----------------------------------------------
    # Plot
    # ----------------------------------------------
    viz.pyvista.plot_mesh(mesh).show()
    viz.pyvista.plot(simu, zz1_error(simu)[1], at_nodes=False, num_colors=11).show()

    if plot_proj:
        simu.set_iter(0)
        mesh0 = simu.mesh
        u0 = np.reshape(simu.displacement, (mesh0.num_nodes, -1))

        simu.set_iter(1)
        mesh1 = simu.mesh

        proj = assemble_projector(mesh0, mesh1)
        u_proj = np.zeros((mesh1.num_nodes, dim), dtype=float)
        for d in range(dim):
            u_proj[:, d] = proj @ u0[:, d]

        ax = viz.matplotlib.plot(
            mesh0, np.linalg.norm(u0, axis=1), plot_mesh=True, title="u0"
        )
        ax.plot(*mesh1.coord[:, :dim].T, ls="", marker="+", c="k", label="new nodes")
        ax.legend()
        viz.matplotlib.plot(
            mesh1, np.linalg.norm(u_proj, axis=1), plot_mesh=True, title="uProj"
        )

    if make_paraview:
        io.paraview.save_simu(simu, folder)

    if make_movie:

        def func(plotter, n):
            simu.set_iter(n)

            viz.pyvista.plot_mesh(simu, plotter=plotter)

            zz1 = zz1_error(simu)[0]

            plotter.add_title(f"ZZ1 = {zz1 * 100:.2f} %")

        viz.pyvista.create_movie_func(
            func, simu.num_iterations, folder, "letterWeigher.gif"
        )

    viz.matplotlib.plot_tic_history()
    plt.show()
