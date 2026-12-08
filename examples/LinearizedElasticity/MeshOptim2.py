# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
MeshOptim2
==========

Mesh optimization with the ZZ1 criterion for a bending part.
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
from easyfea.fem import assemble_projector, mesh_optim

from MeshOptim1 import ZZ1

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------
    dim = 2

    # geom
    L = 120
    h = L * 2 / 3
    b = h
    r = h / (2 + 1e-2)
    e = (L - 2 * r) / 2

    # outputs
    folder = paths.results_dir()
    plotProj = False
    makeMovie = True
    makeParaview = False

    # load
    P = 800  # N
    lineLoad = P / h  # N/mm
    surfLoad = P / h / b  # N/mm2

    # criteria
    threshold = (
        1 / 100 if dim == 2 else 0.04
    )  # Target error for the optimization process
    iterMax = 20  # Maximum number of iterations
    coef = 1 / 10  # Scaling coefficient for the optimization process

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    if dim == 2:
        elemType = ElemType.TRI3
    else:
        elemType = ElemType.TETRA4
    meshSize = h / 10

    pt1 = Point()
    pt2 = Point(e, 0)
    pt3 = Point(e, r, r=r)
    pt4 = Point(L - e, r, r=r)
    pt5 = Point(L - e, 0)
    pt6 = Point(L, 0)

    pt7 = Point(L, h)
    pt8 = Point(L - e, h)
    pt9 = Point(L - e, h - r, r=r)
    pt10 = Point(e, h - r, r=r)
    pt11 = Point(e, h)
    pt12 = Point(0, h)

    points = Points(
        [pt1, pt2, pt3, pt4, pt5, pt6, pt7, pt8, pt9, pt10, pt11, pt12], meshSize
    )
    inclusions = []

    viz.pyvista.plot_geoms(points.get_contour()).show()

    def DoMesh(refineGeom=None) -> Mesh:
        """Function used to generate the mesh."""
        if dim == 2:
            return points.mesh_2d(inclusions, elemType, [], [refineGeom])
        else:
            return points.mesh_extrude(
                inclusions, [0, 0, b], [], elemType, [], [refineGeom]
            )

    # Construct the initial mesh
    mesh = DoMesh()
    viz.pyvista.plot_mesh(mesh).show()

    # ----------------------------------------------
    # Material and Simulation
    # ----------------------------------------------
    material = models.elastic.Isotropic(dim, E=210000, v=0.3, thickness=b)
    simu = simulations.Elastic(mesh, material)
    simu.rho = 8100 * 1e-9

    def Solve_on(mesh: Mesh) -> tuple[bool, np.ndarray]:
        """Solves on `mesh`; converged once the ZZ1 error is below `threshold`."""
        simu.mesh = mesh

        # get the nodes
        nodes_Fixed = mesh.nodes_conditions(lambda x, y, z: x == 0)
        nodes_Load = mesh.nodes_conditions(lambda x, y, z: x == L)

        # do the simulation
        simu.bc_init()
        simu.add_dirichlet(
            nodes_Fixed, [0] * dim, simu.get_unknowns(), description="Fixed"
        )
        simu.add_surf_load(nodes_Load, [-surfLoad], ["y"])

        simu.solve()

        simu.save_iter()

        error, error_e = ZZ1(simu)
        print(f"error = {error * 100:.3f} %")
        return error < threshold, error_e

    mesh = mesh_optim(DoMesh, Solve_on, iterMax, coef)
    viz.pyvista.plot_boundary_conditions(simu).show()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    viz.pyvista.plot_mesh(mesh).show()
    viz.pyvista.plot(simu, ZZ1(simu)[1], at_nodes=False, num_colors=11).show()

    if plotProj:
        simu.set_iter(0)
        mesh0 = simu.mesh
        u0 = np.reshape(simu.displacement, (mesh0.num_nodes, -1))

        simu.set_iter(1)
        mesh1 = simu.mesh

        proj = assemble_projector(mesh0, mesh1)
        uProj = np.zeros((mesh1.num_nodes, dim), dtype=float)
        for d in range(dim):
            uProj[:, d] = proj @ u0[:, d]

        ax = viz.matplotlib.plot(
            mesh0, np.linalg.norm(u0, axis=1), plot_mesh=True, title="u0"
        )
        ax.plot(*mesh1.coord[:, :dim].T, ls="", marker="+", c="k", label="new nodes")
        ax.legend()
        viz.matplotlib.plot(
            mesh1, np.linalg.norm(uProj, axis=1), plot_mesh=True, title="uProj"
        )

    if makeParaview:
        io.paraview.save_simu(simu, folder)

    if makeMovie:

        def func(plotter, n):
            simu.set_iter(n)

            viz.pyvista.plot_mesh(simu, plotter=plotter)

            zz1 = ZZ1(simu)[0]

            plotter.add_title(f"ZZ1 = {zz1 * 100:.2f} %")

        viz.pyvista.movie_func(func, simu.num_iterations, folder, "lmt.gif")

    viz.matplotlib.plot_tic_history()
    plt.show()
