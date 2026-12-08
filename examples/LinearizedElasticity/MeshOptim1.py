# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
MeshOptim1
==========

Mesh optimization using the ZZ1 criterion for a bending bracket.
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
    MatrixType,
)
from easyfea.geoms import Point, Points
from easyfea.fem import assemble_projector, Kinematics, mesh_optim


def ZZ1(simu: simulations.Elastic) -> tuple[float, np.ndarray]:
    """ZZ1 error, globally and per element: the strain energy of the raw stress against the node-smoothed one [F. Pled, Vers une stratégie robuste ... ingénierie mécanique, p. 20-21]."""
    mesh, material = simu.mesh, simu.material
    thickness = material.thickness if simu.dim == 2 else 1.0
    list_kinematics = [
        Kinematics(groupElem, simu.displacement, MatrixType.RIGI)
        for groupElem in mesh.get_list_group_elem(simu.dim)
    ]
    list_Sigma = [material.compute_sigma(kinematics) for kinematics in list_kinematics]
    # element stresses averaged at the nodes
    Sigma_n = mesh.get_node_values(
        np.concatenate([np.mean(Sigma, 1) for Sigma in list_Sigma])
    )
    list_W_e, list_Ws_e = [], []
    for kinematics, Sigma in zip(list_kinematics, list_Sigma):
        groupElem = kinematics.group_elem
        wJ = thickness * groupElem.get_weighted_jacobian(MatrixType.RIGI)
        Epsilon = kinematics.compute_epsilon()
        Sigma_s = groupElem.interpolate_e_q(Sigma_n)
        list_W_e.append((wJ * (0.5 * Sigma @ Epsilon)).integrate())
        list_Ws_e.append((wJ * (0.5 * Sigma_s @ Epsilon)).integrate())
    W_e, Ws_e = np.concatenate(list_W_e), np.concatenate(list_Ws_e)
    W = W_e.sum()
    return float(abs(W - Ws_e.sum()) / W), np.abs(Ws_e - W_e) / W


if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------
    dim = 2

    # outputs
    folder = paths.results_dir()
    plotProj = False
    makeMovie = True
    makeParaview = False

    # geom
    L = 120  # mm
    h = L * 0.3
    b = h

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
    N = 2

    pt1 = Point(is_open=True, r=-10)
    pt2 = Point(x=L)
    pt3 = Point(x=L, y=h)
    pt4 = Point(x=h, y=h, r=10)
    pt5 = Point(x=h, y=L)
    pt6 = Point(y=L)
    pt7 = Point(x=h, y=h)

    points = Points([pt1, pt2, pt3, pt4, pt5, pt6], h / N)

    viz.pyvista.plot_geoms(points.get_contour()).show()

    def DoMesh(refineGeom=None) -> Mesh:
        """Function used to generate the mesh."""
        if dim == 2:
            return points.mesh_2d([], elemType, [], [refineGeom])
        else:
            return points.mesh_extrude([], [0, 0, b], [], elemType, [], [refineGeom])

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

        viz.pyvista.movie_func(func, simu.num_iterations, folder, "bracket.gif")

    viz.matplotlib.plot_tic_history()
    plt.show()
