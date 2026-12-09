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
from easyfea.fem import assemble_projector, Kinematics, optimize_mesh


def zz1_error(simu: simulations.Elastic) -> tuple[float, np.ndarray]:
    """ZZ1 error, globally and per element: the strain energy of the raw stress against the node-smoothed one [F. Pled, Vers une stratégie robuste ... ingénierie mécanique, p. 20-21]."""
    mesh, material = simu.mesh, simu.material
    thickness = material.thickness if simu.dim == 2 else 1.0
    list_kinematics = [
        Kinematics(group_elem, simu.displacement, MatrixType.RIGI)
        for group_elem in mesh.get_list_group_elem(simu.dim)
    ]
    list_Sigma = [material.compute_sigma(kinematics) for kinematics in list_kinematics]
    # element stresses averaged at the nodes
    sigma_n = mesh.get_node_values(
        np.concatenate([np.mean(sigma, 1) for sigma in list_Sigma])
    )
    list_W_e, list_Ws_e = [], []
    for kinematics, sigma in zip(list_kinematics, list_Sigma):
        group_elem = kinematics.group_elem
        wJ = thickness * group_elem.get_weighted_jacobian(MatrixType.RIGI)
        epsilon = kinematics.compute_epsilon()
        sigma_s = group_elem.interpolate_at_quadrature_points(sigma_n)
        list_W_e.append((wJ * (0.5 * sigma @ epsilon)).integrate())
        list_Ws_e.append((wJ * (0.5 * sigma_s @ epsilon)).integrate())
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
    folder = paths.get_results_dir()
    plot_proj = False
    make_movie = True
    make_paraview = False

    # geom
    L = 120  # mm
    h = L * 0.3
    b = h

    # load
    P = 800  # N
    line_load = P / h  # N/mm
    surf_load = P / h / b  # N/mm2

    # criteria
    threshold = (
        1 / 100 if dim == 2 else 0.04
    )  # Target error for the optimization process
    iter_max = 20  # Maximum number of iterations
    coef = 1 / 10  # Scaling coefficient for the optimization process

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    if dim == 2:
        elem_type = ElemType.TRI3
    else:
        elem_type = ElemType.TETRA4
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

    def do_mesh(refine_geom=None) -> Mesh:
        """Function used to generate the mesh."""
        if dim == 2:
            return points.create_mesh_2d([], elem_type, [], [refine_geom])
        else:
            return points.create_mesh_extrusion(
                [], [0, 0, b], [], elem_type, [], [refine_geom]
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
    # Results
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

        viz.pyvista.create_movie_func(func, simu.num_iterations, folder, "bracket.gif")

    viz.matplotlib.plot_tic_history()
    plt.show()
