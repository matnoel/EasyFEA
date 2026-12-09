# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Homog5
======

Conduct 3d homogenization on a periodic mesh generated with `microgen <https://microgen.readthedocs.io/en/v1.3.2/examples/mesh.html#periodic-mesh>`_.
"""

# sphinx_gallery_thumbnail_number = -1

import matplotlib.pyplot as plt
import numpy as np

from easyfea import terminal, paths, models, simulations, io, viz
from easyfea.fem import FeArray, MatrixType

from Homog4 import compute_ukl, get_nodes, get_paired_nodes

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # use Periodic boundary conditions ?
    use_pbc = True
    plot_pbc = False
    plot_surfaces = False

    folder_results = paths.get_results_dir()
    meshes_dir = paths.join(paths.dirname(n=2), "_meshes")

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    gmsh_file = paths.join(meshes_dir, "octet_truss.msh")
    mesh = io.gmsh.load_mesh(gmsh_file)
    mesh.translate(*-mesh.center)  # center mesh on 0,0,0

    plotter = viz.pyvista.plot_mesh(mesh)
    plotter.show_grid()
    plotter.add_title("RVE")
    plotter.show()

    # ----------------------------------------------
    # Get paired nodes
    # ----------------------------------------------

    tuple_nodes = get_nodes(mesh, plot_surfaces=plot_surfaces)
    if use_pbc:
        nodes_kubc = None
        paired_nodes = get_paired_nodes(mesh, *tuple_nodes, plot_pbc=plot_pbc)
    else:
        nodes_kubc = set(np.concatenate(tuple_nodes))
        nodes_kubc = list(nodes_kubc)
        paired_nodes = None

    # ----------------------------------------------
    # Material and Simulation
    # ----------------------------------------------
    material = models.elastic.Isotropic(3, E=1, v=0.3)

    simu = simulations.Elastic(mesh, material)

    # ----------------------------------------------
    # Homogenization
    # ----------------------------------------------
    r2 = np.sqrt(2)
    E1 = np.array(
        [
            [1, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
        ]
    )
    E2 = np.array(
        [
            [0, 0, 0],
            [0, 1, 0],
            [0, 0, 0],
        ]
    )
    E3 = np.array(
        [
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 1],
        ]
    )
    E12 = np.array(
        [
            [0, 1 / r2, 0],
            [1 / r2, 0, 0],
            [0, 0, 0],
        ]
    )
    E13 = np.array(
        [
            [0, 0, 1 / r2],
            [0, 0, 0],
            [1 / r2, 0, 0],
        ]
    )
    E23 = np.array(
        [
            [0, 0, 0],
            [0, 0, 1 / r2],
            [0, 1 / r2, 0],
        ]
    )

    u11 = compute_ukl(simu, E1, nodes_kubc, paired_nodes, True)
    u22 = compute_ukl(simu, E2, nodes_kubc, paired_nodes)
    u33 = compute_ukl(simu, E3, nodes_kubc, paired_nodes)
    u12 = compute_ukl(simu, E12, nodes_kubc, paired_nodes, True)
    u13 = compute_ukl(simu, E13, nodes_kubc, paired_nodes)
    u23 = compute_ukl(simu, E23, nodes_kubc, paired_nodes)

    matrix_type = MatrixType.MASS
    u_e = np.stack(
        [mesh.locate_sol(u) for u in (u11, u22, u33, u23, u13, u12)],
        axis=-1,
    )  # (ne, npe·dim, 6)

    # ----------------------------------------------
    # Effective elasticity tensor (C_hom)
    # ----------------------------------------------
    wj_e_q = mesh.group_elem.get_weighted_jacobian(matrix_type)
    B_e_q = mesh.group_elem.get_strain_matrix(matrix_type)

    ne, nq, num_strains, _ = B_e_q.shape
    u_e_q = FeArray.repeat_over_quadrature_points(u_e, nq)
    C_Mat = FeArray.broadcast(
        material.C, ne, nq, tensor_shape=(num_strains, num_strains)
    )

    x_min, y_min, z_min = mesh.coord.min(axis=0)
    x_max, y_max, z_max = mesh.coord.max(axis=0)
    volume = (x_max - x_min) * (y_max - y_min) * (z_max - z_min)

    C_hom = (wj_e_q * C_Mat @ B_e_q @ u_e_q).sum((0, 1)) / volume

    formatted_array = ""
    for i in range(6):
        formatted_array += "\n"
        for j in range(6):
            formatted_array += f"{C_hom[i, j]:10.3e} "

    print("C_hom =", formatted_array)

    plt.show()
