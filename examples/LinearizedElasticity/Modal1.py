# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Modal1
======

Modal analysis of a wall structure.
"""

# sphinx_gallery_thumbnail_number = -3

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import linalg

from easyfea import terminal, viz, models, ElemType, simulations
from easyfea.geoms import Domain

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    dim = 3

    # outputs
    is_fixed = True
    num_modes = 3

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    contour = Domain((0, 0), (1, 1), 1 / 10)
    thickness = 1 / 10

    if dim == 2:
        mesh = contour.create_mesh_2d([], ElemType.QUAD9, is_organised=True)
    else:
        mesh = contour.create_mesh_extrusion(
            [], [0, 0, -thickness], [2], ElemType.HEXA27, is_organised=True
        )
    nodes_y0 = mesh.get_nodes_where(lambda x, y, z: y == 0)
    nodes_sup_y0 = mesh.get_nodes_where(lambda x, y, z: y > 0)

    viz.pyvista.plot_mesh(mesh).show()

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------
    material = models.elastic.Isotropic(dim, plane_stress=True, thickness=thickness)

    simu = simulations.Elastic(mesh, material)

    simu.set_solver_hyperbolic_algorithm(0.1)

    K, C, M, F = simu.assemble()

    if is_fixed:
        simu.add_dirichlet(nodes_y0, [0] * dim, simu.get_unknowns())
        known, unknown = simu.get_known_and_unknown_dofs(simu.problem_type)
        K_t = K[unknown, :].tocsc()[:, unknown].tocsr()
        M_t = M[unknown, :].tocsc()[:, unknown].tocsr()
        num_rigid = 0

    else:
        K_t, M_t = K, M
        # free-free: 2 translations + 1 rotation in 2D, 3 + 3 in 3D
        num_rigid = 3 if dim == 2 else 6

    # shift below the spectrum, so that K - sigma M = K + |sigma| M stays definite even when K is singular
    sigma = -1e-3 * K_t.diagonal().sum() / M_t.diagonal().sum()
    eigen_values, eigen_vectors = linalg.eigsh(
        K_t, num_rigid + num_modes, M_t, sigma=sigma, which="LM"
    )

    # sort and drop the rigid-body modes
    modes = np.argsort(eigen_values)[num_rigid:]
    eigen_values = eigen_values[modes]
    eigen_vectors = eigen_vectors[:, modes]
    freq_t = np.sqrt(eigen_values) / 2 / np.pi

    # ----------------------------------------------
    # Plot modes
    # ----------------------------------------------
    for n in range(eigen_values.size):
        if is_fixed:
            mode = np.zeros((mesh.num_nodes, dim))
            mode[nodes_sup_y0, :] = np.reshape(eigen_vectors[:, n], (-1, dim))
        else:
            mode = np.reshape(eigen_vectors[:, n], (-1, dim))

        simu._set_dofs_values(simu.problem_type, mode.ravel())
        simu.save_iter()

        sol = np.linalg.norm(mode, axis=1)
        deform_factor = 1 / 5 / np.abs(sol).max()

        plotter = viz.pyvista.plot(simu, alpha=0.5)
        viz.pyvista.plot(
            simu, None, deform_factor, alpha=0.8, color="r", plotter=plotter
        )
        plotter.add_title(f"mode {n + 1}")
        plotter.show()

    ax_modes = viz.matplotlib.init_axes()
    ax_modes.plot(np.arange(eigen_values.size), freq_t, ls="", marker=".")
    ax_modes.set_xlabel("modes")
    ax_modes.set_xticks(np.arange(eigen_values.size))
    ax_modes.set_ylabel("freq [Hz]")
    ax_modes.grid()

    plt.show()
