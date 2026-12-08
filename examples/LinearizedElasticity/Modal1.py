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
    isFixed = True
    num_modes = 3

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    contour = Domain((0, 0), (1, 1), 1 / 10)
    thickness = 1 / 10

    if dim == 2:
        mesh = contour.mesh_2d([], ElemType.QUAD9, is_organised=True)
    else:
        mesh = contour.mesh_extrude(
            [], [0, 0, -thickness], [2], ElemType.HEXA27, is_organised=True
        )
    nodesY0 = mesh.nodes_conditions(lambda x, y, z: y == 0)
    nodesSupY0 = mesh.nodes_conditions(lambda x, y, z: y > 0)

    viz.pyvista.plot_mesh(mesh).show()

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------
    material = models.elastic.Isotropic(dim, plane_stress=True, thickness=thickness)

    simu = simulations.Elastic(mesh, material)

    simu.solver_set_hyperbolic_algorithm(0.1)

    K, C, M, F = simu.assembly()

    if isFixed:
        simu.add_dirichlet(nodesY0, [0] * dim, simu.get_unknowns())
        known, unknown = simu.bc_dofs_known_unknown(simu.problem_type)
        K_t = K[unknown, :].tocsc()[:, unknown].tocsr()
        M_t = M[unknown, :].tocsc()[:, unknown].tocsr()
        nRigid = 0

    else:
        K_t, M_t = K, M
        # free-free: 2 translations + 1 rotation in 2D, 3 + 3 in 3D
        nRigid = 3 if dim == 2 else 6

    # shift below the spectrum, so that K - sigma M = K + |sigma| M stays definite even when K is singular
    sigma = -1e-3 * K_t.diagonal().sum() / M_t.diagonal().sum()
    eigenValues, eigenVectors = linalg.eigsh(
        K_t, nRigid + num_modes, M_t, sigma=sigma, which="LM"
    )

    # sort and drop the rigid-body modes
    modes = np.argsort(eigenValues)[nRigid:]
    eigenValues = eigenValues[modes]
    eigenVectors = eigenVectors[:, modes]
    freq_t = np.sqrt(eigenValues) / 2 / np.pi

    # ----------------------------------------------
    # Plot modes
    # ----------------------------------------------
    for n in range(eigenValues.size):
        if isFixed:
            mode = np.zeros((mesh.num_nodes, dim))
            mode[nodesSupY0, :] = np.reshape(eigenVectors[:, n], (-1, dim))
        else:
            mode = np.reshape(eigenVectors[:, n], (-1, dim))

        simu._set_dofs_values(simu.problem_type, mode.ravel())
        simu.save_iter()

        sol = np.linalg.norm(mode, axis=1)
        deformFactor = 1 / 5 / np.abs(sol).max()

        plotter = viz.pyvista.plot(simu, alpha=0.5)
        viz.pyvista.plot(
            simu, None, deformFactor, alpha=0.8, color="r", plotter=plotter
        )
        plotter.add_title(f"mode {n + 1}")
        plotter.show()

    axModes = viz.matplotlib.init_axes()
    axModes.plot(np.arange(eigenValues.size), freq_t, ls="", marker=".")
    axModes.set_xlabel("modes")
    axModes.set_xticks(np.arange(eigenValues.size))
    axModes.set_ylabel("freq [Hz]")
    axModes.grid()

    plt.show()
