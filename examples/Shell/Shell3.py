# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Shell3
======

Cook's membrane: an in-plane tapered panel, clamped on one side and sheared on the other, as in Ibrahimbegović, Taylor & Wilson (1990, table III). The drilling rotations of the shell membrane make it converge much faster than the bilinear ``QUAD4`` of :py:class:`~EasyFEA.Simulations.Elastic`: 2 % error with 4 × 4 elements instead of 23 %. Reference vertical displacement at the middle of the loaded edge: 23.91.
"""

import matplotlib.pyplot as plt
import numpy as np

from EasyFEA import Terminal, Matplotlib, Models, ElemType, Simulations
from EasyFEA.Geoms import Domain

if __name__ == "__main__":
    Terminal.Clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    E, v, t = 1.0, 1 / 3, 1.0
    F = 1.0  # total shear on the right edge, of length 16
    reference = 23.91

    def Mesh_cook(N: int):
        """N x N organised mesh of the panel (0, 0), (48, 44), (48, 60), (0, 44)."""
        mesh = Domain((0, 0), (1, 1), 1 / N).Mesh_2D(
            [], ElemType.QUAD4, isOrganised=True
        )
        s, r = mesh.coord[:, 0], mesh.coord[:, 1]
        mesh.coord = np.column_stack(
            [48 * s, (1 - r) * 44 * s + r * (44 + 16 * s), 0 * s]
        )
        return mesh, s, r

    def Solve_cook(N: int, shell: bool) -> float:
        mesh, s, r = Mesh_cook(N)
        left = np.where(np.abs(s) < 1e-9)[0]
        right = np.where(np.abs(s - 1) < 1e-9)[0]
        if shell:
            simu = Simulations.Shell(mesh, Models.Shell.Isotropic(E, v, t))
            # in-plane problem: the bending dofs are not loaded
            simu.add_dirichlet(mesh.nodes, [0, 0, 0], ["z", "rx", "ry"])
        else:
            material = Models.Elastic.Isotropic(2, E, v, planeStress=True, thickness=t)
            simu = Simulations.Elastic(mesh, material)
        simu.add_dirichlet(left, [0, 0], ["x", "y"])
        simu.add_lineLoad(right, [F / 16], ["y"])
        simu.Solve()
        point = np.where((np.abs(s - 1) < 1e-9) & (np.abs(r - 0.5) < 1e-9))[0]
        return simu.Result("uy")[point][0], simu

    # ----------------------------------------------
    # Convergence
    # ----------------------------------------------

    meshes = [2, 4, 8, 16, 32]
    ax = Matplotlib.Init_Axes()
    for shell, label in [
        (True, "Shell, ITW membrane (Allman drilling)"),
        (False, "Elastic QUAD4"),
    ]:
        values = [Solve_cook(N, shell)[0] for N in meshes]
        for N, value in zip(meshes, values):
            Terminal.MyPrint(
                f"{label:>44} {N:>2}x{N:<2}: uy = {value:.4f}, error = {(value / reference - 1) * 100:+.2f} %"
            )
        ax.plot(meshes, values, "o-", label=label)
    ax.axhline(reference, color="k", ls="--", label=f"reference {reference}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("elements per side")
    ax.set_ylabel("vertical displacement at (48, 52)")
    ax.legend()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    _, simu = Solve_cook(16, True)
    Matplotlib.Plot(simu, "uy", nColors=20)

    print(simu)

    plt.show()
