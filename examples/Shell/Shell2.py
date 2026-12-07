# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Shell2
======

Scordelis-Lo roof (MacNeal & Harder, 1985): a cylindrical shell under its own weight, supported by rigid diaphragms at both ends. The reference vertical displacement at the middle of the free edge is 0.3024.

One quarter is meshed, the symmetry planes carry the symmetry conditions.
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

    R = 25.0  # radius
    L = 50.0  # length
    angle = np.deg2rad(40)  # half opening angle
    t = 0.25  # thickness
    E = 4.32e8
    v = 0.0
    q = 90.0  # weight per unit area
    reference = 0.3024

    shell = Models.Shell.Isotropic(E, v, t, Models.Shell.Formulations.DKQ)

    def Solve_roof(N: int) -> Simulations.Shell:
        # organised N x N mesh of the unit square, mapped onto the quarter cylinder:
        # s along the axis from mid-span (s=0) to the diaphragm (s=1),
        # r around the section from the crown (r=0) to the free edge (r=1)
        mesh = Domain((0, 0), (1, 1), 1 / N).Mesh_2D(
            [], ElemType.QUAD4, isOrganised=True
        )
        s, r = mesh.coord[:, 0], mesh.coord[:, 1]
        mesh.coord = np.column_stack(
            [s * L / 2, R * np.sin(r * angle), R * np.cos(r * angle)]
        )

        simu = Simulations.Shell(mesh, shell)

        midSpan = np.where(np.abs(s) < 1e-9)[0]
        crown = np.where(np.abs(r) < 1e-9)[0]
        diaphragm = np.where(np.abs(s - 1) < 1e-9)[0]
        simu.add_dirichlet(midSpan, [0, 0, 0], ["x", "ry", "rz"])
        simu.add_dirichlet(crown, [0, 0, 0], ["y", "rx", "rz"])
        simu.add_dirichlet(diaphragm, [0, 0], ["y", "z"])
        simu.add_surfLoad(mesh.nodes, [-q], ["z"])
        simu.Solve()

        point = np.where((np.abs(s) < 1e-9) & (np.abs(r - 1) < 1e-9))[0]
        return simu, -simu.Result("uz")[point][0]

    # ----------------------------------------------
    # Convergence
    # ----------------------------------------------

    meshes = [2, 4, 8, 16, 24]
    values = []
    for N in meshes:
        simu, w = Solve_roof(N)
        values.append(w)
        Terminal.MyPrint(
            f"{N:>2}x{N:<2}: w = {w:.5f}, error = {(w / reference - 1) * 100:+.2f} %"
        )

    ax = Matplotlib.Init_Axes()
    ax.plot(meshes, np.array(values) / reference, "o-", label="Shell (DKQ + ITW)")
    ax.axhline(1.0, color="k", ls="--", label="reference 0.3024")
    ax.set_xlabel("elements per side (quarter model)")
    ax.set_ylabel("normalized displacement")
    ax.legend()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    simu, _ = Solve_roof(16)
    Matplotlib.Plot(simu, "uz", deformFactor=10, nColors=20)

    print(simu)

    plt.show()
