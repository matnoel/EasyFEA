# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Shell4
======

Thick and thin square plates, simply supported (hard support) under uniform pressure: the Mindlin–Reissner MITC4 plate (``Formulations.MITC4``) against the Navier series of the first-order shear deformation theory, for thickness ratios from 1/10 to 1/1000.

MITC4 carries the transverse shear deformation of thick plates and, thanks to its assumed shear strains, does not lock as the plate gets thin. The discrete-Kirchhoff plate (``Formulations.DKQ``) misses the shear deformation, which is about 5 % of the deflection at t/a = 1/10.
"""

import matplotlib.pyplot as plt
import numpy as np

from EasyFEA import Terminal, Matplotlib, Models, ElemType, Simulations
from EasyFEA.Geoms import Domain


def Navier_FSDT_center_deflection(
    a: float, q: float, D: float, kGt: float, terms: int = 199
) -> float:
    """Center deflection of a simply supported square plate under uniform pressure, Navier series with transverse shear (Mindlin–Reissner)."""
    w = 0.0
    for m in range(1, terms + 1, 2):
        for n in range(1, terms + 1, 2):
            q_mn = 16 * q / (np.pi**2 * m * n)
            alpha2 = (m**2 + n**2) * (np.pi / a) ** 2
            w_mn = q_mn / (D * alpha2**2) + q_mn / (kGt * alpha2)
            w += w_mn * np.sin(m * np.pi / 2) * np.sin(n * np.pi / 2)
    return w


if __name__ == "__main__":
    Terminal.Clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    a = 1.0  # side
    E = 1e7
    v = 0.3
    q = 1.0

    def Solve_plate(N: int, t: float, bending: str) -> float:
        mesh = Domain((0, 0), (a, a), a / N).Mesh_2D(
            [], ElemType.QUAD4, isOrganised=True
        )
        formulation = getattr(Models.Shell.Formulations, bending)
        simu = Simulations.Shell(mesh, Models.Shell.Isotropic(E, v, t, formulation))

        x, y = mesh.coord[:, 0], mesh.coord[:, 1]
        edges_x = np.where((x < 1e-9) | (x > a - 1e-9))[0]
        edges_y = np.where((y < 1e-9) | (y > a - 1e-9))[0]
        # hard simple support: no deflection, no rotation about the edge normal
        simu.add_dirichlet(edges_x, [0, 0], ["z", "rx"])
        simu.add_dirichlet(edges_y, [0, 0], ["z", "ry"])
        simu.add_dirichlet(mesh.nodes, [0, 0, 0], ["x", "y", "rz"])
        simu.add_surfLoad(mesh.nodes, [-q], ["z"])
        simu.Solve()
        return -simu.Result("uz")[mesh.Nodes_Point((a / 2, a / 2))][0]

    # ----------------------------------------------
    # Convergence
    # ----------------------------------------------

    meshes = [2, 4, 8, 16, 32]
    ax = Matplotlib.Init_Axes()
    for ratio in [1 / 10, 1 / 100, 1 / 1000]:
        t = ratio * a
        D = E * t**3 / (12 * (1 - v**2))
        kGt = 5 / 6 * E / (2 * (1 + v)) * t
        reference = Navier_FSDT_center_deflection(a, q, D, kGt)
        for bending, marker in [("MITC4", "o-"), ("DKQ", "s--")]:
            errors = []
            for N in meshes:
                w = Solve_plate(N, t, bending)
                errors.append(abs(w / reference - 1))
                Terminal.MyPrint(
                    f"t/a = {ratio:<6} {bending:>5} {N:>2}x{N:<2}: error = {(w / reference - 1) * 100:+.3f} %"
                )
            ax.loglog(meshes, errors, marker, label=f"{bending}, t/a = {ratio:g}")
    ax.set_xlabel("elements per side")
    ax.set_ylabel("relative error vs. Mindlin–Reissner Navier series")
    ax.legend(fontsize=8)

    plt.show()
