# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Shell1
======

Square plate under uniform pressure, simply supported (Navier series) and clamped (Timoshenko & Woinowsky-Krieger), with mesh refinement.
"""

import matplotlib.pyplot as plt
import numpy as np

from EasyFEA import Terminal, Matplotlib, Models, ElemType, Simulations
from EasyFEA.Geoms import Domain


def Navier_center_deflection(a: float, q: float, D: float, terms: int = 99) -> float:
    """Center deflection of a simply supported square plate under uniform pressure, Navier series."""
    w = 0.0
    for m in range(1, terms + 1, 2):
        for n in range(1, terms + 1, 2):
            sign = np.sin(m * np.pi / 2) * np.sin(n * np.pi / 2)
            w += sign / (m * n * (m**2 + n**2) ** 2)
    return 16 * q * a**4 / (np.pi**6 * D) * w


if __name__ == "__main__":
    Terminal.Clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    a = 1.0  # side [m]
    t = 0.01  # thickness [m]
    E = 210e9
    v = 0.3
    q = 1e3  # pressure [Pa]

    D = E * t**3 / (12 * (1 - v**2))
    references = {
        "simply supported": Navier_center_deflection(a, q, D),
        "clamped": 0.00126532
        * q
        * a**4
        / D,  # Timoshenko & Woinowsky-Krieger, table 35
    }

    shell = Models.Shell.Isotropic(E, v, t, Models.Shell.Formulations.DKQ)

    def Solve_plate(N: int, support: str) -> Simulations.Shell:
        mesh = Domain((0, 0), (a, a), a / N).Mesh_2D(
            [], ElemType.QUAD4, isOrganised=True
        )
        simu = Simulations.Shell(mesh, shell)

        edges = mesh.Nodes_Conditions(
            lambda x, y, z: (x < 1e-9) | (x > a - 1e-9) | (y < 1e-9) | (y > a - 1e-9)
        )
        if support == "clamped":
            simu.add_dirichlet(edges, [0] * 6, simu.Get_unknowns())
        else:
            simu.add_dirichlet(edges, [0], ["z"])
        # a flat plate in bending: the in-plane dofs are not loaded
        simu.add_dirichlet(mesh.nodes, [0, 0, 0], ["x", "y", "rz"])
        simu.add_surfLoad(mesh.nodes, [-q], ["z"])
        simu.Solve()
        return simu

    # ----------------------------------------------
    # Convergence
    # ----------------------------------------------

    meshes = [2, 4, 8, 16, 32]
    ax = Matplotlib.Init_Axes()
    for support, reference in references.items():
        errors = []
        for N in meshes:
            simu = Solve_plate(N, support)
            center = simu.mesh.Nodes_Point((a / 2, a / 2))
            w = -simu.Result("uz")[center][0]
            errors.append(abs(w - reference) / reference)
            Terminal.MyPrint(
                f"{support:>16} {N:>2}x{N:<2}: w = {w:.6e} m, error = {(w / reference - 1) * 100:+.3f} %"
            )
        ax.loglog(meshes, errors, "o-", label=support)
    ax.loglog(meshes, 1 / np.array(meshes) ** 2, "k--", label="$O(h^2)$")
    ax.set_xlabel("elements per side")
    ax.set_ylabel("relative error of the center deflection")
    ax.legend()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    simu = Solve_plate(16, "simply supported")
    Matplotlib.Plot(simu, "uz", nColors=20)

    print(simu)

    plt.show()
