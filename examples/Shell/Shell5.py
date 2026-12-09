# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Shell5
======

Triangular shells: square plates, the Scordelis-Lo roof and Cook's membrane on ``TRI3`` meshes, next to the ``QUAD4`` elements.

On triangles the shell is the Allman (1984) membrane with drilling rotations plus the discrete-Kirchhoff triangle DKT (Batoz, Bathe & Ho, 1980), ``Formulations.DKT``, or for thick shells the Mindlin-Reissner MITC3 (Lee & Bathe, 2004), ``Formulations.MITC3``. References: center deflection of the square plate under uniform pressure (Navier series simply supported, with the transverse shear for the thick plate, :math:`0.00126532 \\, q a^4 / D` clamped, Timoshenko & Woinowsky-Krieger); vertical displacement of the Scordelis-Lo roof at the middle of the free edge, 0.3024; of Cook's membrane at the middle of the loaded edge, 23.91.
"""

import matplotlib.pyplot as plt
import numpy as np

from EasyFEA import Terminal, Matplotlib, Models, ElemType, Simulations
from EasyFEA.Geoms import Domain

Formulations = Models.Shell.Formulations
ELEMTYPES = {"QUAD": ElemType.QUAD4, "TRI": ElemType.TRI3}


def Navier_center_deflection(
    a: float, q: float, D: float, kGt: float = np.inf, terms: int = 199
) -> float:
    """Center deflection of a simply supported square plate under uniform pressure, Navier series; with the transverse shear deflection (Mindlin-Reissner) when kGt is finite."""
    w = 0.0
    for m in range(1, terms + 1, 2):
        for n in range(1, terms + 1, 2):
            sign = np.sin(m * np.pi / 2) * np.sin(n * np.pi / 2)
            alpha2 = (m**2 + n**2) * (np.pi / a) ** 2
            q_mn = 16 * q / (np.pi**2 * m * n)
            w += sign * (q_mn / (D * alpha2**2) + q_mn / (kGt * alpha2))
    return w


def Map_square(N: int, formulation, mapping):
    """Organised N x N mesh of the unit square in the formulation's elements, its nodes moved by `mapping(s, r)`."""
    mesh = Domain((0, 0), (1, 1), 1 / N).Mesh_2D(
        [], ELEMTYPES[formulation.topology], isOrganised=True
    )
    s, r = mesh.coord[:, 0].copy(), mesh.coord[:, 1].copy()
    mesh.coord = mapping(s, r)
    return mesh, s, r


def Plot_convergence(ax, meshes, values, label):
    ax.plot(meshes, values, "o-", label=label)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("elements per side")


if __name__ == "__main__":
    Terminal.Clear()

    # ----------------------------------------------
    # Square plates
    # ----------------------------------------------

    a, t, E, v, q = 1.0, 0.001, 210e9, 0.3, 1e3
    D = E * t**3 / (12 * (1 - v**2))
    references = {
        "simply supported": Navier_center_deflection(a, q, D),
        "clamped": 0.00126532 * q * a**4 / D,
    }

    def Solve_plate(N: int, formulation, support: str, thickness: float = t) -> float:
        mesh, s, r = Map_square(
            N, formulation, lambda s, r: np.column_stack([a * s, a * r, 0 * s])
        )
        shell = Models.Shell.Isotropic(E, v, thickness, formulation)
        simu = Simulations.Shell(mesh, shell)
        sides_s = np.where((s < 1e-9) | (s > 1 - 1e-9))[0]
        sides_r = np.where((r < 1e-9) | (r > 1 - 1e-9))[0]
        if support == "clamped":
            edges = np.union1d(sides_s, sides_r)
            simu.add_dirichlet(edges, [0] * 6, simu.Get_unknowns())
        else:
            # hard simple support: no deflection, no rotation about the edge's normal
            simu.add_dirichlet(sides_s, [0, 0], ["z", "rx"])
            simu.add_dirichlet(sides_r, [0, 0], ["z", "ry"])
        # a flat plate in bending: the in-plane dofs are not loaded
        simu.add_dirichlet(mesh.nodes, [0, 0, 0], ["x", "y", "rz"])
        simu.add_surfLoad(mesh.nodes, [-q], ["z"])
        simu.Solve()
        center = mesh.Nodes_Point((a / 2, a / 2))
        return -simu.Result("uz")[center][0]

    meshes = [4, 8, 16, 32]
    ax = Matplotlib.Init_Axes()
    for support, reference in references.items():
        for label, formulation in [
            ("DKQ", Formulations.DKQ),
            ("DKT", Formulations.DKT),
        ]:
            values = [Solve_plate(N, formulation, support) / reference for N in meshes]
            Terminal.MyPrint(
                f"plate {support:>16} {label:>5}: "
                + "  ".join(f"{(value - 1) * 100:+.3f} %" for value in values)
            )
            Plot_convergence(ax, meshes, values, f"{label}, {support}")
    ax.axhline(1.0, color="k", ls="--", label="Kirchhoff")
    ax.set_ylabel("w / w_ref, square plate, t/a = 1/1000")
    ax.legend()

    # thick plate, t/a = 1/10: the shear deflection that DKQ and DKT miss
    thick = 0.1 * a
    D_thick = E * thick**3 / (12 * (1 - v**2))
    kGt = 5 / 6 * E / (2 * (1 + v)) * thick
    reference = Navier_center_deflection(a, q, D_thick, kGt)
    ax = Matplotlib.Init_Axes()
    for label, formulation in [
        ("MITC4", Formulations.MITC4),
        ("MITC3", Formulations.MITC3),
        ("DKT", Formulations.DKT),
    ]:
        values = [
            Solve_plate(N, formulation, "simply supported", thick) / reference
            for N in meshes
        ]
        Terminal.MyPrint(
            f"thick plate {label:>10}: "
            + "  ".join(f"{(value - 1) * 100:+.3f} %" for value in values)
        )
        Plot_convergence(ax, meshes, values, label)
    ax.axhline(1.0, color="k", ls="--", label="Mindlin-Reissner")
    ax.set_ylabel("w / w_ref, simply supported square plate, t/a = 1/10")
    ax.legend()

    # ----------------------------------------------
    # Scordelis-Lo roof
    # ----------------------------------------------

    L, R, angle = 50.0, 25.0, np.deg2rad(40)

    def Solve_roof(N: int, formulation) -> float:
        mesh, s, r = Map_square(
            N,
            formulation,
            lambda s, r: np.column_stack(
                [s * L / 2, R * np.sin(r * angle), R * np.cos(r * angle)]
            ),
        )
        simu = Simulations.Shell(
            mesh, Models.Shell.Isotropic(4.32e8, 0.0, 0.25, formulation)
        )
        # quarter of the roof: symmetry at s = 0 and r = 0, rigid diaphragm at s = 1
        simu.add_dirichlet(np.where(np.abs(s) < 1e-9)[0], [0, 0, 0], ["x", "ry", "rz"])
        simu.add_dirichlet(np.where(np.abs(r) < 1e-9)[0], [0, 0, 0], ["y", "rx", "rz"])
        simu.add_dirichlet(np.where(np.abs(s - 1) < 1e-9)[0], [0, 0], ["y", "z"])
        simu.add_surfLoad(mesh.nodes, [-90.0], ["z"])
        simu.Solve()
        point = np.where((np.abs(s) < 1e-9) & (np.abs(r - 1) < 1e-9))[0]
        return -simu.Result("uz")[point][0]

    ax = Matplotlib.Init_Axes()
    for label, formulation in [
        ("DKQ (QUAD4)", Formulations.DKQ),
        ("DKT (TRI3)", Formulations.DKT),
        ("MITC3 (TRI3)", Formulations.MITC3),
    ]:
        values = [Solve_roof(N, formulation) / 0.3024 for N in meshes]
        Terminal.MyPrint(
            f"Scordelis-Lo {label:>12}: "
            + "  ".join(f"{(value - 1) * 100:+.2f} %" for value in values)
        )
        Plot_convergence(ax, meshes, values, label)
    ax.axhline(1.0, color="k", ls="--", label="reference 0.3024")
    ax.set_ylabel("w / w_ref, Scordelis-Lo roof")
    ax.legend()

    # ----------------------------------------------
    # Cook's membrane
    # ----------------------------------------------

    def Solve_cook(N: int, formulation) -> float:
        mesh, s, r = Map_square(
            N,
            formulation,
            lambda s, r: np.column_stack(
                [48 * s, (1 - r) * 44 * s + r * (44 + 16 * s), 0 * s]
            ),
        )
        simu = Simulations.Shell(
            mesh, Models.Shell.Isotropic(1.0, 1 / 3, 1.0, formulation)
        )
        # in-plane problem: the bending dofs are not loaded
        simu.add_dirichlet(mesh.nodes, [0, 0, 0], ["z", "rx", "ry"])
        simu.add_dirichlet(np.where(s < 1e-9)[0], [0, 0], ["x", "y"])
        simu.add_lineLoad(np.where(np.abs(s - 1) < 1e-9)[0], [1 / 16], ["y"])
        simu.Solve()
        point = np.where((np.abs(s - 1) < 1e-9) & (np.abs(r - 0.5) < 1e-9))[0]
        return simu.Result("uy")[point][0]

    meshes = [2, 4, 8, 16, 32]
    ax = Matplotlib.Init_Axes()
    for label, formulation in [
        ("ITW (QUAD4)", Formulations.DKQ),
        ("Allman (TRI3)", Formulations.DKT),
    ]:
        values = [Solve_cook(N, formulation) for N in meshes]
        Terminal.MyPrint(
            f"Cook {label:>14}: " + "  ".join(f"{value:.3f}" for value in values)
        )
        Plot_convergence(ax, meshes, values, label)
    ax.axhline(23.91, color="k", ls="--", label="reference 23.91")
    ax.set_ylabel("vertical displacement at (48, 52)")
    ax.legend()

    plt.show()
