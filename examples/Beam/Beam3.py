# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Beam3
=====

A bi-fixed beam undergoing bending deformation.
"""

import matplotlib.pyplot as plt
import numpy as np

from easyfea import terminal, viz, models, Mesher, ElemType, simulations
from easyfea.geoms import Line, Point, Points

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # geom
    L = 120
    h = 20
    b = 13
    e = 2

    # model
    E = 210000
    v = 0.3
    beam_dim = 2  # must be >= 2

    # load
    F = -800

    # ----------------------------------------------
    # Section
    # ----------------------------------------------

    def do_sym(p: Point, n: np.ndarray) -> Point:
        pc = p.copy()
        pc.mirror(n=n)
        return pc

    p1 = Point(-b / 2, -h / 2)
    p2 = Point(b / 2, -h / 2)
    p3 = Point(b / 2, -h / 2 + e)
    p4 = Point(e / 2, -h / 2 + e, r=e)
    p5 = do_sym(p4, (0, 1))
    p6 = do_sym(p3, (0, 1))
    p7 = do_sym(p2, (0, 1))
    p8 = do_sym(p1, (0, 1))
    p9 = do_sym(p6, (1, 0))
    p10 = do_sym(p5, (1, 0))
    p11 = do_sym(p4, (1, 0))
    p12 = do_sym(p3, (1, 0))
    contour = Points([p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12], e / 3)
    section = Mesher().create_mesh_2d(contour, elem_type=ElemType.TRI3)

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    p1 = Point()
    p_load = Point(x=L * 0.75)
    p2 = Point(x=L)
    line = Line(p1, p2, L / 9)
    beam = models.beam.Isotropic(beam_dim, line, section, E, v)

    list_beam = [beam]
    mesh = Mesher().create_mesh_beams(list_beam, additional_points=[p_load])

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    # Create the beam simulation
    simu = simulations.Beam(mesh, list_beam)
    dof_n = simu.get_num_dofs_per_node()

    # Apply boundary conditions
    simu.add_dirichlet(mesh.get_nodes_point(p1), [0] * dof_n, simu.get_unknowns())
    simu.add_dirichlet(mesh.get_nodes_point(p2), [0] * dof_n, simu.get_unknowns())
    simu.add_neumann(mesh.get_nodes_point(p_load), [F], ["y"])

    # Solve the beam problem and get displacement results
    sol = simu.solve()
    simu.save_iter()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    viz.matplotlib.plot_mesh(simu, L / 20 / sol.min())
    ax = viz.matplotlib.plot_mesh(section)
    ax.set_title("Section")
    viz.matplotlib.plot_boundary_conditions(simu)
    viz.matplotlib.plot(simu, "uy", L / 20 / sol.min())

    # ------------------------
    # uy
    # ------------------------

    # beam properties
    Iz = beam.Iz
    G = beam.mu
    A = section.area

    # general reactions and fixed-end moment (valid for arbitrary p_load.x)
    a = p_load.x
    b = L - a
    Ra = -F * b**2 * (3 * a + b) / L**3  # upward reaction at x=0
    Rb = -F * a**2 * (a + 3 * b) / L**3  # upward reaction at x=L
    Ma = F * a * b**2 / L**2  # fixed-end moment at x=0

    x = np.linspace(0, L, 100)
    x_n = mesh.coord[:, 0]
    x_e = x_n[mesh.connect].mean(1)  # element centroid x-coords

    def uy_x(x):
        x = np.asarray(x)
        macaulay = np.where(x > a, (x - a) ** 3 / 6, 0.0)
        return (Ma / 2 * x**2 + Ra / 6 * x**3 + F * macaulay) / (E * Iz)

    uy = simu.get_result("uy")
    err_uy = np.abs(uy_x(x_n) - uy).max() / np.abs(uy_x(a))
    terminal.print_color(f"\nerr uy: {err_uy * 100:.2e}%")

    ax_uy = viz.matplotlib.init_axes()
    ax_uy.plot(x, uy_x(x), label="Analytical", c="blue")
    ax_uy.scatter(x_n, uy, label="FE", c="red", marker="x", zorder=2)
    ax_uy.set_title("$u_y(x)$")
    ax_uy.legend()

    # ------------------------
    # Mz
    # ------------------------

    def mz_x(x):
        x = np.asarray(x)
        Ma_plus_Ra_x = Ma + Ra * x
        return np.where(x <= a, Ma_plus_Ra_x, Ma_plus_Ra_x + F * (x - a))

    Mz = simu.get_result("Mz", at_nodes=False)
    err_mz = np.abs(mz_x(x_e) - Mz).max() / np.abs(mz_x(x_e)).max()
    terminal.print_color(f"\nerr Mz : {err_mz * 100:.2e} %")

    ax_mz = viz.matplotlib.init_axes()
    ax_mz.plot(x, mz_x(x), label="Analytical", c="blue")
    ax_mz.scatter(x_e, Mz, label="FE", c="red", marker="x", zorder=2)
    ax_mz.set_title("$M_z(x)$")
    ax_mz.legend()

    # ------------------------
    # Ty
    # ------------------------

    def ty_x(x):
        x = np.asarray(x)
        return np.where(x < a, -Ra, Rb)

    Ty = simu.get_result("Ty", at_nodes=False)
    err_ty = np.abs(ty_x(x_e) - Ty).max() / max(Ra, Rb)
    terminal.print_color(f"\nerr Ty : {err_ty * 100:.2e} %")

    ax_ty = viz.matplotlib.init_axes()
    ax_ty.step(x, ty_x(x), label="Analytical", c="blue", where="mid")
    ax_ty.scatter(x_e, Ty, label="FE", c="red", marker="x", zorder=2)
    ax_ty.set_title("$T_y(x)$")
    ax_ty.legend()

    print(simu)

    plt.show()
