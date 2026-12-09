# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Elas6
=====

A bi-fixed beam undergoing bending deformation.
"""

import matplotlib.pyplot as plt
import numpy as np

from easyfea import terminal, viz, models, Mesher, ElemType, simulations
from easyfea.geoms import Point, Points, Line

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # geom
    L = 500  # mm
    hx = 13
    hy = 20
    e = 2

    # model
    E = 210000  # MPa (Young's modulus)
    v = 0.3  # Poisson's ratio
    coef = 1

    # load
    load = 800  # N

    # ----------------------------------------------
    # Section
    # ----------------------------------------------

    elem_type = ElemType.TETRA4

    def do_sym(p: Point, n: np.ndarray) -> Point:
        pc = p.copy()
        pc.mirror(n=n)
        return pc

    p1 = Point(-hx / 2, -hy / 2)
    p2 = Point(hx / 2, -hy / 2)
    p3 = Point(hx / 2, -hy / 2 + e)
    p4 = Point(e / 2, -hy / 2 + e, r=e)
    p5 = do_sym(p4, (0, 1))
    p6 = do_sym(p3, (0, 1))
    p7 = do_sym(p2, (0, 1))
    p8 = do_sym(p1, (0, 1))
    p9 = do_sym(p6, (1, 0))
    p10 = do_sym(p5, (1, 0))
    p11 = do_sym(p4, (1, 0))
    p12 = do_sym(p3, (1, 0))
    section = Points([p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12], e / 1)
    mesh_section = section.create_mesh_2d()

    viz.matplotlib.plot_geoms(section.get_contour())

    section.rotate(-90, direction=(0, 1))

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    mesh1 = section.create_mesh_extrusion([], [L / 2, 0, 0], [50], elem_type)
    mesh2 = mesh1.copy()
    mesh2.translate(-L / 2)
    mesh = mesh1.merge([mesh1, mesh2])

    nodes_fixed = mesh.get_nodes_where(lambda x, y, z: (x == -L / 2) | (x == L / 2))
    nodes_load = mesh.get_nodes_line(Line(p7, p8))

    # ----------------------------------------------
    # Beam simulation
    # ----------------------------------------------

    beam = models.beam.Isotropic(
        2, Line(Point(-L / 2), Point(L / 2), L / 10), mesh_section, E, v
    )

    list_beam = [beam]
    mesh_beam = Mesher().create_mesh_beams(list_beam, ElemType.SEG3)

    simu_beam = simulations.Beam(mesh_beam, list_beam)

    simu_beam.add_dirichlet(
        mesh_beam.get_nodes_where(lambda x, y, z: (x == -L / 2) | (x == L / 2)),
        [0] * simu_beam.get_num_dofs_per_node(),
        simu_beam.get_unknowns(),
    )
    simu_beam.add_neumann(
        mesh_beam.get_nodes_where(lambda x, y, z: x == 0), [-load], ["y"]
    )
    simu_beam.solve()

    viz.matplotlib.plot(simu_beam, "uy")

    u_an = load * L**3 / (192 * E * beam.Iz)

    uy_1d = np.abs(simu_beam.get_result("uy").min())

    print(f"err beam model : {np.abs(u_an - uy_1d) / u_an * 100:.2f} %")

    # ----------------------------------------------
    # Elastic simulation
    # ----------------------------------------------

    material = models.elastic.Isotropic(3, E, v)
    simu = simulations.Elastic(mesh, material)

    simu.add_dirichlet(nodes_fixed, [0] * 3, simu.get_unknowns())
    simu.add_line_load(nodes_load, [-load / hx], ["y"])
    sol = simu.solve()

    uy_3d = np.abs(simu.get_result("uy").min())

    print(f"err 3d model : {np.abs(u_an - uy_3d) / u_an * 100:.2f} %")

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    plotter = viz.pyvista._get_plotter(shape=(2, 1))
    viz.pyvista.plot(
        simu,
        "ux",
        coef=1 / coef,
        num_colors=20,
        plot_mesh=True,
        plotter=plotter,
        vertical_colorbar=False,
    )
    viz.pyvista.plot_boundary_conditions(simu, plotter=plotter)
    plotter.subplot(1, 0)
    viz.pyvista.plot(
        simu,
        "uy",
        coef=1 / coef,
        num_colors=20,
        plotter=plotter,
        vertical_colorbar=False,
    )
    plotter.show()

    plt.show()
