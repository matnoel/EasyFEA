# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Contact3
========

Frictionless contact between a thin elastic arch strip and a rigid blocki.
"""

from easyfea import terminal, paths, models, ElemType, viz
from easyfea.geoms import Point, Domain, Points

from _utils import RigidContact

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    dim = 3  # 2 or 3
    result = "Svm"

    e = 10
    L = 3 * e
    t = 1  # strip thickness
    h = 10  # strip height
    r = 3  # fillet radius
    thickness = e / 2  # out-of-plane extent (3D)
    mesh_size = t / 5 if dim == 2 else t

    N = 10  # load steps
    delta = 2 * t
    penalty = 1e6  # contact stiffness

    folder = paths.get_results_dir()

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    # body
    # ----
    p1 = Point(-L / 2 - e)
    p2 = Point(-L / 2, r=r)
    p3 = Point(-e / 2, h - t, r=r)
    p4 = Point(e / 2, h - t, r=r)
    p5 = Point(L / 2, r=r)
    p6 = Point(L / 2 + e)

    lower = Points([p1, p2, p3, p4, p5, p6])
    upper = lower.copy()
    upper.translate(dy=t)
    contour = Points(list(lower.points) + list(upper.points[::-1]), mesh_size)

    if dim == 2:
        mesh = contour.create_mesh_2d([], ElemType.TRI3)
    else:
        nz = max(1, round(thickness / mesh_size))
        mesh = contour.create_mesh_extrusion(
            [], [0, 0, thickness], [nz], ElemType.TETRA4
        )

    # block
    # -----
    domain = Domain((-L / 2 - 2 * e, -5 * t), (L / 2 + 2 * e, 0))

    if dim == 2:
        block = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    else:
        block = domain.create_mesh_extrusion(
            [], [0, 0, thickness * 2], [1], ElemType.HEXA8, is_organised=True
        )
        block.translate(dz=-block.center[2] / 2)

    nodes_top = mesh.get_nodes_where(lambda x, y, z: y == h)
    nodes_contact = block.get_nodes_where(lambda x, y, z: y == 0)
    block.set_tag(nodes_contact, "contact")

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------
    material = models.elastic.Isotropic(
        dim, E=210000, v=0.3, plane_stress=True, thickness=thickness
    )
    simu = RigidContact(mesh, material, penalty)
    simu._contactMesh = block

    print(f"Penalty contact solve in {dim}D (Newton per step):")
    for i in range(N):
        # udpate load
        dep = [0.0] * simu.dim
        dep[1] = -(i + 1) / N * delta
        # solve contact
        simu.reset_bc()
        simu.add_dirichlet(nodes_top, dep, simu.get_unknowns())
        simu.solve()
        simu.save_iter()

    print(simu)

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    def plot_iter(plotter, n):
        simu.set_iter(n)
        viz.pyvista.plot(
            simu,
            result,
            1,
            color="k",
            num_colors=21,
            show_grid=True,
            plotter=plotter,
        )
        viz.pyvista.plot(block, color="gray", alpha=0.4, plotter=plotter)
        viz.pyvista.plot_elements(
            block, color="k", dim_elem=1, linewidth=2, plotter=plotter
        )

    viz.pyvista.create_movie_func(plot_iter, N, folder=folder, filename="contact.gif")

    plotter = viz.pyvista._get_plotter()
    result = "uy"
    plot_iter(plotter, -1)
    plotter.show()
