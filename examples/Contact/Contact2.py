# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Contact2
========

Frictionless contact between a deformable block and a rigid indenter.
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

    R = 10  # block size
    thickness = R / 3  # out-of-plane extent (3D)
    mesh_size = R / 20 if dim == 2 else R / 8

    N = 10  # load steps
    delta = 0.1
    penalty = 1e7  # contact stiffness (larger -> less penetration)

    folder = paths.get_results_dir()

    # ----------------------------------------------
    # Body
    # ----------------------------------------------
    body = Domain(
        (-R / 2, 0),
        (R / 2, R),
        mesh_size,
    )
    if dim == 2:
        mesh = body.create_mesh_2d(
            [],
            ElemType.QUAD4,
            is_organised=True,
        )
    else:
        nz = max(1, round(thickness / mesh_size))
        mesh = body.create_mesh_extrusion(
            [],
            [0, 0, thickness],
            [nz],
            ElemType.HEXA8,
            is_organised=True,
        )
    nodes_y0 = mesh.get_nodes_where(lambda x, y, z: y == 0)

    # ----------------------------------------------
    # Indenter
    # ----------------------------------------------
    r = R / 3
    contour = Points(
        [
            Point(-R / 2, R, r=r),
            Point(R / 2, R, r=r),
            Point(R / 2, 2 * R),
            Point(-R / 2, 2 * R),
        ]
    )
    if dim == 2:
        indenter = contour.create_mesh_2d([], ElemType.TRI3)
    else:
        indenter = contour.create_mesh_extrusion(
            [], [0, 0, thickness], [nz], ElemType.TETRA4
        )
    # lower (contact) surface of the punch: below the end of the fillets
    nodes_contact = indenter.get_nodes_where(lambda x, y, z: y <= R + r + 1e-6)

    indenter.set_tag(nodes_contact, "contact")

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------
    material = models.elastic.Isotropic(
        dim, E=210000, v=0.3, plane_stress=True, thickness=thickness
    )
    simu = RigidContact(mesh, material, penalty)

    list_indenter = [indenter]
    print(f"Penalty contact solve in {dim}D (Newton per step):")
    for i in range(N):
        # update indenter
        indenter = list_indenter[0].copy()
        indenter.translate(dy=-(i + 1) / N * delta)  # lower the rigid indenter
        list_indenter.append(indenter)
        simu._contactMesh = indenter
        # solve contact
        simu.reset_bc()
        simu.add_dirichlet(nodes_y0, [0] * dim, simu.get_unknowns())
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
        viz.pyvista.plot(list_indenter[n], color="gray", alpha=0.4, plotter=plotter)
        viz.pyvista.plot_elements(
            list_indenter[n], color="k", dim_elem=1, linewidth=2, plotter=plotter
        )
        viz.pyvista._set_camera_position(plotter, mesh.in_dim)

    viz.pyvista.create_movie_func(plot_iter, N, folder=folder, filename=f"{result}.gif")

    plotter = viz.pyvista._get_plotter()
    result = "uy"
    plot_iter(plotter, -1)
    plotter.show()
