# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Elas8
=====

A cantilever cylinder undergoing torsion, loaded either by a surface traction.
"""

# sphinx_gallery_thumbnail_number = 2

import numpy as np

from easyfea import terminal, ElemType, models, simulations, viz
from easyfea.geoms import Circle

if __name__ == "__main__":
    terminal.clear()

    # --------------------------------------------
    # Mesh
    # --------------------------------------------

    L = 100  # mm
    D = 30

    circle = Circle((0, 0), D, n=(1, 0, 0))
    circle.mesh_size = circle.length / 20

    mesh = circle.create_mesh_extrusion(
        [], [L, 0, 0], [L // circle.mesh_size], ElemType.PRISM6
    )

    viz.pyvista.plot_mesh(mesh).show()

    # --------------------------------------------
    # Simu
    # --------------------------------------------

    model = models.elastic.Isotropic(3, E=210000, v=0.3)
    simu = simulations.Elastic(mesh, model)

    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    simu.add_dirichlet(nodes_x0, [0] * 3, ["x", "y", "z"])

    nodes_xl = mesh.get_nodes_where(lambda x, y, z: x == L)
    y_c, z_c = 0, 0
    T = 10  # N.mm
    J = np.pi * D**4 / 32  # polar second moment of area
    p = T / J  # so that the traction t = p * r integrates to a moment M_x = c
    simu.add_surface_load(
        nodes_xl,
        [
            lambda x, y, z: -p * (z - z_c),
            lambda x, y, z: p * (y - y_c),
        ],
        ["y", "z"],
    )

    u = simu.solve()

    # --------------------------------------------
    # Results
    # --------------------------------------------
    # Saint-Venant torsion of a circular shaft: phi = T * L / (G * J)
    phi_ana = T * L / (model.get_mu() * J)  # rad

    # numerical twist from the tip-face nodes: a rigid rotation theta about x
    # gives uy = -theta*dz, uz = theta*dy, so theta = (dy*uz - dz*uy) / r^2
    uy = simu.get_result("uy")[nodes_xl]
    uz = simu.get_result("uz")[nodes_xl]
    dy = mesh.coord[nodes_xl, 1] - y_c
    dz = mesh.coord[nodes_xl, 2] - z_c
    r2 = dy**2 + dz**2
    phi_num = np.mean((dy * uz - dz * uy) / r2, where=r2 > 2)

    err = abs(phi_num - phi_ana) / abs(phi_ana) * 100
    terminal.print_color(f"\nphi analytical = {phi_ana:.6e} rad")
    terminal.print_color(f"\nphi numerical  = {phi_num:.6e} rad")
    terminal.print_color(f"\nrelative error = {err:.3f} %")

    viz.pyvista.plot_boundary_conditions(simu).show()

    pltr = viz.pyvista._get_plotter(shape=(3, 1))

    viz.pyvista.plot(
        simu,
        "uy",
        plot_mesh=True,
        plotter=pltr,
        vertical_colorbar=False,
    )
    pltr.subplot(1, 0)
    viz.pyvista.plot(
        simu,
        "uz",
        plot_mesh=True,
        plotter=pltr,
        vertical_colorbar=False,
    )
    pltr.subplot(2, 0)
    viz.pyvista.plot(
        simu,
        "displacement_norm",
        plot_mesh=True,
        plotter=pltr,
        vertical_colorbar=False,
    )
    pltr.show()
