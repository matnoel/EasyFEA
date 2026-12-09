# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Hyperelas5
==========

A perfectly incompressible beam clamped at one end and sheared by an imposed displacement of the other, the setup of `MFEM's Example 19 <https://github.com/mfem/mfem/blob/v4.10/examples/ex19.cpp>`_.
"""

# sphinx_gallery_thumbnail_number = -1

from easyfea import terminal, ElemType, models, simulations, viz
from easyfea.geoms import Domain

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # geom
    L = 8
    h = 1

    # model
    mu = 1.0

    # load
    uy_max = -0.25 * L
    num_steps = 8

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    mesh_size = h / 2

    contour = Domain((0, 0), (L, h), mesh_size)

    # u on the HEXA27 nodes, p on their HEXA8 vertices
    mesh = contour.create_mesh_extrusion(
        [],
        [0, 0, h],
        [h / mesh_size],
        ElemType.HEXA27,
        is_organised=True,
    )

    nodes_left = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_right = mesh.get_nodes_where(lambda x, y, z: x == L)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    # no bulk term: the pressure enforces J = 1
    mat = models.hyperelastic.NeoHookean(3, K=mu / 2)

    simu = simulations.IncompressibleHyperelastic(mesh, mat)
    unknowns = ["x", "y", "z"]

    for step in range(1, num_steps + 1):
        simu.reset_bc()
        simu.add_dirichlet(nodes_left, [0, 0, 0], unknowns)
        simu.add_dirichlet(nodes_right, [0, uy_max * step / num_steps, 0], unknowns)

        simu.solve()
        simu.save_iter()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    print(simu)

    viz.pyvista.plot_boundary_conditions(simu).show()
    viz.pyvista.plot(
        simu,
        simu.get_result("J") - 1,
        1,
        plot_mesh=True,
        colorbar_title="J - 1",
    ).show()
    viz.pyvista.plot(simu, "pressure", 1, plot_mesh=True).show()
    viz.pyvista.plot(simu, "uy", 1, plot_mesh=True).show()
