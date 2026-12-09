# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Hyperelas6
==========

Cook's membrane: a perfectly incompressible tapered panel, clamped on the left and sheared on the right, solved for the displacement and the pressure.
"""

# sphinx_gallery_thumbnail_number = -1

from easyfea import terminal, ElemType, models, simulations, viz
from easyfea.geoms import Points

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # geom
    L = 48
    H1 = 44
    H2 = 60

    # model
    mu = 1.0

    # load
    traction = 0.2 * mu
    num_steps = 5

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    mesh_size = (H2 - H1) / 5

    contour = Points(
        [
            (0, 0),
            (L, H1),
            (L, H2),
            (0, H1),
        ],
        mesh_size=mesh_size,
    )

    # u on the QUAD9 nodes, p on their QUAD4 vertices
    mesh = contour.mesh_2d([], ElemType.QUAD9, is_organised=True)

    nodes_left = mesh.get_nodes_conditions(lambda x, y, z: x == 0)
    nodes_right = mesh.get_nodes_conditions(lambda x, y, z: x == L)
    nodes_tip = mesh.get_nodes_point(contour.points[2])

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    # no bulk term: the pressure enforces J = 1
    mat = models.hyperelastic.NeoHookean(2, K=mu / 2)

    simu = simulations.IncompressibleHyperelastic(mesh, mat)

    for step in range(1, num_steps + 1):
        simu.reset_bc()
        simu.add_dirichlet(nodes_left, [0, 0], ["x", "y"])
        simu.add_surface_load(nodes_right, [traction * step / num_steps], ["y"])

        simu.solve()
        simu.save_iter()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    print(simu)

    viz.pyvista.plot_boundary_conditions(simu).show()
    viz.pyvista.plot(
        simu,
        "pressure",
        1,
        plot_mesh=True,
        at_nodes=False,
    ).show()
    viz.pyvista.plot(
        simu,
        "J",
        1,
        plot_mesh=True,
        at_nodes=True,
    ).show()
    viz.pyvista.plot(simu, "uy", 1, plot_mesh=True).show()
