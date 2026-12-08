# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Hyperelas1
==========

A cantilever beam undergoing bending deformation.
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
    L = 120
    h = 13

    # model
    lmbda = 121153.84615384616  # Mpa
    mu = 80769.23076923077
    rho = 7850 * 1e-9  # kg/mm3

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    meshSize = h / 3

    contour = Domain((0, 0), (L, h), meshSize)

    mesh = contour.mesh_extrude(
        [], [0, 0, h], [h / meshSize], ElemType.HEXA20, is_organised=True
    )
    nodesX0 = mesh.nodes_conditions(lambda x, y, z: x == 0)
    nodesXL = mesh.nodes_conditions(lambda x, y, z: x == L)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    mat = models.hyperelastic.SaintVenantKirchhoff(3, lmbda, mu)

    simu = simulations.HyperElastic(mesh, mat)

    simu.add_dirichlet(nodesX0, [0, 0, 0], simu.get_unknowns())
    simu.add_volume_load(mesh.nodes, [-rho * 9.81], ["y"])
    simu.add_surf_load(nodesXL, [-800 / h / h], ["y"])

    simu.solve()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    viz.pyvista.plot_boundary_conditions(simu).show()
    viz.pyvista.plot(simu, "uy", 1, plot_mesh=True).show()
