# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Hyperelas4
==========

A cantilever beam undergoing bending deformation in dynamic.
"""

# sphinx_gallery_thumbnail_number = -2

from easyfea import terminal, paths, ElemType, models, simulations, viz
from easyfea.geoms import Domain

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # outputs
    folder = paths.results_dir()
    makeMovie = True
    result = "uy"

    # geom
    L = 120
    h = 13

    # model
    lmbda = 121153.84615384616  # Mpa
    mu = 80769.23076923077

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    meshSize = h / 3

    contour = Domain((0, 0), (L, h), meshSize)

    mesh = contour.mesh_extrude(
        [], [0, 0, h], [h / meshSize], ElemType.HEXA8, is_organised=True
    )
    nodesX0 = mesh.nodes_conditions(lambda x, y, z: x == 0)
    nodesXL = mesh.nodes_conditions(lambda x, y, z: x == L)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    mat = models.hyperelastic.SaintVenantKirchhoff(3, lmbda, mu)

    simu = simulations.HyperElastic(mesh, mat)

    simu.add_dirichlet(nodesX0, [0, 0, 0], simu.get_unknowns())
    simu.add_dirichlet(nodesXL, [-h], ["y"])

    # static
    simu.solve()
    simu.save_iter()

    # dynamic
    T = 7
    dt = T / 7
    simu.bc_init()
    simu.solver_set_hyperbolic_algorithm(dt)
    simu.add_dirichlet(nodesX0, [0, 0, 0], simu.get_unknowns())

    for _ in range(int(T / dt)):
        simu.solve()
        simu.save_iter()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    viz.pyvista.plot_boundary_conditions(simu).show()

    if makeMovie:
        viz.pyvista.movie_simu(
            simu, "uy", folder, "Hyperelas4.gif", deform_factor=1, plot_mesh=True
        )

    viz.pyvista.plot(simu, "uy", 1, plot_mesh=True).show()
