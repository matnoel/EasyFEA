# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Thermal1
========

Thermal simulation.
"""

from easyfea import terminal, models, ElemType, simulations, viz
from easyfea.geoms import Circle, Domain, Point

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------
    dim = 2  # Set the simulation dimension (2D or 3D)

    # geom
    a = 1

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    domain = Domain(Point(), Point(a, a), a / 4)
    circle = Circle(Point(a / 2, a / 2), diam=a / 3, mesh_size=a / 4)

    if dim == 2:
        mesh = domain.create_mesh_2d([circle], ElemType.TRI6)
    else:
        mesh = domain.create_mesh_extrusion([circle], [0, 0, -a], [4], ElemType.PRISM18)

    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_xa = mesh.get_nodes_where(lambda x, y, z: x == a)
    nodes_circle = mesh.get_nodes_cylinder(circle, direction=[0, 0, -1])

    if dim == 3:
        print(f"Volume: {mesh.volume:.3}")

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------
    thermal_model = models.Thermal(k=1, c=1, thickness=1)
    simu = simulations.Thermal(mesh, thermal_model)
    simu.rho = 1

    simu.add_dirichlet(nodes_x0, [0], ["t"])
    simu.add_dirichlet(nodes_xa, [40], ["t"])

    simu.solve()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    print(simu)

    viz.pyvista.plot(simu, "thermal", plot_mesh=True, at_nodes=True).show()
