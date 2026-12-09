# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
.. _HelloWorld:

HelloWorld
==========

A cantilever beam undergoing bending deformation.
"""

import matplotlib.pyplot as plt

from easyfea import viz, ElemType, models, simulations
from easyfea.geoms import Domain

# ----------------------------------------------
# Mesh
# ----------------------------------------------
L = 120  # mm
h = 13

domain = Domain((0, 0), (L, h), h / 3)
mesh = domain.mesh_2d([], ElemType.QUAD9, is_organised=True)

# ----------------------------------------------
# Simulation
# ----------------------------------------------
E = 210000  # MPa
v = 0.3
F = -800  # N

mat = models.elastic.Isotropic(2, E, v, plane_stress=True, thickness=h)

simu = simulations.Elastic(mesh, mat)

nodes_x0 = mesh.get_nodes_conditions(lambda x, y, z: x == 0)
nodes_xl = mesh.get_nodes_conditions(lambda x, y, z: x == L)

simu.add_dirichlet(nodes_x0, [0, 0], ["x", "y"])
simu.add_surface_load(nodes_xl, [F / h / h], ["y"])

simu.solve()

# ----------------------------------------------
# Results
# ----------------------------------------------
viz.matplotlib.plot_mesh(simu, deform_factor=10)
viz.matplotlib.plot_boundary_conditions(simu)
viz.matplotlib.plot(simu, "uy", plot_mesh=True)
viz.matplotlib.plot(simu, "Svm", plot_mesh=True, num_colors=11)

plt.show()
