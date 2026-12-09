# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

r"""
PlasticPlate
============

A perforated plate pulled past yield. The hole concentrates the stress, so plasticity starts
there and spreads outwards as the load increases.

Nothing here is specific to plasticity: the simulation asks the material for a stress and a
tangent, and the material decides what that means.
"""

# sphinx_gallery_thumbnail_number = -1

import numpy as np

from easyfea import paths, ElemType, models, simulations, viz
from easyfea.geoms import Point, Points

# ----------------------------------------------
# Configuration
# ----------------------------------------------
folder = paths.get_results_dir()

L, h, r = 120.0, 60.0, 12.0  # mm
thickness = 5.0

E, v = 210000.0, 0.3  # MPa
sigma_y = 250.0  # MPa
eps_y = sigma_y / E

u_max = (eps_y * L / 2) * 3  # mm
num_step = 20

# ----------------------------------------------
# Mesh
# ----------------------------------------------
contour = Points(
    [
        Point(0, 0, r=-r),
        (L / 2, 0),
        (L / 2, h / 2),
        (0, h / 2),
    ],
    mesh_size=h / 15,
)
mesh = contour.create_mesh_2d([], ElemType.TRI6)

nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
nodes_y0 = mesh.get_nodes_where(lambda x, y, z: y == 0)
nodes_xl = mesh.get_nodes_where(lambda x, y, z: x == L / 2)

# ----------------------------------------------
# Simulation
# ----------------------------------------------
material = models.inelastic.Plasticity(
    models.elastic.Isotropic(2, E=E, v=v, plane_stress=True, thickness=thickness),
    models.inelastic.yield_surfaces.VonMises(sigma_y),
    models.inelastic.isotropic_hardening.Voce(120.0, 40.0),
)

simu = simulations.Inelastic(mesh, material)

for u in np.linspace(u_max / num_step, u_max, num_step):
    simu.reset_bc()
    simu.add_dirichlet(nodes_x0, [0], ["x"])
    simu.add_dirichlet(nodes_y0, [0], ["y"])
    simu.add_dirichlet(nodes_xl, [u], ["x"])
    simu.solve()
    simu.save_iter()

p_field = simu.get_result("p", at_nodes=False)
print(f"yielded elements: {np.count_nonzero(p_field > 0)} / {mesh.num_elements}")
print(f"max accumulated plastic strain: {p_field.max():.4f}")

# ----------------------------------------------
# Results
# ----------------------------------------------
print(simu)
viz.pyvista.plot_boundary_conditions(simu).show()
viz.pyvista.plot(simu, "Svm", plot_mesh=True, num_colors=11).show()
plotter = viz.pyvista.plot(simu, "p", plot_mesh=True, num_colors=11)
plotter.add_title("accumulated plastic strain")
plotter.show()

viz.pyvista.create_movie_simu(simu, "p", folder, "p.gif", deform_factor=10)
