# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

r"""
TensileTest
===========

The specimen of :ref:`Mesh11` pulled past yield, in 3D.

The waist is the smallest section, so it yields first while the grips stay elastic.

Quadratic elements are used on purpose: plastic flow is incompressible and fully integrated
trilinear hexahedra lock under it. HEXA8 stores 17% more energy and reaches 32% less plastic
strain than HEXA20, while HEXA20 and HEXA27 agree to 0.1%.

The grips are fully clamped and the specimen is short, so the waist is not quite in uniaxial
tension. The exact uniaxial comparison is in :ref:`StressStrain`.
"""

# sphinx_gallery_thumbnail_number = -1

import numpy as np

from easyfea import paths, ElemType, models, viz, simulations
from easyfea.geoms import Point, Line, CircleArc, Contour, Domain

# ----------------------------------------------
# Configuration
# ----------------------------------------------
folder = paths.get_results_dir()

L, H = 1.0, 3.0  # mm, width and gauge length
e = L * 0.5  # waist width, and the extruded thickness
E, v = 210000.0, 0.3  # MPa
sigma_y, Q, b = 250.0, 150.0, 30.0  # MPa, von Mises with Voce hardening

eps_y = sigma_y / E
u_max = 5 * eps_y * H
num_step = 10

# ----------------------------------------------
# Mesh
# ----------------------------------------------
p1, p2 = Point(-L / 2), Point(L / 2)
p3, p4 = p2 + [0, H], p1 + [0, H]
mesh_size = L / 2
contour = Contour(
    [
        Line(p1, p2, mesh_size=mesh_size),
        CircleArc(p2, p3, P=(e / 2, H / 2), mesh_size=mesh_size),
        Line(p3, p4, mesh_size=mesh_size),
        CircleArc(p4, p1, P=(-e / 2, H / 2), mesh_size=mesh_size),
    ]
)
grip1 = Domain(p1 - [0, L], p2, is_filled=True, mesh_size=mesh_size)
grip2 = grip1.translate(dy=H + L, copy=True)

mesh = contour.create_mesh_extrusion(
    [],
    [0, 0, e],
    [3],
    is_organised=True,
    elem_type=ElemType.HEXA27,
    additional_surfaces=[grip1, grip2],
)

y = mesh.coord[:, 1]
bottom = np.where(np.isclose(y, y.min()))[0]
top = np.where(np.isclose(y, y.max()))[0]

# ----------------------------------------------
# Simulation
# ----------------------------------------------
material = models.inelastic.Plasticity(
    models.elastic.Isotropic(3, E=E, v=v),
    models.inelastic.yield_surfaces.VonMises(sigma_y),
    models.inelastic.isotropic_hardening.Voce(Q, b),
)
simu = simulations.Inelastic(mesh, material)

for u in np.linspace(u_max / num_step, u_max, num_step):
    simu.reset_bc()
    simu.add_dirichlet(bottom, [0, 0, 0], ["x", "y", "z"])
    simu.add_dirichlet(top, [0, u, 0], ["x", "y", "z"])
    simu.solve()
    simu.save_iter()

# ----------------------------------------------
# Results
# ----------------------------------------------
svm_e = simu.get_result("Svm", at_nodes=False)
p_e = simu.get_result("p", at_nodes=False)

print(
    f"\npeak von Mises stress {svm_e.max():.1f} MPa, peak plastic strain {p_e.max():.4f}"
)
print(f"yielded elements: {np.count_nonzero(p_e > 0)} / {mesh.num_elements}")

viz.pyvista.plot_boundary_conditions(simu).show()
viz.pyvista.plot(simu, "p", deform_factor=2, plot_mesh=True).show()
viz.pyvista.create_movie_simu(simu, "p", folder, "p.gif", deform_factor=2)
