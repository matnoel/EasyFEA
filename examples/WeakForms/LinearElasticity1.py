# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
LinearElasticity1
=================

A cantilever beam undergoing bending deformation.

Note that this simulation is also performed in `examples/Elastic/Elas1.py`.
"""

import matplotlib.pyplot as plt
import numpy as np

from easyfea import terminal, viz, ElemType, models, simulations
from easyfea.fem import Field, BiLinearForm, FeArray, sym_grad, trace
from easyfea.geoms import Domain

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    dim = 2

    # geom
    L = 120  # mm
    h = 13

    # load
    F = -800  # N

    # model
    E = 210000  # MPa
    v = 0.3

    elastic = models.elastic.Isotropic(dim, E, v, plane_stress=True, thickness=h)
    lmbda = elastic.get_lambda()
    mu = elastic.get_mu()

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    contour = Domain((0, 0), (L, h), h / 3)

    if dim == 2:
        mesh = contour.create_mesh_2d([], ElemType.QUAD9, is_organised=True)
    else:
        mesh = contour.create_mesh_extrusion(
            [], [0, 0, h], [3], ElemType.HEXA27, is_organised=True
        )

    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_xl = mesh.get_nodes_where(lambda x, y, z: x == L)

    # ----------------------------------------------
    # Formulations
    # ----------------------------------------------

    field = Field(mesh.group_elem, dim)

    def s(u: Field) -> FeArray:
        eps = sym_grad(u)
        return 2 * mu * eps + lmbda * trace(eps) * np.eye(dim)

    @BiLinearForm
    def compute_k(u: Field, v: Field):
        sig = s(u)
        eps = sym_grad(v)
        return sig.ddot(eps)

    weak_forms = models.WeakForms(field, compute_k)

    # ----------------------------------------------
    # Simulations
    # ----------------------------------------------

    simu = simulations.WeakForms(mesh, weak_forms)

    simu.add_dirichlet(nodes_x0, [0] * dim, simu.get_unknowns())
    simu.add_surface_load(nodes_xl, [F / h**2], ["y"])

    simu.solve()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    viz.matplotlib.plot(simu, "uy", 10, plot_mesh=True)

    def von_mises_stress(u):
        stress = s(u)
        if dim == 2:
            xx = stress[..., 0, 0]
            yy = stress[..., 1, 1]
            xy = stress[..., 0, 1]
            return np.sqrt(xx**2 + yy**2 - xx * yy + 3 * xy**2)
        else:
            stress_d = stress - 1 / 3 * trace(stress) * np.eye(3)
            return np.sqrt(3 / 2 * stress_d.ddot(stress_d))

    svm_e = field.evaluate_at_elements(von_mises_stress, simu.u)

    viz.matplotlib.plot(simu, svm_e, plot_mesh=True, num_colors=11)

    plt.show()
