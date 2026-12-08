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
        mesh = contour.mesh_2d([], ElemType.QUAD9, is_organised=True)
    else:
        mesh = contour.mesh_extrude(
            [], [0, 0, h], [3], ElemType.HEXA27, is_organised=True
        )

    nodes_x0 = mesh.nodes_conditions(lambda x, y, z: x == 0)
    nodes_xl = mesh.nodes_conditions(lambda x, y, z: x == L)

    # ----------------------------------------------
    # Formulations
    # ----------------------------------------------

    field = Field(mesh.group_elem, dim)

    def s(u: Field) -> FeArray:
        Eps = sym_grad(u)
        return 2 * mu * Eps + lmbda * trace(Eps) * np.eye(dim)

    @BiLinearForm
    def compute_k(u: Field, v: Field):
        Sig = s(u)
        Eps = sym_grad(v)
        return Sig.ddot(Eps)

    weak_forms = models.WeakForms(field, compute_k)

    # ----------------------------------------------
    # Simulations
    # ----------------------------------------------

    simu = simulations.WeakForms(mesh, weak_forms)

    simu.add_dirichlet(nodes_x0, [0] * dim, simu.get_unknowns())
    simu.add_surf_load(nodes_xl, [F / h**2], ["y"])

    simu.solve()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    viz.matplotlib.plot(simu, "uy", 10, plot_mesh=True)

    def von_mises_stress(u):
        Stress = s(u)
        if dim == 2:
            xx = Stress[..., 0, 0]
            yy = Stress[..., 1, 1]
            xy = Stress[..., 0, 1]
            return np.sqrt(xx**2 + yy**2 - xx * yy + 3 * xy**2)
        else:
            Stress_d = Stress - 1 / 3 * trace(Stress) * np.eye(3)
            return np.sqrt(3 / 2 * Stress_d.ddot(Stress_d))

    Svm_e = field.evaluate_e(von_mises_stress, simu.u)

    viz.matplotlib.plot(simu, Svm_e, plot_mesh=True, num_colors=11)

    plt.show()
