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

from EasyFEA import terminal, Matplotlib, ElemType, Models, Simulations
from EasyFEA.FEM import Field, BiLinearForm, FeArray, Sym_Grad, Trace
from EasyFEA.geoms import Domain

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

    elastic = Models.Elastic.Isotropic(dim, E, v, planeStress=True, thickness=h)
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

    nodesX0 = mesh.Nodes_Conditions(lambda x, y, z: x == 0)
    nodesXL = mesh.Nodes_Conditions(lambda x, y, z: x == L)

    # ----------------------------------------------
    # Formulations
    # ----------------------------------------------

    field = Field(mesh.groupElem, dim)

    def S(u: Field) -> FeArray:
        Eps = Sym_Grad(u)
        return 2 * mu * Eps + lmbda * Trace(Eps) * np.eye(dim)

    @BiLinearForm
    def ComputeK(u: Field, v: Field):
        Sig = S(u)
        Eps = Sym_Grad(v)
        return Sig.ddot(Eps)

    weakForms = Models.WeakForms(field, ComputeK)

    # ----------------------------------------------
    # Simulations
    # ----------------------------------------------

    simu = Simulations.WeakForms(mesh, weakForms)

    simu.add_dirichlet(nodesX0, [0] * dim, simu.Get_unknowns())
    simu.add_surfLoad(nodesXL, [F / h**2], ["y"])

    simu.Solve()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    Matplotlib.Plot(simu, "uy", 10, plotMesh=True)

    def von_mises_stress(u):
        Stress = S(u)
        if dim == 2:
            xx = Stress[..., 0, 0]
            yy = Stress[..., 1, 1]
            xy = Stress[..., 0, 1]
            return np.sqrt(xx**2 + yy**2 - xx * yy + 3 * xy**2)
        else:
            Stress_d = Stress - 1 / 3 * Trace(Stress) * np.eye(3)
            return np.sqrt(3 / 2 * Stress_d.ddot(Stress_d))

    Svm_e = field.Evaluate_e(von_mises_stress, simu.u)

    Matplotlib.Plot(simu, Svm_e, plotMesh=True, nColors=11)

    plt.show()
