# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Poisson1
========

Poisson equation with unit load.

Reference: https://scikit-fem.readthedocs.io/en/latest/listofexamples.html#example-1-poisson-equation-with-unit-load
"""

import matplotlib.pyplot as plt

from easyfea import terminal, viz, ElemType, models, simulations
from easyfea.fem import Field, BiLinearForm, LinearForm
from easyfea.geoms import Domain

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    contour = Domain((0, 0), (1, 1), 1 / 2**6)

    mesh = contour.create_mesh_2d([], ElemType.TRI3, is_organised=True)

    nodes = mesh.get_nodes_tags(["L0", "L1", "L2", "L3"])

    # ----------------------------------------------
    # Formulations
    # ----------------------------------------------

    field = Field(mesh.group_elem, 1)

    @BiLinearForm
    def bilinear_form(u: Field, v: Field):
        return u.grad.dot(v.grad)

    @LinearForm
    def linear_form(v: Field):
        return 1.0 * v

    weak_forms = models.WeakForms(field, compute_k=bilinear_form, compute_f=linear_form)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    simu = simulations.WeakForms(mesh, weak_forms)

    simu.add_dirichlet(nodes, [0], ["u"])

    simu.solve()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    viz.matplotlib.plot(simu, "u")

    plt.show()
