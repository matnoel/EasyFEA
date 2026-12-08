# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
LinearElasticity2
=================

A cantilever beam undergoing bending deformation in dynamic.

Note that this simulation is also performed in `examples/Dynamic/Dynamic1.py`.
"""

import matplotlib.pyplot as plt
import numpy as np

from easyfea import paths, terminal, ElemType, models, simulations, viz
from easyfea.fem import Field, BiLinearForm, FeArray, sym_grad, trace
from easyfea.geoms import Domain

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    dim = 3

    # outputs
    makeMovie = True
    folder = paths.results_dir()

    # geom
    L = 120  # mm
    h = 13

    # model
    elastic = models.elastic.Isotropic(dim, 210000, 0.3, plane_stress=True, thickness=h)
    lmbda = elastic.get_lambda()
    mu = elastic.get_mu()
    rho = 8100 * 1e-9

    # load
    Tmax = 0.5
    N = 50
    dt = Tmax / N
    time = -dt

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    contour = Domain((0, 0), (L, h), h / 3)

    if dim == 2:
        mesh = contour.mesh_2d([], ElemType.QUAD4, is_organised=True)
    else:
        mesh = contour.mesh_extrude(
            [], [0, 0, h], [3], ElemType.HEXA8, is_organised=True
        )

    nodesX0 = mesh.nodes_conditions(lambda x, y, z: x == 0)
    nodesXL = mesh.nodes_conditions(lambda x, y, z: x == L)

    # ----------------------------------------------
    # Formulations
    # ----------------------------------------------

    field = Field(mesh.group_elem, dim)

    def S(u: Field) -> FeArray:
        Eps = sym_grad(u)
        return 2 * mu * Eps + lmbda * trace(Eps) * np.eye(dim)

    @BiLinearForm
    def computeK(u: Field, v: Field):
        Sig = S(u)
        Eps = sym_grad(v)
        return Sig.ddot(Eps)

    @BiLinearForm
    def computeM(u: Field, v: Field):
        return rho * u.dot(v)

    @BiLinearForm
    def computeC(u: Field, v: Field):
        K = computeK(u, v)
        M = computeM(u, v)
        C = K * 1e-3 + M * 1e-3
        return C

    weakForms = models.WeakForms(field, computeK, computeC, computeM)

    # ----------------------------------------------
    # Simulations
    # ----------------------------------------------

    simu = simulations.WeakForms(mesh, weakForms)

    # static simulation
    simu.add_dirichlet(nodesX0, [0] * dim, simu.get_unknowns())
    simu.add_dirichlet(nodesXL, [-10], ["y"])

    simu.solve()

    # dynamic simulation
    simu.solver_set_hyperbolic_algorithm(dt)
    simu.save_iter()

    simu.bc_init()
    simu.add_dirichlet(nodesX0, [0] * dim, simu.get_unknowns())

    while time <= Tmax:
        time += dt

        simu.solve()
        simu.save_iter()

        print(f"{time:.3f} s", end="\r")

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    if makeMovie:
        viz.pyvista.movie_simu(
            simu,
            "uy",
            folder,
            "uy.gif",
            deform_factor=1,
            plot_mesh=True,
            num_samples=400,
            at_nodes=True,
        )

    simu.set_iter(0)
    viz.pyvista.plot(simu, "uy", 1, plot_mesh=True).show()

    plt.show()
