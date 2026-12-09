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
    make_movie = True
    folder = paths.get_results_dir()

    # geom
    L = 120  # mm
    h = 13

    # model
    elastic = models.elastic.Isotropic(dim, 210000, 0.3, plane_stress=True, thickness=h)
    lmbda = elastic.get_lambda()
    mu = elastic.get_mu()
    rho = 8100 * 1e-9

    # load
    tmax = 0.5
    N = 50
    dt = tmax / N
    time = -dt

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    contour = Domain((0, 0), (L, h), h / 3)

    if dim == 2:
        mesh = contour.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    else:
        mesh = contour.create_mesh_extrusion(
            [], [0, 0, h], [3], ElemType.HEXA8, is_organised=True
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

    @BiLinearForm
    def compute_m(u: Field, v: Field):
        return rho * u.dot(v)

    @BiLinearForm
    def compute_c(u: Field, v: Field):
        K = compute_k(u, v)
        M = compute_m(u, v)
        C = K * 1e-3 + M * 1e-3
        return C

    weak_forms = models.WeakForms(field, compute_k, compute_c, compute_m)

    # ----------------------------------------------
    # Simulations
    # ----------------------------------------------

    simu = simulations.WeakForms(mesh, weak_forms)

    # static simulation
    simu.add_dirichlet(nodes_x0, [0] * dim, simu.get_unknowns())
    simu.add_dirichlet(nodes_xl, [-10], ["y"])

    simu.solve()

    # dynamic simulation
    simu.set_solver_hyperbolic_algorithm(dt)
    simu.save_iter()

    simu.reset_bc()
    simu.add_dirichlet(nodes_x0, [0] * dim, simu.get_unknowns())

    while time <= tmax:
        time += dt

        simu.solve()
        simu.save_iter()

        print(f"{time:.3f} s", end="\r")

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    if make_movie:
        viz.pyvista.create_movie_simu(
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
