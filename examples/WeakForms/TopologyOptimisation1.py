# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


"""
TopologyOptimisation1
=====================

An educational implementation of topology optimization inspired by `Week 10- Topology Optimisation — A Step-by-Step Tutorial <https://github.com/MCM-QMUL/TopOpt_teach/blob/main/Week10_topology_optimisation_tutorial_step%20by%20step.ipynb>`_ created by (Dr Wei Tan, Queen Mary University of London), which in turn builds upon the seminal 88-line topology optimization MATLAB code by Ole Sigmund (2001), published in *Structural and Multidisciplinary Optimization*, 21(2), pp. 120–127.
"""

# sphinx_gallery_thumbnail_number = 3

import matplotlib.pyplot as plt
import numpy as np

from easyfea import terminal, viz, paths, ElemType, models, simulations
from easyfea.fem import FeArray, Field, BiLinearForm, sym_grad, trace
from easyfea.geoms import Domain

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    dim = 2

    L, H = 60, 30
    # L, H = 120, 60

    # optim topo
    iter_max = 60
    vol_frac = 0.4
    penal = 3
    r_min = 3

    # outputs
    generate_movie = True
    folder = paths.get_results_dir()

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    mesh_size = 1 if dim == 2 else H / 10
    contour = Domain((0, 0), (L, H), mesh_size)
    assert H / mesh_size % 2 == 0

    if dim == 2:
        mesh = contour.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    else:
        mesh = contour.create_mesh_extrusion(
            [], [0, 0, H], [H / mesh_size], ElemType.HEXA8, is_organised=True
        )

    nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)

    z_mean = 0 if dim == 2 else H / 2
    nodes_load = mesh.get_nodes_point((L, H / 2, z_mean))
    # nodes_load = mesh.get_nodes_where(lambda x, y, z: y == H)

    # ----------------------------------------------
    # Mesh-Independence Sensitivity Filter (Sigmund, 1998)
    # ----------------------------------------------

    # get the coordinates of each elements
    coord_e = mesh.coord[mesh.connect].mean(1)

    # compute Hij
    elements = mesh.group_elem.elements
    Hij = np.array(
        [
            np.maximum(0, r_min - np.linalg.norm(coord_e[i] - coord_e, axis=-1) + 1e-12)
            for i in range(mesh.num_elements)
        ]
    )

    # # plot neighbor elements
    # elem = 100
    # ax = viz.matplotlib.plot_mesh(mesh, alpha=0)
    # viz.matplotlib.plot_elements(
    #     mesh, mesh.connect[Hij[elem] != 0].ravel(), 2, color="blue", ax=ax
    # )
    # viz.matplotlib.plot_elements(mesh, mesh.connect[elem].ravel(), 2, ax=ax)

    # ----------------------------------------------
    # Formulations
    # ----------------------------------------------

    elastic = models.elastic.Isotropic(dim, E=1, v=0.3, plane_stress=True)
    mu = elastic.get_mu()
    lmbda = elastic.get_lambda()

    def s(u: Field) -> FeArray:
        eps = sym_grad(u)
        return 2 * mu * eps + lmbda * trace(eps) * np.eye(dim)

    p_e = np.ones(mesh.num_elements, dtype=float) * vol_frac

    @BiLinearForm
    def compute_k(u: Field, v: Field):
        sig = s(u)
        eps = sym_grad(v)
        return sig.ddot(eps)

    @BiLinearForm
    def compute_penalized_k(u: Field, v: Field):
        simp_scaling = FeArray.asfearray(np.reshape(p_e**penal, (-1, 1)))
        return simp_scaling * compute_k(u, v)

    field = Field(mesh.group_elem, dim)
    model = models.WeakForms(field, compute_penalized_k, thickness=H)

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------

    simu = simulations.WeakForms(mesh, model)

    simu.add_dirichlet(nodes_x0, [0] * dim, simu.get_unknowns())
    simu.add_neumann(nodes_load, [-1], ["y"])

    # ----------------------------------------------
    # Optim topo
    # ----------------------------------------------

    err = 1.0
    list_compliance: list[float] = []
    list_p_e: list[np.ndarray] = []
    iter = 0

    while err > 0.005 and iter < iter_max:
        iter += 1
        p_old_e = p_e.copy()

        # solve u
        simu.request_update()
        u = simu.solve()
        simu.save_iter()

        # compute compliance for elements
        u_e = field.group_elem.locate_sol(u, dim)
        K_e = compute_k.integrate_over_elements(field)
        uku_e = np.einsum("ei,eij,ej->e", u_e, K_e, u_e, optimize="optimal")
        c = (p_e**penal * uku_e).sum()

        # compute sensitivity for elements
        dCdP_e = -(penal * (p_e ** (penal - 1.0)) * uku_e)

        # use sensitivity filter
        dCdP_e = np.einsum("ij,j,j", Hij, p_e, dCdP_e) / (
            np.einsum("i,ij", p_e, Hij) + 1e-12
        )

        # OC update (enforce volume)
        lmin, lmax = 0.0, 1e5
        pmin, pmax = 0.001, 1.0
        move = 0.2
        p_new_e = p_e.copy()

        while (lmax - lmin) > 1e-4 * (lmax + lmin + 1e-16):
            lmid = 0.5 * (lmax + lmin)
            candidate = p_e * np.sqrt(np.maximum(-dCdP_e / lmid, 1e-9))
            # Apply move limits and physical bounds [pmin, pmax]
            p_new_e = np.maximum(
                pmin,
                np.maximum(
                    p_e - move,
                    np.minimum(pmax, np.minimum(p_e + move, candidate)),
                ),
            )
            # update lambda to fit volume fraction
            if p_new_e.sum() - vol_frac * mesh.num_elements > 0:
                lmin = lmid
            else:
                lmax = lmid

        # get updated density and compliance
        p_e = p_new_e
        list_p_e.append(p_e)
        list_compliance.append(c)

        # compute relative error : || p_e - p_old_e || / || p_old_e ||
        err = np.linalg.norm(p_e - p_old_e) / np.linalg.norm(p_old_e)

        terminal.print_color(
            f"Iteration {str(iter).zfill(len(str(iter_max)))}, compliance = {c:.3e}, volume fraction = {p_e.mean():.3f}, err = {err:.3e}",
            end="\r",
        )

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    ax_c = viz.matplotlib.init_axes()
    ax_c.plot(range(len(list_compliance)), list_compliance, ls="-", marker=".")
    ax_c.set_xlabel("Iteration")
    ax_c.set_ylabel("Compliance")
    plt.show()

    viz.pyvista.plot_boundary_conditions(simu).show()

    def get_thresh(p_e: np.ndarray, min=0.5, max=1.0):
        grid = viz.pyvista._create_pv_mesh(mesh, p_e, at_nodes=False)
        for result in simu.get_results_available():
            grid[result] = simu.get_result(result).reshape(mesh.num_nodes, -1)
        thresh = grid.threshold((min, max))
        return thresh

    thresh = get_thresh(p_e)
    viz.pyvista.plot(thresh, color="k").show()
    viz.pyvista.plot(thresh, "uy").show()

    if generate_movie:

        def func(plotter: viz.pyvista.pv.Plotter, iter):
            simu.set_iter(iter)
            thresh = get_thresh(list_p_e[iter])
            plotter.add_title(
                f"{str(iter + 1).zfill(len(str(iter_max)))}/{len(list_compliance)}"
            )
            viz.pyvista.plot(thresh, color="k", plotter=plotter)

        viz.pyvista.create_movie_func(func, len(list_compliance), folder, "optim.gif")
