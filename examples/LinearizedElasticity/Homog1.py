# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Homog1
======

Conduct homogenization using an example outlined in `Computational Homogenization of Heterogeneous Materials with Finite Elements <https://doi.org/10.1007/978-3-030-18383-7>`_.

Section 4.7 with corrected values on page 89 (Erratum).
"""

# sphinx_gallery_thumbnail_number = -1

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

from easyfea import terminal, viz, models, ElemType, simulations
from easyfea.geoms import Points, Circle
from easyfea.fem import LagrangeCondition, FeArray, MatrixType


def compute_ukl(
    simu: simulations.Elastic,
    nodes_kubc: np.ndarray,
    Ekl: np.ndarray,
    paired_nodes: np.ndarray | None = None,
    plt_sol=False,
    use_mean0=False,
):
    simu.reset_bc()
    mesh = simu.mesh
    coord = mesh.coord

    use_pbc = paired_nodes is not None

    def func_ux(x, y, z):
        return Ekl.dot([x, y])[0]

    def func_uy(x, y, z):
        return Ekl.dot([x, y])[1]

    directions = ["x", "y"]
    simu.add_dirichlet(nodes_kubc, [func_ux, func_uy], directions)

    if use_pbc:
        for n0, n1 in paired_nodes:
            nodes = np.array([n0, n1])

            delta = (coord[n0] - coord[n1])[:2]
            values = Ekl @ delta

            for d, direction in enumerate(directions):
                dofs = simu.get_nodes_dofs(nodes, [direction])

                condition = LagrangeCondition(
                    simu.U,
                    nodes,
                    dofs,
                    [direction],
                    [values[d]],
                    [1, -1],
                )
                simu._bc_add_lagrange(condition)

    if use_mean0:
        nodes = mesh.nodes
        vect = np.ones(mesh.num_nodes) * 1 / mesh.num_nodes
        for direction in directions:
            # sum d_i / nn = 0
            dofs = simu.get_nodes_dofs(nodes, [direction])
            condition = LagrangeCondition(
                simu.U,
                nodes,
                dofs,
                [direction],
                [0],
                [vect],
            )
            simu._bc_add_lagrange(condition)

    ukl = simu.solve()

    simu.save_iter()

    if plt_sol:
        viz.matplotlib.plot(simu, "ux", deform_factor=0.3)
        viz.matplotlib.plot(simu, "uy", deform_factor=0.3)

        viz.matplotlib.plot(simu, "Sxx", deform_factor=0.3)
        viz.matplotlib.plot(simu, "Syy", deform_factor=0.3)
        viz.matplotlib.plot(simu, "Sxy", deform_factor=0.3)

    return ukl


def plot_paired_nodes(mesh, corners: np.ndarray) -> np.ndarray:
    """Draws the periodic node pairs, one colour per edge, and returns them."""

    paired_nodes = mesh.get_paired_nodes(corners)

    corners = np.asarray(corners)
    if corners.ndim == 1:
        corners = mesh.coord[corners]

    ax = viz.matplotlib.plot_mesh(mesh, alpha=0, title="Periodic boundary conditions")

    for edge in range(len(corners) // 2):
        # the pairs whose first node lies on this edge
        line = corners[edge + 1] - corners[edge]
        vect = mesh.coord[paired_nodes[:, 0]] - corners[edge]
        distance = np.linalg.norm(np.cross(vect, line / np.linalg.norm(line)), axis=1)
        lines = mesh.coord[paired_nodes[distance < 1e-12], :2]
        if lines.size == 0:
            continue

        pc = ax.scatter(lines[:, :, 0], lines[:, :, 1], label=f"edges{edge}")
        ax.add_collection(LineCollection(lines, edgecolor=pc.get_edgecolor()))

    ax.legend()

    return paired_nodes


if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # use Periodic boundary conditions ?
    use_pbc = True

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    mesh_size = 1 / 15

    p0 = (-1 / 2, -1 / 2)
    p1 = (1 / 2, -1 / 2)
    p2 = (1 / 2, 1 / 2)
    p3 = (-1 / 2, 1 / 2)
    pts = [p0, p1, p2, p3]
    contour = Points(pts, mesh_size)
    area = (p1[0] - p0[0]) * (p2[1] - p1[1])

    # inclusion
    f = 0.4
    r = 1 * np.sqrt(f / np.pi)
    inclusion = Circle((0, 0), 2 * r, mesh_size, is_filled=True)

    mesh = contour.create_mesh_2d([inclusion], ElemType.TRI6)

    viz.matplotlib.plot_mesh(mesh, title="RVE")

    if use_pbc:
        nodes_kubc = mesh.get_nodes_tags(["P0", "P1", "P2", "P3"])
        paired_nodes = plot_paired_nodes(mesh, nodes_kubc)
    else:
        nodes_kubc = mesh.get_nodes_tags(["L0", "L1", "L2", "L3"])
        paired_nodes = None

    # ----------------------------------------------
    # Material and Simulation
    # ----------------------------------------------
    elements_inclusion = mesh.get_elements_tags(["S1"])
    elements_matrix = mesh.get_elements_tags(["S0"])

    E = np.zeros_like(mesh.group_elem.elements, dtype=float)
    v = np.zeros_like(mesh.group_elem.elements, dtype=float)

    E[elements_matrix] = 1  # MPa
    v[elements_matrix] = 0.45

    if elements_inclusion.size > 0:
        E[elements_inclusion] = 50
        v[elements_inclusion] = 0.3

    material = models.elastic.Isotropic(2, E, v, plane_stress=False)

    simu = simulations.Elastic(mesh, material)

    viz.matplotlib.plot(simu, E, at_nodes=False, title="E [MPa]")
    viz.matplotlib.plot(simu, v, at_nodes=False, title="v")

    # ----------------------------------------------
    # Homogenization
    # ----------------------------------------------
    r2 = np.sqrt(2)
    E11 = np.array([[1, 0], [0, 0]])
    E22 = np.array([[0, 0], [0, 1]])
    E12 = np.array([[0, 1 / r2], [1 / r2, 0]])

    u11 = compute_ukl(simu, nodes_kubc, E11, paired_nodes)
    u22 = compute_ukl(simu, nodes_kubc, E22, paired_nodes)
    u12 = compute_ukl(simu, nodes_kubc, E12, paired_nodes, True)

    matrix_type = MatrixType.MASS
    u_e = np.stack(
        [mesh.locate_sol(u) for u in (u11, u22, u12)],
        axis=-1,
    )  # (ne, npe·dim, 3)

    # ----------------------------------------------
    # Effective elasticity tensor (C_hom)
    # ----------------------------------------------
    wj_e_q = mesh.group_elem.get_weighted_jacobian(matrix_type)
    B_e_q = mesh.group_elem.get_strain_matrix(matrix_type)

    ne, nq, num_strains, _ = B_e_q.shape
    u_e_q = FeArray.repeat_over_quadrature_points(u_e, nq)
    C_Mat = FeArray.broadcast(
        material.C, ne, nq, tensor_shape=(num_strains, num_strains)
    )

    C_hom = (wj_e_q * C_Mat @ B_e_q @ u_e_q).sum((0, 1)) / area

    # viz.matplotlib.plot_boundary_conditions(simu)

    print(f"f = {f}")
    print(f"c1111 = {C_hom[0, 0]}")
    print(f"c1122 = {C_hom[0, 1]}")
    print(f"c1212 = {C_hom[2, 2] / 2}")

    plt.show()
