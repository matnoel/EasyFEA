# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Homog4
======

Conduct 3d homogenization on a simple RVE.
"""

# sphinx_gallery_thumbnail_number = -1

import matplotlib.pyplot as plt
import numpy as np

from easyfea import terminal, models, Mesh, ElemType, simulations, viz
from easyfea.geoms import Points, Circle
from easyfea.fem import LagrangeCondition, FeArray, MatrixType


def compute_ukl(
    simu: simulations.Elastic,
    Ekl: np.ndarray,
    nodes_kubc: np.ndarray | None = None,
    paired_nodes: np.ndarray | None = None,
    plt_sol=False,
):
    simu.reset_bc()
    mesh = simu.mesh
    coord = mesh.coord

    directions = ["x", "y", "z"]

    if nodes_kubc is not None:

        def func_ux(x, y, z):
            return Ekl.dot([x, y, z])[0]

        def func_uy(x, y, z):
            return Ekl.dot([x, y, z])[1]

        def func_uz(x, y, z):
            return Ekl.dot([x, y, z])[2]

        simu.add_dirichlet(nodes_kubc, [func_ux, func_uy, func_uz], directions)

    if paired_nodes is not None:
        for n0, n1 in paired_nodes:
            nodes = np.array([n0, n1])

            delta = coord[n0] - coord[n1]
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

        # remove rigid body motion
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
        viz.pyvista.plot(simu, "ux", deform_factor=0.3).show()
        viz.pyvista.plot(simu, "uy", deform_factor=0.3).show()

        viz.pyvista.plot(simu, "Sxx", deform_factor=0.3).show()
        viz.pyvista.plot(simu, "Syy", deform_factor=0.3).show()
        viz.pyvista.plot(simu, "Sxy", deform_factor=0.3).show()

    return ukl


def get_nodes(mesh: Mesh, tol=1e-6, plot_surfaces=False):
    """Returns nodes_xm, nodes_xp, nodes_ym, nodes_yp, nodes_zm, nodes_zp"""

    # viz.pyvista.plot_tags(mesh).show()
    coord = mesh.coord
    nodes_xm = mesh.get_nodes_where(lambda x, y, z: x <= coord[:, 0].min() + tol)
    nodes_xp = mesh.get_nodes_where(lambda x, y, z: x >= coord[:, 0].max() - tol)
    nodes_ym = mesh.get_nodes_where(lambda x, y, z: y <= coord[:, 1].min() + tol)
    nodes_yp = mesh.get_nodes_where(lambda x, y, z: y >= coord[:, 1].max() - tol)
    nodes_zm = mesh.get_nodes_where(lambda x, y, z: z <= coord[:, 2].min() + tol)
    nodes_zp = mesh.get_nodes_where(lambda x, y, z: z >= coord[:, 2].max() - tol)

    if plot_surfaces:
        plotter = viz.pyvista.plot(mesh, alpha=0.1)
        colors = plt.get_cmap("tab10").colors

        dict_nodes = {
            f"{nodes_xm=}".split("=")[0]: nodes_xm,
            f"{nodes_xp=}".split("=")[0]: nodes_xp,
            f"{nodes_ym=}".split("=")[0]: nodes_ym,
            f"{nodes_yp=}".split("=")[0]: nodes_yp,
            f"{nodes_zm=}".split("=")[0]: nodes_zm,
            f"{nodes_zp=}".split("=")[0]: nodes_zp,
        }

        for i, (name, nodes) in enumerate(dict_nodes.items()):
            viz.pyvista.plot_elements(
                mesh, nodes, 2, color=colors[i], label=name, plotter=plotter
            )
        plotter.add_legend()
        plotter.show()

    return nodes_xm, nodes_xp, nodes_ym, nodes_yp, nodes_zm, nodes_zp


def get_paired_nodes(
    mesh: Mesh,
    nodes_xm: np.ndarray,
    nodes_xp: np.ndarray,
    nodes_ym: np.ndarray,
    nodes_yp: np.ndarray,
    nodes_zm: np.ndarray,
    nodes_zp: np.ndarray,
    plot_pbc=False,
):

    # remove Xp nodes on Y nodes
    nodes_yp = np.array(list(set(nodes_yp) - set(nodes_xp)))
    nodes_ym = np.array(list(set(nodes_ym) - set(nodes_xp)))

    # remove Xp and Yp nodes on Z nodes
    nodes_zp = np.array(list(set(nodes_zp) - set(nodes_xp) - set(nodes_yp)))
    nodes_zm = np.array(list(set(nodes_zm) - set(nodes_xp) - set(nodes_yp)))

    list_tuple_nodes = [
        (nodes_xm, nodes_xp),
        (nodes_ym, nodes_yp),
        (nodes_zm, nodes_zp),
    ]

    # get paired nodes
    for i, (nodes1, nodes2) in enumerate(list_tuple_nodes):
        # sort nodes
        sorted_nodes2 = np.zeros_like(nodes1)
        coord = mesh.coord
        for n, node in enumerate(nodes1):
            dist = np.linalg.norm(coord[nodes2] - coord[node], axis=1)
            sorted_nodes2[n] = nodes2[dist.argmin()]
        nodes2 = sorted_nodes2

        if plot_pbc:
            plotter = viz.pyvista.plot_mesh(mesh, alpha=0.1)
            viz.pyvista.plot_nodes(mesh, nodes1, plotter=plotter)
            viz.pyvista.plot_nodes(mesh, nodes2, plotter=plotter)
            plotter.add_lines(
                np.concatenate(
                    (mesh.coord[nodes1], mesh.coord[nodes2]), axis=1
                ).reshape(-1, 3),
                color="k",
            )
            plotter.add_title(f"paired nodes along {['x', 'y', 'z'][i]} axis.")
            plotter.show()

        # set new paired nodes
        new_paired_nodes = np.array([nodes1, nodes2], dtype=int).T
        if i == 0:
            paired_nodes = new_paired_nodes
        else:
            paired_nodes = np.concatenate((paired_nodes, new_paired_nodes))

    return paired_nodes


if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # use Periodic boundary conditions ?
    use_pbc = True
    plot_pbc = False
    plot_surfaces = False

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    mesh_size = 1 / 3

    p0 = (-1 / 2, -1 / 2)
    p1 = (1 / 2, -1 / 2)
    p2 = (1 / 2, 1 / 2)
    p3 = (-1 / 2, 1 / 2)
    pts = [p0, p1, p2, p3]
    contour = Points(pts, mesh_size)

    # inclusion
    f = 0.4
    r = 1 * np.sqrt(f / np.pi)
    inclusion = Circle((0, 0), 2 * r, mesh_size, is_filled=True)
    # contour.plot_geoms([contour, inclusion])

    elem_type = ElemType.PRISM18
    mesh = contour.create_mesh_extrusion(
        [inclusion], [0, 0, 1], [1 / mesh_size], elem_type
    )
    mesh.translate(*-mesh.center)  # center mesh on 0,0,0

    plotter = viz.pyvista.plot_mesh(mesh)
    plotter.show_grid()
    plotter.add_title("RVE")
    plotter.show()

    # ----------------------------------------------
    # Get paired nodes
    # ----------------------------------------------

    tuple_nodes = get_nodes(mesh, plot_surfaces=plot_surfaces)
    if use_pbc:
        nodes_kubc = None
        paired_nodes = get_paired_nodes(mesh, *tuple_nodes, plot_pbc=plot_pbc)
    else:
        nodes_kubc = set(np.concatenate(tuple_nodes))
        nodes_kubc = list(nodes_kubc)
        paired_nodes = None

    # ----------------------------------------------
    # Material and Simulation
    # ----------------------------------------------
    elements_inclusion = (
        np.array([]) if not inclusion.is_filled else mesh.get_elements_tags(["V1"])
    )
    elements_matrix = mesh.get_elements_tags(["V0"])

    E = np.zeros_like(mesh.group_elem.elements, dtype=float)
    v = np.zeros_like(mesh.group_elem.elements, dtype=float)

    E[elements_matrix] = 1  # MPa
    v[elements_matrix] = 0.45

    if elements_inclusion.size > 0:
        E[elements_inclusion] = 50
        v[elements_inclusion] = 0.3

    material = models.elastic.Isotropic(3, E, v)

    simu = simulations.Elastic(mesh, material)

    viz.pyvista.plot(simu, E, at_nodes=False, colorbar_title="E [MPa]").show()
    viz.pyvista.plot(simu, v, at_nodes=False, colorbar_title="v").show()

    # ----------------------------------------------
    # Homogenization
    # ----------------------------------------------
    r2 = np.sqrt(2)
    E1 = np.array(
        [
            [1, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
        ]
    )
    E2 = np.array(
        [
            [0, 0, 0],
            [0, 1, 0],
            [0, 0, 0],
        ]
    )
    E3 = np.array(
        [
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 1],
        ]
    )
    E12 = np.array(
        [
            [0, 1 / r2, 0],
            [1 / r2, 0, 0],
            [0, 0, 0],
        ]
    )
    E13 = np.array(
        [
            [0, 0, 1 / r2],
            [0, 0, 0],
            [1 / r2, 0, 0],
        ]
    )
    E23 = np.array(
        [
            [0, 0, 0],
            [0, 0, 1 / r2],
            [0, 1 / r2, 0],
        ]
    )

    u11 = compute_ukl(simu, E1, nodes_kubc, paired_nodes, True)
    u22 = compute_ukl(simu, E2, nodes_kubc, paired_nodes)
    u33 = compute_ukl(simu, E3, nodes_kubc, paired_nodes)
    u12 = compute_ukl(simu, E12, nodes_kubc, paired_nodes, True)
    u13 = compute_ukl(simu, E13, nodes_kubc, paired_nodes)
    u23 = compute_ukl(simu, E23, nodes_kubc, paired_nodes)

    matrix_type = MatrixType.MASS
    u_e = np.stack(
        [mesh.locate_sol(u) for u in (u11, u22, u33, u23, u13, u12)],
        axis=-1,
    )  # (ne, npe·dim, 6)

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

    x_min, y_min, z_min = mesh.coord.min(axis=0)
    x_max, y_max, z_max = mesh.coord.max(axis=0)
    volume = (x_max - x_min) * (y_max - y_min) * (z_max - z_min)

    C_hom = (wj_e_q * C_Mat @ B_e_q @ u_e_q).sum((0, 1)) / volume

    formatted_array = ""
    for i in range(6):
        formatted_array += "\n"
        for j in range(6):
            formatted_array += f"{C_hom[i, j]:10.3e} "

    print("C_hom =", formatted_array)

    plt.show()
