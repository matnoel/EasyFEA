# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Homog3
======

Conduct full-field homogenization.
"""

# sphinx_gallery_thumbnail_number = -4

import matplotlib.pyplot as plt
import numpy as np

from easyfea import terminal, viz, models, geoms, ElemType, simulations
from easyfea.fem import FeArray, MatrixType

from Homog1 import compute_ukl, plot_paired_nodes

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------
    # use Periodic boundary conditions ?
    use_pbc = True

    # geom
    L = 120  # mm
    h = 13
    b = 13

    # inclusions
    num_x = 40  # number of inclusions following x
    num_y = 4  # number of inclusions following y
    c_l = L / (2 * num_x)
    c_h = h / (2 * num_y)
    is_filled = False

    # model
    E = 210000
    v = 0.3

    # load
    load = 800

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    elem_type = ElemType.TRI6
    mesh_size = h / 10

    pt1 = geoms.Point()
    pt2 = geoms.Point(L, 0)
    pt3 = geoms.Point(L, h)
    pt4 = geoms.Point(0, h)

    domain = geoms.Domain(pt1, pt2, mesh_size)

    inclusions = []
    for i in range(num_x):
        x = c_l + c_l * (2 * i)
        for j in range(num_y):
            y = c_h + c_h * (2 * j)

            ptd1 = geoms.Point(x - c_l / 2, y - c_h / 2)
            ptd2 = geoms.Point(x + c_l / 2, y + c_h / 2)

            inclusion = geoms.Domain(ptd1, ptd2, mesh_size, is_filled)

            inclusions.append(inclusion)

    inclusion = geoms.Domain(ptd1, ptd2, mesh_size)

    points = geoms.Points([pt1, pt2, pt3, pt4], mesh_size)

    # mesh with inclusions
    mesh_inclusions = points.create_mesh_2d(inclusions, elem_type)

    # mesh without inclusions
    mesh = points.create_mesh_2d([], elem_type)

    pt_i1 = geoms.Point(-c_l, -c_h)
    pt_i2 = geoms.Point(c_l, -c_h)
    pt_i3 = geoms.Point(c_l, c_h)
    pt_i4 = geoms.Point(-c_l, c_h)

    points_i = geoms.Points([pt_i1, pt_i2, pt_i3, pt_i4], mesh_size / 4)

    mesh_rve = points_i.create_mesh_2d(
        [
            geoms.Domain(
                geoms.Point(-c_l / 2, -c_h / 2),
                geoms.Point(c_l / 2, c_h / 2),
                mesh_size / 4,
                is_filled,
            )
        ],
        elem_type,
    )
    area = 4 * c_l * c_h

    viz.matplotlib.plot_mesh(mesh_inclusions, title="non hom")
    viz.matplotlib.plot_mesh(mesh_rve, title="RVE")
    viz.matplotlib.plot_mesh(mesh, title="hom")

    # ----------------------------------------------
    # Material
    # ----------------------------------------------

    # elastic behavior of the beam
    material_inclsuion = models.elastic.Isotropic(
        2, E=E, v=v, plane_stress=True, thickness=b
    )
    CMandel = material_inclsuion.C

    material = models.elastic.Anisotropic(2, CMandel, False)
    test_c = np.linalg.norm(material_inclsuion.C - material.C) / np.linalg.norm(
        material_inclsuion.C
    )
    assert test_c < 1e-12, "the matrices are different"

    # ----------------------------------------------
    # Homogenization
    # ----------------------------------------------
    simu_inclusions = simulations.Elastic(mesh_inclusions, material_inclsuion)
    simu_ver = simulations.Elastic(mesh_rve, material_inclsuion)
    simu = simulations.Elastic(mesh, material)

    r2 = np.sqrt(2)
    E11 = np.array([[1, 0], [0, 0]])
    E22 = np.array([[0, 0], [0, 1]])
    E12 = np.array([[0, 1 / r2], [1 / r2, 0]])

    if use_pbc:
        nodes_kubc = mesh_rve.get_nodes_tags(["P0", "P1", "P2", "P3"])
        paired_nodes = plot_paired_nodes(mesh_rve, nodes_kubc)
    else:
        nodes_kubc = mesh_rve.get_nodes_tags(["L0", "L1", "L2", "L3"])
        paired_nodes = None

    u11 = compute_ukl(simu_ver, nodes_kubc, E11, paired_nodes)
    u22 = compute_ukl(simu_ver, nodes_kubc, E22, paired_nodes)
    u12 = compute_ukl(simu_ver, nodes_kubc, E12, paired_nodes, True)

    matrix_type = MatrixType.MASS
    u_e = np.stack(
        [mesh_rve.locate_sol(u) for u in (u11, u22, u12)], axis=-1
    )  # (ne, npe·dim, 3)

    group_elem = mesh_rve.group_elem
    wj_e_q = group_elem.get_weighted_jacobian(matrix_type)
    B_e_q = group_elem.get_strain_matrix(matrix_type)
    u_e_q = FeArray.repeat_over_quadrature_points(u_e, B_e_q.shape[1])

    C_hom = (wj_e_q * CMandel @ B_e_q @ u_e_q).sum((0, 1)) / area

    # print(np.linalg.eigvals(C_hom))

    # ----------------------------------------------
    # Comparison
    # ----------------------------------------------
    def simulation(simu: simulations._Simu, title=""):
        simu.reset_bc()

        simu.add_dirichlet(simu.mesh.get_nodes_tags(["L3"]), [0, 0], ["x", "y"])
        simu.add_surface_load(
            simu.mesh.get_nodes_tags(["L1"]), [-load / (b * h)], ["y"]
        )

        simu.solve()

        # viz.matplotlib.plot_boundary_conditions(simu)
        viz.matplotlib.plot(simu, "uy", title=f"{title} uy")
        # viz.matplotlib.plot(simu, "Eyy")

        print(
            f"{title}: dy = {np.max(simu.result('uy')[simu.mesh.get_nodes_point(geoms.Point(L, 0))]):.3f}"
        )

    simulation(simu_inclusions, "inclusions")
    simulation(simu, "non hom")

    test_sym = np.linalg.norm(C_hom.T - C_hom) / np.linalg.norm(C_hom)

    if test_sym >= 1e-12 and test_sym <= 1e-3:
        C_hom = 1 / 2 * (C_hom.T + C_hom)

    material.set_c(C_hom, False)
    simulation(simu, "hom")

    # ax = viz.matplotlib.plot(simu, "uy")
    # viz.matplotlib.plot(simuInclusions, "uy", ax=ax)

    plt.show()
