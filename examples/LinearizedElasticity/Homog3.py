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

from Homog1 import Compute_ukl, Plot_Paired_Nodes

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------
    # use Periodic boundary conditions ?
    usePBC = True

    # geom
    L = 120  # mm
    h = 13
    b = 13

    # inclusions
    nL = 40  # number of inclusions following x
    nH = 4  # number of inclusions following y
    cL = L / (2 * nL)
    cH = h / (2 * nH)
    isFilled = False

    # model
    E = 210000
    v = 0.3

    # load
    load = 800

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    elemType = ElemType.TRI6
    meshSize = h / 10

    pt1 = geoms.Point()
    pt2 = geoms.Point(L, 0)
    pt3 = geoms.Point(L, h)
    pt4 = geoms.Point(0, h)

    domain = geoms.Domain(pt1, pt2, meshSize)

    inclusions = []
    for i in range(nL):
        x = cL + cL * (2 * i)
        for j in range(nH):
            y = cH + cH * (2 * j)

            ptd1 = geoms.Point(x - cL / 2, y - cH / 2)
            ptd2 = geoms.Point(x + cL / 2, y + cH / 2)

            inclusion = geoms.Domain(ptd1, ptd2, meshSize, isFilled)

            inclusions.append(inclusion)

    inclusion = geoms.Domain(ptd1, ptd2, meshSize)

    points = geoms.Points([pt1, pt2, pt3, pt4], meshSize)

    # mesh with inclusions
    mesh_inclusions = points.mesh_2d(inclusions, elemType)

    # mesh without inclusions
    mesh = points.mesh_2d([], elemType)

    ptI1 = geoms.Point(-cL, -cH)
    ptI2 = geoms.Point(cL, -cH)
    ptI3 = geoms.Point(cL, cH)
    ptI4 = geoms.Point(-cL, cH)

    pointsI = geoms.Points([ptI1, ptI2, ptI3, ptI4], meshSize / 4)

    mesh_RVE = pointsI.mesh_2d(
        [
            geoms.Domain(
                geoms.Point(-cL / 2, -cH / 2),
                geoms.Point(cL / 2, cH / 2),
                meshSize / 4,
                isFilled,
            )
        ],
        elemType,
    )
    area = 4 * cL * cH

    viz.matplotlib.plot_mesh(mesh_inclusions, title="non hom")
    viz.matplotlib.plot_mesh(mesh_RVE, title="RVE")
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
    testC = np.linalg.norm(material_inclsuion.C - material.C) / np.linalg.norm(
        material_inclsuion.C
    )
    assert testC < 1e-12, "the matrices are different"

    # ----------------------------------------------
    # Homogenization
    # ----------------------------------------------
    simu_inclusions = simulations.Elastic(mesh_inclusions, material_inclsuion)
    simu_VER = simulations.Elastic(mesh_RVE, material_inclsuion)
    simu = simulations.Elastic(mesh, material)

    r2 = np.sqrt(2)
    E11 = np.array([[1, 0], [0, 0]])
    E22 = np.array([[0, 0], [0, 1]])
    E12 = np.array([[0, 1 / r2], [1 / r2, 0]])

    if usePBC:
        nodes_kubc = mesh_RVE.nodes_tags(["P0", "P1", "P2", "P3"])
        paired_nodes = Plot_Paired_Nodes(mesh_RVE, nodes_kubc)
    else:
        nodes_kubc = mesh_RVE.nodes_tags(["L0", "L1", "L2", "L3"])
        paired_nodes = None

    u11 = Compute_ukl(simu_VER, nodes_kubc, E11, paired_nodes)
    u22 = Compute_ukl(simu_VER, nodes_kubc, E22, paired_nodes)
    u12 = Compute_ukl(simu_VER, nodes_kubc, E12, paired_nodes, True)

    matrixType = MatrixType.MASS
    u_e = np.stack(
        [mesh_RVE.locates_sol_e(u) for u in (u11, u22, u12)], axis=-1
    )  # (Ne, nPe·dim, 3)

    groupElem = mesh_RVE.group_elem
    wJ_e_pg = groupElem.get_weighted_jacobian(matrixType)
    B_e_pg = groupElem.get_strain_matrix(matrixType)
    u_e_pg = FeArray.from_e(u_e, B_e_pg.shape[1])

    C_hom = (wJ_e_pg * CMandel @ B_e_pg @ u_e_pg).sum((0, 1)) / area

    # print(np.linalg.eigvals(C_hom))

    # ----------------------------------------------
    # Comparison
    # ----------------------------------------------
    def Simulation(simu: simulations._Simu, title=""):
        simu.bc_init()

        simu.add_dirichlet(simu.mesh.nodes_tags(["L3"]), [0, 0], ["x", "y"])
        simu.add_surf_load(simu.mesh.nodes_tags(["L1"]), [-load / (b * h)], ["y"])

        simu.solve()

        # viz.matplotlib.plot_boundary_conditions(simu)
        viz.matplotlib.plot(simu, "uy", title=f"{title} uy")
        # viz.matplotlib.plot(simu, "Eyy")

        print(
            f"{title}: dy = {np.max(simu.result('uy')[simu.mesh.nodes_point(geoms.Point(L, 0))]):.3f}"
        )

    Simulation(simu_inclusions, "inclusions")
    Simulation(simu, "non hom")

    testSym = np.linalg.norm(C_hom.T - C_hom) / np.linalg.norm(C_hom)

    if testSym >= 1e-12 and testSym <= 1e-3:
        C_hom = 1 / 2 * (C_hom.T + C_hom)

    material.set_c(C_hom, False)
    Simulation(simu, "hom")

    # ax = viz.matplotlib.plot(simu, "uy")
    # viz.matplotlib.plot(simuInclusions, "uy", ax=ax)

    plt.show()
