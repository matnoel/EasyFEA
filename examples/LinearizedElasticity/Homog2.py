# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Homog2
======

Perform homogenization on several RVE.
"""

# sphinx_gallery_thumbnail_number = -1

import matplotlib.pyplot as plt
import numpy as np

from easyfea import terminal, viz, models, ElemType, simulations
from easyfea.geoms import Point, Points, Line
from easyfea.fem import FeArray, MatrixType

from Homog1 import compute_ukl, plot_paired_nodes

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # use Periodic boundary conditions ?
    use_pbc = True

    geom = "D666"  # hexagon
    # geom = "D2"  # rectangle
    # geom = "D6"

    hollow_inclusion = True

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    N = 5
    elem_type = ElemType.TRI6

    if geom == "D666":
        a = 1
        R = 2 * a / np.sqrt(3)
        r = R / np.sqrt(2) / 2
        phi = np.pi / 6

        cos_phi = np.cos(phi)
        sin_phi = np.sin(phi)

        # Create the contour geometrie
        p0 = Point(0, R)
        p1 = Point(-cos_phi * R, sin_phi * R)
        p2 = Point(-cos_phi * R, -sin_phi * R)
        p3 = Point(0, -R)
        p4 = Point(cos_phi * R, -sin_phi * R)
        p5 = Point(cos_phi * R, sin_phi * R)
        # edge length and area
        s = Line(p0, p1).length
        area = 3 * np.sqrt(3) / 2 * s**2

        contour = Points([p0, p1, p2, p3, p4, p5], s / N)
        corners = contour.points

        # Create the inclusion
        p6 = Point(0, (R - r))
        p7 = Point(-cos_phi * (R - r), sin_phi * (R - r))
        p8 = Point(-cos_phi * (R - r), -sin_phi * (R - r))
        p9 = Point(0, -(R - r))
        p10 = Point(cos_phi * (R - r), -sin_phi * (R - r))
        p11 = Point(cos_phi * (R - r), sin_phi * (R - r))
        inclusions = [Points([p6, p7, p8, p9, p10, p11], s / N, not hollow_inclusion)]

    elif geom == "D2":
        a = 1  # width
        b = 1.4  # height
        e = 1 / 10  # thickness
        area = a * b
        mesh_size = e / N * 2

        # Create the contour geometry
        p0 = Point(-a / 2, b / 2)
        p1 = Point(-a / 2, -b / 2)
        p2 = Point(a / 2, -b / 2)
        p3 = Point(a / 2, b / 2)
        contour = Points([p0, p1, p2, p3], mesh_size)
        corners = contour.points

        # Create the inclusion geometry
        p4 = p0 + [e, -e]
        p5 = p1 + [e, e]
        p6 = p2 + [-e, e]
        p7 = p3 + [-e, -e]
        inclusions = [Points([p4, p5, p6, p7], mesh_size, hollow_inclusion)]

    elif geom == "D6":
        a = 1  # height
        b = 2  # width
        c = np.sqrt(a**2 + b**2)

        e = b / 10  # thickness
        l1 = b / 2

        area = a * b

        theta = np.arctan(a / b)
        alpha = (np.pi / 2 - theta) / 2
        cos_alpha = np.cos(alpha)
        sin_alpha = np.sin(alpha)
        phi = np.pi / 3
        cos_phi = np.cos(phi)
        sin_phi = np.sin(phi)

        l2 = (b - l1 * sin_alpha) / 2
        hx = e / cos_phi / 4
        hy = e / sin_phi / 4

        # symmetry functions
        def sym_x(point: Point) -> Point:
            return Point(-point.x, point.y)

        def sym_y(point: Point) -> Point:
            return Point(point.x, -point.y)

        # points in the non-rotated base
        p0 = Point(
            l1 / 2 + l2 * cos_phi + e / 2 * cos_alpha, l2 * sin_phi - e / 2 * sin_alpha
        )
        p1 = p0 + [-e * cos_alpha, e * sin_alpha]
        p2 = Point(l1 / 2 - hy, hx)
        p3 = sym_x(p2)
        p4 = sym_x(p1)
        p5 = sym_x(p0)
        p6 = Point(-l1 / 2 - np.sqrt(hx**2 + hy**2))
        p7 = sym_y(p5)
        p8 = sym_y(p4)
        p9 = sym_y(p3)
        p10 = sym_y(p2)
        p11 = sym_y(p1)
        p12 = sym_y(p0)
        p13 = sym_x(p6)

        # do some tests to check if the geometry has been created correctly
        t1 = Line(p2, p10).length
        t2 = Line(p2, p13).length
        t3 = Line(p10, p13).length
        assert (
            np.abs(e - (t1 + t2 + t3) / 3) / e <= 1e-12
        )  # check that t1 = t2 = t3 = e
        t4 = Line(p0, p1).length
        assert np.abs(t4 - e) / e <= 1e-12  # check that t4 = e

        alpha = -alpha
        rot = np.array(
            [
                [np.cos(alpha), -np.sin(alpha), 0],
                [np.sin(alpha), np.cos(alpha), 0],
                [0, 0, 1],
            ]
        )

        rotate_points = []
        ax = viz.matplotlib.init_axes()
        for p, point in enumerate(
            [p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13]
        ):
            assert isinstance(point, Point)

            new_coord = rot @ point.coord

            ax.scatter(*new_coord[:2], c="black")
            ax.text(*new_coord[:2], f"p{p}", c="black")

            rotate_points.append(Point(*new_coord))

        corners = [rotate_points[p] for p in [0, 1, 4, 5, 7, 8, 11, 12]]

        hollow_inclusion = True  # dont change

        contour = Points(rotate_points, e / N * 2)

        inclusions = []

    else:
        raise Exception("Unknown geom")

    mesh = contour.create_mesh_2d(inclusions, elem_type)

    viz.matplotlib.plot_mesh(mesh, title="RVE")
    # viz.matplotlib.plot_tags(mesh)

    nodes_matrix = mesh.get_nodes_tags(["S0"])
    elements_matrix = mesh.get_elements_nodes(nodes_matrix)

    if not hollow_inclusion:
        nodes_inclusion = mesh.get_nodes_tags(["S1"])
        elements_inclusion = mesh.get_elements_nodes(nodes_inclusion)

    num_corners = len(corners)
    num_edges = num_corners // 2

    if use_pbc:
        nodes_kubc = mesh.get_nodes_point(corners)
        paired_nodes = plot_paired_nodes(mesh, nodes_kubc)
    else:
        nodes_kubc = mesh.get_nodes_tags([f"L{i}" for i in range(6)])
        paired_nodes = None

    # ----------------------------------------------
    # Material and simulation
    # ----------------------------------------------
    E = np.ones(mesh.num_elements) * 70 * 1e9
    v = np.ones(mesh.num_elements) * 0.45

    if not hollow_inclusion:
        E[elements_inclusion] = 200 * 1e9
        v[elements_inclusion] = 0.3

    viz.matplotlib.plot(mesh, E * 1e-9, at_nodes=False, title="E [GPa]")
    viz.matplotlib.plot(mesh, v, at_nodes=False, title="v")

    material = models.elastic.Isotropic(2, E, v, plane_stress=False)

    simu = simulations.Elastic(mesh, material)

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

    print(f"c1111 = {C_hom[0, 0]}")
    print(f"c1122 = {C_hom[0, 1]}")
    print(f"c1212 = {C_hom[2, 2] / 2}")

    plt.show()
