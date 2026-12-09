# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Mesh10
======

Simplified turbine mesh with data extraction in matlab.
"""

import matplotlib.pyplot as plt
import numpy as np

from easyfea import terminal, paths, Mesher, ElemType, viz
from easyfea.geoms import Point, Points, Contour, CircleArc, Line

import scipy.io

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Contour
    # ----------------------------------------------

    # outputs
    folder = paths.results_dir()
    add_cylinder = True
    repeat = False

    # geom
    angle_rev = 2 * np.pi / 20  # rad
    save_to_matlab = False

    # mesh
    N = 4  # elements in the blade length L
    elem_type = ElemType.PRISM6
    mesher = Mesher(False, True, True)
    factory = mesher._factory

    # ----------------------------------------------
    # Geom
    # ----------------------------------------------

    L = 2
    t = 0.3
    H1 = 5
    c1 = 1
    H2 = 5
    c2 = 2
    H3 = 5
    c3 = 2
    R = 5
    e = 1

    rot = 15
    coef_rot = rot / (H1 + H2 + H3)  # deg
    rot0 = 0
    rot1 = H1 * coef_rot
    rot2 = (H1 + H2) * coef_rot - rot1
    rot3 = (H1 + H2 + H3) * coef_rot - rot2
    assert t < R

    mesh_size = L / N

    vols: list[tuple[Contour, Contour]] = []

    def blade_section(
        length: float, t: float, center: np.ndarray, angle=0.0, R: float = 0.0
    ):
        """Create a blade section

        Parameters
        ----------
        length : float
            blade length
        t : float
            blade thickness
        center : np.ndarray
            center of mass for the blade section
        angle : float, optional
            rotation in deg along z axis (0,0,1), by default 0.0
        R : float, optional
            radius used to project on the cylinder, by default 0.0

        Returns
        -------
        Contour
            created contour
        """

        # crete points coordinates
        n = 11
        y = np.linspace(0, length, n)
        y = np.append(y, y[::-1])

        mat = np.array(
            [[0, 0, 1], [(length / 2) ** 2, length / 2, 1], [length**2, length, 1]]
        )
        a, b, c = tuple(np.linalg.inv(mat) @ [0, -t / 2, 0])
        x: np.ndarray = a * y**2 + b * y + c

        x[y.size // 2 :] *= -1

        z = np.zeros_like(y)

        coord = np.array([x, y, z]).T

        # first center the surface on (0,0,0) to do the rotation
        coord = coord - np.array([0, length / 2, 0])

        # rotate along z axis
        rot = angle * np.pi / 180
        rot_mat = np.array(
            [[np.cos(rot), -np.sin(rot), 0], [np.sin(rot), np.cos(rot), 0], [0, 0, 1]]
        )
        coord = coord @ rot_mat

        # project on R radius the z coordinates
        if R != 0:
            coord[:, 2] = -(R - np.sqrt(R**2 - coord[:, 0] ** 2))

        # center the surface
        coord += center

        # create points
        points = [Point(*co) for co in coord]

        # split points in 4 groups to construct 4 points list
        split1, split2 = np.reshape(points, (2, -1))

        idx_m = len(split1) // 2
        spline1 = Points(split1[: idx_m + 1], mesh_size)
        spline2 = Points(split1[idx_m:], mesh_size)
        spline3 = Points(split2[: idx_m + 1], mesh_size)
        spline4 = Points(split2[idx_m:], mesh_size)

        # construct contour
        contour = Contour([spline1, spline2, spline3, spline4])

        # contour.Plot()

        return contour, np.asarray(coord)

    def cylinder(
        R, angle_rev: float, coord: np.ndarray, y1: float
    ) -> tuple[Contour, Contour]:
        s = np.sin(angle_rev / 2)
        c = np.cos(angle_rev / 2)

        P1 = Point(-s * R, coord[0, 1], c * R)
        P2 = Point(*coord[0])
        P3 = Point(s * R, P2.y, c * R)
        P4 = Point(s * R, y1, c * R)
        P5 = Point(P2.x, y1, P2.z)
        P6 = Point(-s * R, y1, c * R)

        C1 = Point(y=P2.y)
        C2 = Point(y=y1)

        L1_l = CircleArc(P1, P2, C1, mesh_size=mesh_size)
        L2_l = Line(P2, P5, mesh_size)
        L3_l = CircleArc(P5, P6, C2, mesh_size=mesh_size)
        L4_l = Line(P6, P1, mesh_size)

        contour_l = Contour([L1_l, L2_l, L3_l, L4_l])

        L1_r = CircleArc(P2, P3, C1, mesh_size=mesh_size)
        L2_r = Line(P3, P4, mesh_size)
        L3_r = CircleArc(P4, P5, C2, mesh_size=mesh_size)
        L4_r = Line(P5, P2, mesh_size)

        contour_r = Contour([L1_r, L2_r, L3_r, L4_r])

        return contour_l, contour_r

    def cylinder_blade(R, angle_rev: float, coord: np.ndarray) -> Contour:
        s = np.sin(angle_rev / 2)
        c = np.cos(angle_rev / 2)

        y0 = coord[0, 1]
        y1 = coord[-1, 1]

        P1 = Point(-s * R, y0, c * R)
        P2 = Point(*coord[0])
        P3 = Point(*coord[-1])
        P4 = Point(-s * R, y1, c * R)

        C1 = Point(0, y0, 0)
        C2 = Point(0, y1, 0)

        L1 = CircleArc(P1, P2, C1, mesh_size=mesh_size)
        L2 = Points([Point(*co) for co in coord], mesh_size)
        L3 = CircleArc(P3, P4, C2, mesh_size=mesh_size)
        L4 = Line(P4, P1, mesh_size)

        contour = Contour([L1, L2, L3, L4])

        return contour

    def link_everyone(
        vols: list[tuple[Contour, Contour, list[int]]], rot=0.0
    ) -> list[tuple]:
        """contour1, contour2, num_layers, num_elems
        return created entities"""
        all_entities = []
        for vol in vols:
            contour1, contour2, num_layers, num_elems = vol
            contour1 = contour1.copy()
            contour1.rotate(rot, direction=(0, 1, 0))
            contour2 = contour2.copy()
            contour2.rotate(rot, direction=(0, 1, 0))
            ents = mesher._link_contours(
                contour1, contour2, elem_type, num_layers, num_elems
            )

            all_entities.extend(ents)

        return all_entities

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    blade_inf, coord_inf = blade_section(L, t, (0, 0, R), rot0, R)  # blade in z = R
    blade_sup, coord_sup = blade_section(
        L, t, (0, 0, R + e), rot0, R + e
    )  # blade in z = R+e

    coord_inf_l, coord_inf_r = np.reshape(coord_inf, (2, -1, 3))
    coord_sup_l, coord_sup_r = np.reshape(coord_sup, (2, -1, 3))

    blade1, __ = blade_section(L * c1, t, (0, -(c1 * L - L) / 2, R + e + H1), rot1)
    blade2, __ = blade_section(L * c2, t, (0, -(c2 * L - L) / 2, R + e + H1 + H2), rot2)
    blade3, __ = blade_section(
        L * c3, t, (0, -(c3 * L - L) / 2, R + e + H1 + H2 + H3), rot3
    )

    elems = [N / 2] * 4  # number of elements for each lines for blades

    # contour1, contour2, nLayers, numElems
    vols.append((blade_inf, blade_sup, e / mesh_size, elems))
    vols.append((blade_sup, blade1, H1 / mesh_size, elems))
    vols.append((blade1, blade2, H2 / mesh_size, elems))
    vols.append((blade2, blade3, H3 / mesh_size, elems))

    if add_cylinder:
        elems = [N, L / 2 / mesh_size] * 2

        # cylinder y=-L
        cylin_inf1_l, cylin_inf1_r = cylinder(R, angle_rev, coord_inf_l, -L)
        cylin_sup1_l, cylin_sup1_r = cylinder(R + e, angle_rev, coord_sup_l, -L)

        vols.append((cylin_inf1_l, cylin_sup1_l, e / mesh_size, elems))
        vols.append((cylin_inf1_r, cylin_sup1_r, e / mesh_size, elems))

        # cylinder y=L
        cylin_inf2_l, cylin_inf2_r = cylinder(R, angle_rev, coord_inf_r, L)
        cylin_sup2_l, cylin_sup2_r = cylinder(R + e, angle_rev, coord_sup_r, L)
        vols.append((cylin_inf2_l, cylin_sup2_l, e / mesh_size, elems))
        vols.append((cylin_inf2_r, cylin_sup2_r, e / mesh_size, elems))

        elems = [N] * 4
        # cylinder blade left
        coord_inf_l = coord_inf[: coord_inf.shape[0] // 2]
        coord_supf_l = coord_sup[: coord_sup.shape[0] // 2]
        contour_inf = cylinder_blade(R, angle_rev, coord_inf_l)
        contour_sup = cylinder_blade(R + e, angle_rev, coord_supf_l)

        # cylinder blade right
        coord_inf_r = coord_inf[coord_inf.shape[0] // 2 :]
        coord_supf_r = coord_sup[coord_sup.shape[0] // 2 :]
        contour_inf_c = cylinder_blade(R, -angle_rev, coord_inf_r[::-1])
        contour_sup_c = cylinder_blade(R + e, -angle_rev, coord_supf_r[::-1])

        vols.append((contour_inf, contour_sup, e / mesh_size, elems))
        vols.append((contour_inf_c, contour_sup_c, e / mesh_size, elems))

    # axGeom = viz.matplotlib.init_Axes(3)
    # axGeom.axis('off')
    # for v, vol in enumerate(vols):
    #     color = 'blue'
    #     vol[0].Plot(axGeom, color=color)
    #     vol[1].Plot(axGeom, color=color)
    #     # ax.legend()

    first_part = link_everyone(vols)

    mesher._set_mesh_algorithm(elem_type)

    # mesher._synchronize()
    # parts = factory.getEntities()

    if repeat:
        na = int(np.pi * 2 / angle_rev)

        for i in range(na - 1):
            print(f"{(i + 1) / (na - 1) * 100:2.0f} %")
            link_everyone(vols, angle_rev * (i + 1) * 180 / np.pi)

            # # dont work
            # partsC = factory.copy(parts)
            # factory.rotate(partsC, 0,0,0,0,0,1, angle_rev*(i+1))

    mesher._mesh_generate(3, elem_type, path=paths.join(folder, "blade.msh"))

    mesh = mesher._mesh_get_mesh()

    nodes_circle = mesh.get_nodes_conditions(
        lambda x, y, z: np.sqrt(x**2 + z**2) <= R + 1e-2
    )
    nodes_upper = mesh.get_nodes_conditions(
        lambda x, y, z: z >= mesh.coord[:, 2].max() - 1e-2
    )

    nodes_blades = mesh.get_nodes_conditions(
        lambda x, y, z: np.sqrt(x**2 + z**2) >= R + e + 1e-1
    )
    nodes_cyl = mesh.get_nodes_conditions(lambda x, y, z: np.sqrt(x**2 + z**2) <= R + e)

    mesh.set_tag(nodes_circle, "blades")
    mesh.set_tag(nodes_cyl, "cylindre")

    if save_to_matlab:
        mat_file = paths.join(folder, "blade.mat")
        msh = {
            "connect": np.asarray(mesh.connect + 1, dtype=float),
            "coord": mesh.coord,
            "bladesNodes": np.asarray(nodes_blades + 1, dtype=float),
            "bladesElems": np.asarray(
                mesh.get_elements_nodes(nodes_blades) + 1, dtype=float
            ),
            "cylindreNodes": np.asarray(nodes_cyl + 1, dtype=float),
            "cylindreElems": np.asarray(
                mesh.get_elements_nodes(nodes_cyl) + 1, dtype=float
            ),
        }
        scipy.io.savemat(mat_file, msh)

    # ----------------------------------------------
    # Plot
    # ----------------------------------------------

    viz.pyvista.plot_mesh(mesh).show()

    qual = mesh.get_quality("aspect")
    viz.pyvista.plot(
        mesh,
        qual,
        at_nodes=False,
        plot_mesh=True,
        cmap="viridis",
        clim=(0, 1),
        num_colors=11,
    ).show()

    plt.show()
