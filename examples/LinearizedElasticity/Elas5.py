# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Elas5
=====

A cylindrical conduit exposed to uniform pressure.
"""

import matplotlib.pyplot as plt
import numpy as np

from easyfea import terminal, viz, models, ElemType, simulations
from easyfea.geoms import Point, Line, Circle, CircleArc, Contour

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    dim = 2
    is_symmetric = True
    open_crack = True

    # geom
    r = 10
    e = 5
    thickness = 100

    # load
    sig = 5  # bar
    sig *= 1e-1  # 1 bar = 0.1 MPa

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    mesh_size = e / 5

    center = Point()
    if is_symmetric:
        p1 = Point(r, 0)
        p2 = Point(e + r, 0)
        p3 = Point(0, e + r)
        p4 = Point(0, r)

        line1 = Line(p1, p2, mesh_size)
        line2 = CircleArc(p2, p3, center, mesh_size=mesh_size)
        line3 = Line(p3, p4, mesh_size)
        line4 = CircleArc(p4, p1, center, mesh_size=mesh_size)

        contour = Contour([line1, line2, line3, line4])
        inclusions = []
    else:
        contour = Circle(center, (r + e) * 2, mesh_size)
        inclusions = [Circle(center, 2 * r, mesh_size)]

    extrude = [0, 0, -thickness]

    crack_len = e / 4
    p = r + e / 2
    alpha = np.pi / 3
    pc1 = Point(
        (p - crack_len / 2) * np.cos(alpha), (p - crack_len / 2) * np.sin(alpha)
    )
    pc2 = Point(
        (p + crack_len / 2) * np.cos(alpha), (p + crack_len / 2) * np.sin(alpha)
    )

    if dim == 2:
        crack = Line(pc1, pc2, mesh_size / 6, is_open=open_crack)
        mesh = contour.create_mesh_2d(
            inclusions, elem_type=ElemType.TRI6, cracks=[crack]
        )
    else:
        pc3 = pc2.copy()
        pc3.translate(*extrude)
        pc4 = pc1.copy()
        pc4.translate(*extrude)
        l1 = Line(pc1, pc2, mesh_size / 6, is_open=open_crack)
        l2 = Line(pc2, pc3, mesh_size / 6)
        l3 = Line(pc3, pc4, mesh_size / 6, is_open=open_crack)
        l4 = Line(pc4, pc1, mesh_size / 6)
        crack = Contour([l1, l2, l3, l4], is_open=open_crack)
        mesh = contour.create_mesh_extrusion(
            inclusions, extrude, [], ElemType.TETRA4, cracks=[crack]
        )

    # ----------------------------------------------
    # Simulation
    # ----------------------------------------------
    material = models.elastic.Isotropic(
        dim, E=210000, v=0.3, plane_stress=False, thickness=thickness
    )
    simu = simulations.Elastic(mesh, material)

    if is_symmetric:
        nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
        nodes_y0 = mesh.get_nodes_where(lambda x, y, z: y == 0)
        simu.add_dirichlet(nodes_x0, [0], ["x"])
        simu.add_dirichlet(nodes_y0, [0], ["y"])

    nodes_load = mesh.get_nodes_cylinder(Circle(center, r * 2), direction=extrude)

    if dim == 2 and not is_symmetric:
        sig *= -1

    simu.add_pressure_load(nodes_load, sig)

    simu.solve()
    simu.save_iter()

    # ----------------------------------------------
    # Results
    # ----------------------------------------------
    factor_def = r / 5 / simu.get_result("displacement_norm").max()

    viz.matplotlib.plot_mesh(simu, deform_factor=factor_def)
    viz.matplotlib.plot_boundary_conditions(simu)
    viz.matplotlib.plot(simu, "ux", num_colors=10, at_nodes=True)
    viz.matplotlib.plot(simu, "uy", num_colors=10, at_nodes=True)
    viz.matplotlib.plot(
        simu,
        "Svm",
        num_colors=10,
        at_nodes=True,
        deform_factor=factor_def,
        plot_mesh=True,
    )

    print(simu)

    # viz.pyvista.plot_boundary_conditions(simu).show()

    plt.show()
