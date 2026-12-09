# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Mesh8
=====

Meshing of a grooved 3D part with calculation of element quality.
"""

import numpy as np
import gmsh

from easyfea import terminal, Mesher, ElemType, viz
from easyfea.geoms import Point, Circle, Points

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Geom
    # ----------------------------------------------
    R = 10
    e = 2
    r = R - e
    h = R * 2 / 3

    mesh_size = e / 3

    center = Point()

    circle_ext = Circle(center, R * 2, mesh_size)
    circle_int = Circle(center, r * 2, mesh_size)

    use_fillet = not circle_int.is_filled
    add_cylinder = True
    add_box = True
    add_revolve = True

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------

    mesher = Mesher(False, False)
    # dim, elem_type = 2, ElemType.TRI3
    dim, elem_type = 3, ElemType.TETRA4

    factory = mesher._factory

    surfaces = mesher._create_surfaces(circle_ext, [circle_int])[0]
    mesher._extrude(surfaces, [0, 0, R], elem_type)
    vol1 = factory.getEntities(3)

    mesher._synchronize()

    if use_fillet:
        surfs = gmsh.model.getBoundary(vol1)
        lines = gmsh.model.getBoundary(surfs, False)
        gmsh.model.occ.fillet([vol1[0][1]], [abs(line[1]) for line in lines], [e / 3])

    if add_cylinder:
        cylinder = factory.addCylinder(R + e, 0, h, -2 * R - e, 0, 0, e)
        factory.cut(vol1, [(3, cylinder)])

    if add_box:
        box = factory.addBox(-R / 4, -R - e, R / 2, R / 2, 2 * R + e, R / 2)
        factory.cut(factory.getEntities(3), [(3, box)])

    if add_revolve:
        p1 = Point(R - e / 2, 0, e, r=e / 4)
        p2 = Point(R, 0, e)
        p3 = Point(R, 0, e * 4)
        p4 = Point(R - e / 2, 0, e * 4, r=e / 4)
        contour = Points([p1, p2, p3, p4])
        surf = mesher._create_surfaces(contour, [])[0][0]

        rev1 = factory.revolve([(2, surf)], 0, 0, 0, 0, 0, R, np.pi)
        rev2 = factory.revolve([(2, surf)], 0, 0, 0, 0, 0, R, -np.pi)
        factory.cut(factory.getEntities(3), [rev1[1], rev2[1]])

    mesher._synchronize()

    if mesh_size > 0:
        mesher.set_mesh_size(mesh_size)

    mesher._set_physical_groups(
        set_points=False, set_lines=True, set_surfaces=True, set_volumes=False
    )

    mesher._generate_mesh(dim, elem_type)

    mesh = mesher._get_mesh()

    # ----------------------------------------------
    # Plot
    # ----------------------------------------------

    print(mesh)

    if dim == 3:
        print(f"volume = {mesh.volume:.3f}")

    plotter = viz.pyvista._get_plotter(shape=(1, 2))

    viz.pyvista.plot_mesh(mesh, plotter=plotter)

    plotter.subplot(0, 1)
    plotter.add_title("aspect ratio")
    qual = mesh.get_quality()
    viz.pyvista.plot_elements(mesh, dim_elem=1, plotter=plotter, color="k")
    viz.pyvista.plot(
        mesh,
        qual,
        at_nodes=False,
        cmap="viridis",
        clim=(0, 1),
        plot_mesh=True,
        plotter=plotter,
    ).show()
