# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
MeshOptim0
==========

Optimization of a happy mesh with quality criteria.
"""

# sphinx_gallery_thumbnail_number = 2

import matplotlib.pyplot as plt
import numpy as np

from easyfea import terminal, viz, ElemType, Mesh
from easyfea.geoms import Circle, CircleArc, Contour
from easyfea.fem import optimize_mesh

if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    # geom
    D = 1
    r = D * 1 / 4
    e = 0.1
    b = D * 0.1

    # criteria
    criteria = "aspect"
    quality = 0.8  # lower bound of the target quality
    ratio = 0.6  # the ratio of mesh elements that must satisfy the target
    iter_max = 20  # Maximum number of iterations
    coef = 1 / 2  # Scaling coefficient for the optimization process

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    elem_type = ElemType.TRI3
    mesh_size = e / 3 * 10

    # face
    circle = Circle((0, 0), D, mesh_size)

    # eyes
    theta = 45 * np.pi / 180
    sin = np.sin(theta)
    cos = np.cos(theta)
    eye1 = Circle((-r * sin, r * cos), e, mesh_size)
    eye2 = Circle((r * sin, r * cos), e, mesh_size)

    # happy smile
    s = (D * 0.6) / 2
    s1 = CircleArc((-s, 0), (s, 0), (0, 0), coef=-1, mesh_size=mesh_size)
    s2 = CircleArc((s, 0), (s - e, 0), (s - e / 2, 0), coef=-1, mesh_size=mesh_size)
    s3 = CircleArc((s - e, 0), (-s + e, 0), (0, 0), mesh_size=mesh_size)
    s4 = CircleArc((-s + e, 0), (-s, 0), (-s + e / 2, 0), coef=-1, mesh_size=mesh_size)
    happy = Contour([s1, s2, s3, s4])

    inclusions = [eye1, eye2, happy]

    def do_mesh(refine_geom=None) -> Mesh:
        """Function used for mesh generation"""
        return circle.create_mesh_2d(inclusions, elem_type, [], [refine_geom])

    # Construct the initial mesh
    mesh = do_mesh()
    viz.pyvista.plot_mesh(mesh).show()

    def mesh_quality(mesh: Mesh) -> tuple[bool, np.ndarray]:
        """Converged once more than `ratio` of the elements reach `quality`; the error is the relative gap to it."""
        qual_e = mesh.get_quality(criteria, False)
        print(f"ratio = {np.mean(qual_e >= quality) * 100:.3f} %")
        return np.mean(qual_e >= quality) > ratio, np.abs(qual_e - quality) / quality

    mesh = optimize_mesh(do_mesh, mesh_quality, iter_max, coef)

    # ----------------------------------------------
    # Plot
    # ----------------------------------------------

    qual_e = mesh.get_quality(criteria, False)
    mesh_ratio = np.mean(qual_e >= quality)

    viz.pyvista.plot_mesh(mesh).show()
    viz.pyvista.plot(
        mesh,
        qual_e,
        at_nodes=False,
        plot_mesh=True,
        clim=(0, quality),
        cmap="viridis",
    ).show()

    ax_hist = viz.matplotlib.init_axes()

    ax_hist.hist(qual_e, 11, (0, 1))
    ax_hist.set_xlabel("quality")
    ax_hist.set_ylabel("elements")
    ax_hist.set_title(f"ratio = {mesh_ratio * 100:.3f} %")
    ax_hist.vlines([quality], [0], [mesh_ratio * mesh.num_elements], color="red")

    plt.show()
