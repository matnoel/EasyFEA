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

from EasyFEA import terminal, Matplotlib, ElemType, Mesh, PyVista
from EasyFEA.geoms import Circle, CircleArc, Contour
from EasyFEA.fem import mesh_optim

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
    iterMax = 20  # Maximum number of iterations
    coef = 1 / 2  # Scaling coefficient for the optimization process

    # ----------------------------------------------
    # Mesh
    # ----------------------------------------------
    elemType = ElemType.TRI3
    mS = e / 3 * 10

    # face
    circle = Circle((0, 0), D, mS)

    # eyes
    theta = 45 * np.pi / 180
    sin = np.sin(theta)
    cos = np.cos(theta)
    eye1 = Circle((-r * sin, r * cos), e, mS)
    eye2 = Circle((r * sin, r * cos), e, mS)

    # happy smile
    s = (D * 0.6) / 2
    s1 = CircleArc((-s, 0), (s, 0), (0, 0), coef=-1, mesh_size=mS)
    s2 = CircleArc((s, 0), (s - e, 0), (s - e / 2, 0), coef=-1, mesh_size=mS)
    s3 = CircleArc((s - e, 0), (-s + e, 0), (0, 0), mesh_size=mS)
    s4 = CircleArc((-s + e, 0), (-s, 0), (-s + e / 2, 0), coef=-1, mesh_size=mS)
    happy = Contour([s1, s2, s3, s4])

    inclusions = [eye1, eye2, happy]

    def DoMesh(refineGeom=None) -> Mesh:
        """Function used for mesh generation"""
        return circle.mesh_2d(inclusions, elemType, [], [refineGeom])

    # Construct the initial mesh
    mesh = DoMesh()
    PyVista.Plot_Mesh(mesh).show()

    def Quality(mesh: Mesh) -> tuple[bool, np.ndarray]:
        """Converged once more than `ratio` of the elements reach `quality`; the error is the relative gap to it."""
        qual_e = mesh.get_quality(criteria, False)
        print(f"ratio = {np.mean(qual_e >= quality) * 100:.3f} %")
        return np.mean(qual_e >= quality) > ratio, np.abs(qual_e - quality) / quality

    mesh = mesh_optim(DoMesh, Quality, iterMax, coef)

    # ----------------------------------------------
    # Plot
    # ----------------------------------------------

    qual_e = mesh.get_quality(criteria, False)
    meshRatio = np.mean(qual_e >= quality)

    PyVista.Plot_Mesh(mesh).show()
    PyVista.Plot(
        mesh,
        qual_e,
        nodeValues=False,
        plotMesh=True,
        clim=(0, quality),
        cmap="viridis",
    ).show()

    axHist = Matplotlib.Init_Axes()

    axHist.hist(qual_e, 11, (0, 1))
    axHist.set_xlabel("quality")
    axHist.set_ylabel("elements")
    axHist.set_title(f"ratio = {meshRatio * 100:.3f} %")
    axHist.vlines([quality], [0], [meshRatio * mesh.num_elements], color="red")

    plt.show()
