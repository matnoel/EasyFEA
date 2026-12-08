# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


"""
DIC1
====

Performs digital image correlation analyses on images obtained experimentally in this scientific article: https://univ-eiffel.hal.science/hal-05115523.

The images were downloaded from `Recherche Data Gouv <https://doi.org/10.57745/NGOKFP>`_ and are distributed under the `Etalab Open License 2.0 <https://spdx.org/licenses/etalab-2.0.html>`_. For further details, see the `DATA_LICENSE.md <https://gitlab.univ-eiffel.fr/collaboration-msme-fcba/spruce-params/-/blob/V5.1/DATA_LICENSE.md?ref_type=tags>`_ file.

Further implementation details are available in my `PhD thesis <https://hal.univ-lorraine.fr/MSME_MECA/tel-04866760v1>`_ (Section 2, Chapter 2, written in French).
"""

import os
# sphinx_gallery_thumbnail_number = -2

import matplotlib.pyplot as plt
from PIL import Image  # matplotlib dependency
import numpy as np

from easyfea import viz, paths, models
from easyfea.simulations import Elastic, DIC
from easyfea.geoms import Circle, Domain


def Plot(simu: Elastic, result: str, img=None, title="", plotMesh=True):
    ax = viz.matplotlib.init_axes()
    if img is not None:
        ax.imshow(img, cmap="gray")
    viz.matplotlib.plot(simu, result, title=title, plot_mesh=plotMesh, ax=ax)


if __name__ == "__main__":
    # ----------------------------------------------
    # Config
    # ----------------------------------------------

    useRegularization = True

    imagesDir = paths.join(paths.dirname(), "_images1")

    # ----------------------------------------------
    # Load images
    # ----------------------------------------------

    images = [
        paths.join(imagesDir, image)
        for image in sorted(os.listdir(imagesDir))
        if image.endswith(".png")
    ]

    imgRef = np.asarray(Image.open(images[0]), dtype=int)

    ax = viz.matplotlib.init_axes()
    ax.imshow(imgRef, cmap="gray")

    # ----------------------------------------------
    # Create Mesh
    # ----------------------------------------------

    imgScale = 0.11479591836734694  # mm/px

    x0, y0 = 35, 25
    x1, y1 = 423, 814
    meshSize = (x1 - x0) / 10
    contour = Domain((x0, y0), (x1, y1), meshSize)
    viz.matplotlib.plot_geoms(contour, ax=ax)

    xC, yC, radius = DIC.get_circle(imgRef, 30.0, [(150, 350), (350, 500)])
    circle = Circle((xC, yC), 2 * radius, meshSize)
    viz.matplotlib.plot_geoms(circle, ax=ax)

    mesh = contour.mesh_2d([circle])

    viz.matplotlib.plot_mesh(mesh, alpha=0, edgecolor="black", ax=ax)
    ax.legend()

    # ----------------------------------------------
    # Conduct DIC analyses
    # ----------------------------------------------

    lr = int(np.sqrt(0.25) * 8 * meshSize) if useRegularization else 0
    dic = DIC(mesh, imgRef, lr, verbosity=True)

    # Generate an elastic simulation to streamline the visualization of results.
    simu = Elastic(mesh, models.elastic.Isotropic(2, E=1, v=0.3))

    for image in images[1:]:
        imgStr = image.removeprefix(imagesDir)
        print(f"\n {imgStr}")
        img = np.asarray(Image.open(image), dtype=int)

        u = dic.solve(img)

        simu._set_dofs_values(simu.problem_type, u * imgScale)
        simu.save_iter()

        if image == images[-1]:
            Plot(simu, "ux", img, f"{imgStr} ux")
            Plot(simu, "uy", img, f"{imgStr} uy")
            Plot(simu, "Exx", img, f"{imgStr} Exx")

    plt.show()
