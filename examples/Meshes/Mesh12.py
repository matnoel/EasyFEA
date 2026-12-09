# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Mesh12
======

Meshing of a part designed by cad software.
"""

from easyfea import terminal, paths, Mesher, ElemType, viz

if __name__ == "__main__":
    terminal.clear()

    parts_dir = paths.join(paths.dirname(n=2), "_parts")

    stp = paths.join(parts_dir, "beam.stp")
    mesh_stp = Mesher().create_mesh_from_part(stp, 3, 13 / 5, ElemType.TETRA4)

    igs = paths.join(parts_dir, "beam.igs")
    mesh_igs = Mesher().create_mesh_from_part(igs, 3, 13 / 5, ElemType.TETRA10)
    # An igs file will provide a contour mesh only.

    pltr1 = viz.pyvista.plot_mesh(mesh_stp)
    pltr1.add_title("beam.stp")
    pltr1.show()

    pltr2 = viz.pyvista.plot_mesh(mesh_igs)
    pltr2.add_title("beam.igs")
    pltr2.show()
