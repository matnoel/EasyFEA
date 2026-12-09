# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Meshes several test packages build."""

import numpy as np

from EasyFEA import ElemType, Mesh
from EasyFEA.Geoms import Domain


def element_mesh(dim: int, elemType: ElemType, layers: int = 1) -> Mesh:
    """Organised unit square or cube in `layers`² or `layers`³ cells, few elements to keep finite differences cheap."""
    contour = Domain((0, 0), (1, 1), 1 / layers)
    if dim == 2:
        return contour.Mesh_2D([], elemType, isOrganised=True)
    return contour.Mesh_Extrude(
        [],
        [0, 0, 1],
        [layers],
        elemType,
        isOrganised=True,
    )


def grid_mesh(elemType: ElemType = ElemType.QUAD4) -> Mesh:
    """4 × 3 rectangle of unit cells."""
    contour = Domain((0, 0), (4, 3), 1.0)
    return contour.Mesh_2D([], elemType, isOrganised=True)


def slab_mesh() -> Mesh:
    """4 × 3 × 2 box of unit HEXA8 cells."""
    contour = Domain((0, 0), (4, 3), 1.0)
    return contour.Mesh_Extrude(
        [],
        (0, 0, 2),
        [2],
        ElemType.HEXA8,
        isOrganised=True,
    )


def quads_beside_tris(quad: ElemType, tri: ElemType) -> Mesh:
    """Organised quads on [0, 1]², unorganised triangles on [1, 2] × [0, 1], one group each."""
    left = Domain((0, 0), (1, 1), 0.25)
    right = Domain((1, 0), (2, 1), 0.25)
    quads = left.Mesh_2D([], quad, isOrganised=True)
    tris = right.Mesh_2D([], tri)
    return Mesh.Merge([quads, tris])


def shell_patch_mesh(elemType: ElemType = ElemType.QUAD4) -> Mesh:
    """2 × 2 QUAD4 (or 8 TRI3) patch of the square [0, 2]², its centre node moved off the grid, rotated and shifted into 3D: the shell elements are distorted and off every global plane."""
    mesh = Domain((0, 0), (2, 2), 1.0).Mesh_2D([], elemType, isOrganised=True)
    coord = mesh.coord.copy()
    centre = np.argmin(np.linalg.norm(coord - (1, 1, 0), axis=1))
    coord[centre, :2] = (1.2, 0.85)
    mesh.coord = coord @ SHELL_FRAME + (0.3, -0.2, 0.5)
    return mesh


SHELL_FRAME = np.array(
    [
        [0.36, 0.48, -0.8],
        [-0.8, 0.6, 0.0],
        [0.48, 0.64, 0.6],
    ]
)
"""Rows: the patch's in-plane axes and normal in the global axes (a rotation)."""
