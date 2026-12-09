# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Meshes several test packages build."""

from easyfea import ElemType, Mesh
from easyfea.geoms import Domain


def element_mesh(dim: int, elem_type: ElemType, layers: int = 1) -> Mesh:
    """Organised unit square or cube in `layers`² or `layers`³ cells, few elements to keep finite differences cheap."""
    contour = Domain((0, 0), (1, 1), 1 / layers)
    if dim == 2:
        return contour.create_mesh_2d([], elem_type, is_organised=True)
    return contour.create_mesh_extrusion(
        [],
        [0, 0, 1],
        [layers],
        elem_type,
        is_organised=True,
    )


def grid_mesh(elem_type: ElemType = ElemType.QUAD4) -> Mesh:
    """4 × 3 rectangle of unit cells."""
    contour = Domain((0, 0), (4, 3), 1.0)
    return contour.create_mesh_2d([], elem_type, is_organised=True)


def slab_mesh() -> Mesh:
    """4 × 3 × 2 box of unit HEXA8 cells."""
    contour = Domain((0, 0), (4, 3), 1.0)
    return contour.create_mesh_extrusion(
        [],
        (0, 0, 2),
        [2],
        ElemType.HEXA8,
        is_organised=True,
    )


def quads_beside_tris(quad: ElemType, tri: ElemType) -> Mesh:
    """Organised quads on [0, 1]², unorganised triangles on [1, 2] × [0, 1], one group each."""
    left = Domain((0, 0), (1, 1), 0.25)
    right = Domain((1, 0), (2, 1), 0.25)
    quads = left.create_mesh_2d([], quad, is_organised=True)
    tris = right.create_mesh_2d([], tri)
    return Mesh.merge([quads, tris])
