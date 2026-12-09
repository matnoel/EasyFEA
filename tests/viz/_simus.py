# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from easyfea import ElemType, Mesh
from easyfea.fem import GroupElemFactory
from easyfea.geoms import Domain

L = 2
H = 1


def far_meshes() -> tuple[Mesh, Mesh]:
    """A 10-wide cube at the origin and a 1-wide one at 20."""
    big = Domain((0, 0), (10, 10), 2.0)
    small = Domain((20, 20), (21, 21), 1.0)
    mesh_big = big.create_mesh_extrusion([], [0, 0, 10], [2], ElemType.TETRA4)
    mesh_small = small.create_mesh_extrusion([], [0, 0, 1], [1], ElemType.TETRA4)
    return mesh_big, mesh_small


def untagged(mesh: Mesh) -> Mesh:
    """`mesh`'s main group alone, rebuilt without any tag."""
    group_elem = mesh.group_elem
    rebuilt = GroupElemFactory.create(
        group_elem.elem_type, group_elem.connect, group_elem.coord
    )
    return Mesh({rebuilt.elem_type: rebuilt})


def element_tags(mesh: Mesh) -> list[str]:
    """Element tags holding at least one element, over every group."""
    return [
        tag
        for group_elem in mesh.dict_group_elem.values()
        for tag in group_elem.element_tags
        if len(group_elem.get_elements_tag(tag)) > 0
    ]
