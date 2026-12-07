# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from EasyFEA import ElemType, Mesh
from EasyFEA.fem import GroupElemFactory
from EasyFEA.geoms import Domain

L = 2
H = 1


def far_meshes() -> tuple[Mesh, Mesh]:
    """A 10-wide cube at the origin and a 1-wide one at 20."""
    big = Domain((0, 0), (10, 10), 2.0)
    small = Domain((20, 20), (21, 21), 1.0)
    meshBig = big.mesh_extrude([], [0, 0, 10], [2], ElemType.TETRA4)
    meshSmall = small.mesh_extrude([], [0, 0, 1], [1], ElemType.TETRA4)
    return meshBig, meshSmall


def untagged(mesh: Mesh) -> Mesh:
    """`mesh`'s main group alone, rebuilt without any tag."""
    groupElem = mesh.group_elem
    rebuilt = GroupElemFactory.create(
        groupElem.elem_type, groupElem.connect, groupElem.coord
    )
    return Mesh({rebuilt.elem_type: rebuilt})


def element_tags(mesh: Mesh) -> list[str]:
    """Element tags holding at least one element, over every group."""
    return [
        tag
        for groupElem in mesh.dict_group_elem.values()
        for tag in groupElem.element_tags
        if len(groupElem.get_elements_tag(tag)) > 0
    ]
