# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""meshio bridge shared by Gmsh, Medit and Ensight (https://pypi.org/project/meshio/)."""

from __future__ import annotations
import re
from typing import Any, Iterable, TYPE_CHECKING
import numpy as np

from ..utilities import terminal, _types
from ..utilities._requires import create_requires_decorator
from ..fem._mesh import Mesh
from ..fem._utils import ElemType
from ..fem._group_elem import _GroupElem, GroupElemFactory
from ._vtk import (
    DICT_ELEMTYPE_TO_VTK,
    DICT_EASYFEA_TO_VTK_INDEXES,
    DICT_VTK_TO_EASYFEA_INDEXES,
)

if TYPE_CHECKING:
    import meshio

requires_meshio = create_requires_decorator("meshio")


DICT_ELEMTYPE_TO_MESHIO = {
    ElemType.POINT: "vertex",
    ElemType.SEG2: "line",
    ElemType.SEG3: "line3",
    ElemType.SEG4: "line4",
    ElemType.SEG5: "line5",
    ElemType.TRI3: "triangle",
    ElemType.TRI6: "triangle6",
    ElemType.TRI10: "triangle10",
    ElemType.TRI15: "triangle15",
    ElemType.QUAD4: "quad",
    ElemType.QUAD8: "quad8",
    ElemType.QUAD9: "quad9",
    ElemType.TETRA4: "tetra",
    ElemType.TETRA10: "tetra10",
    ElemType.HEXA8: "hexahedron",
    ElemType.HEXA20: "hexahedron20",
    ElemType.HEXA27: "hexahedron27",
    ElemType.PRISM6: "wedge",
    ElemType.PRISM15: "wedge15",
    ElemType.PRISM18: "wedge18",
}
"""ElemType: meshioType"""

DICT_MESHIO_TO_ELEMTYPE: dict[str, ElemType] = {
    meshio: elem_type for elem_type, meshio in DICT_ELEMTYPE_TO_MESHIO.items()
}
"""CellType: ElemType"""

DIM_TO_TAG_LETTER: dict[int, str] = {0: "P", 1: "L", 2: "S", 3: "V"}
"""Dimension: the letter Mesher._set_physical_groups prefixes its tag names with."""

TAG_LETTER_TO_DIM: dict[str, int] = {
    letter: dim for dim, letter in DIM_TO_TAG_LETTER.items()
}
"""Tag letter: dimension."""

_RE_MESHER_TAG = re.compile(rf"^([{''.join(TAG_LETTER_TO_DIM)}])(\d+)$")
"""Matches the tags Mesher creates, e.g. S3, so their number can be reused."""


def _sort_tags(tags: Iterable[str]) -> list[str]:
    """Sorts tags on the numbers they contain, so that V2 comes before V10."""

    def key(tag: str) -> list[tuple[int, Any]]:
        # the leading 0/1 keeps numbers comparable with numbers and text with text
        return [
            (0, int(part)) if part.isdigit() else (1, part)
            for part in re.split(r"(\d+)", tag)
            if part
        ]

    return sorted(tags, key=key)


def _get_dict_tags_converter(mesh: Mesh) -> dict[str, int]:
    """Maps every tag of the mesh to an integer, as formats holding only references need.

    A tag Mesher created, such as S3, keeps its own number, so the references already written to
    existing files stay the same and _set_tags rebuilds the very same name. Any other name is given
    a free number instead of having its digits stripped, which used to raise on a name without any.
    """

    assert isinstance(mesh, Mesh), "mesh must be a EasyFEA mesh!"

    tags = _sort_tags(
        {
            tag
            for group_elem in mesh.dict_group_elem.values()
            for tag in group_elem.node_tags
        }
    )

    dict_tags: dict[str, int] = {}
    used: set[int] = {0}  # 0 marks an untagged entity

    for tag in tags:
        match = _RE_MESHER_TAG.match(tag)
        if match:
            dict_tags[tag] = int(match.group(2))
            used.add(dict_tags[tag])

    value = 1
    for tag in tags:
        if tag in dict_tags:
            continue
        while value in used:
            value += 1
        dict_tags[tag] = value
        used.add(value)

    return dict_tags


def _get_field_data(
    mesh: Mesh, dict_tags_converter: dict[str, int]
) -> dict[str, _types.IntArray]:
    """Builds the meshio name/number/dimension table, which gmsh writes as $PhysicalNames."""

    field_data: dict[str, _types.IntArray] = {}

    for tag, value in dict_tags_converter.items():
        dims = {
            group_elem.dim
            for group_elem in mesh.dict_group_elem.values()
            if tag in group_elem._dict_elements_tags
        }
        match = _RE_MESHER_TAG.match(tag)
        if match:
            dim = TAG_LETTER_TO_DIM[match.group(1)]
        else:
            # the most specific group carrying the tag: a surface tag on a volume mesh is 2d
            dim = min(dims) if dims else mesh.dim
        field_data[tag] = np.array([value, dim], dtype=int)

    return field_data


# ----------------------------------------------
# EasyFEA to Meshio
# ----------------------------------------------


@requires_meshio
def _easyfea_to_meshio(
    mesh: Mesh,
    dict_tags_converter: dict[Any, int] | None = None,
    cell_type: str = "tags",
) -> meshio.Mesh:
    """Converts EasyFEA mesh to meshio format.

    Parameters
    ----------
    mesh : Mesh
        EasyFEA mesh object.
    dict_tags_converter : dict[Any, int], optional
        Dictionary converting tags to integers, by default {}
    cell_type : str, optional
        cell type to acces tags, by default "tags"

    Returns
    -------
    meshio.Mesh
        Converted meshio mesh object.
    """

    import meshio

    if dict_tags_converter is None:
        dict_tags_converter = {}
    assert isinstance(mesh, Mesh), "mesh must be a EasyFEA mesh!"

    cells_dict: dict[str, _types.IntArray] = {}

    list_elements: list[_types.IntArray] = []

    list_group_elem = list(mesh.dict_group_elem.values())

    # loop over the group elem in the mesh
    for group_elem in list_group_elem:
        elem_type = group_elem.elem_type

        # get meshio type
        meshio_type = DICT_ELEMTYPE_TO_MESHIO[elem_type]

        # get connectivity
        connect = group_elem.connect

        # reorder gmsh/easyfea idx to vtk indexes
        if elem_type in DICT_EASYFEA_TO_VTK_INDEXES:
            indexes = DICT_EASYFEA_TO_VTK_INDEXES[elem_type]
            connect = connect[:, indexes]

        # set cell dict
        cells_dict[meshio_type] = connect
        # get element tags, 0 marking an element belonging to no tag
        element_tags = np.zeros(group_elem.num_elements, dtype=int)

        # converts tags and make sure they are integers
        elements_tags = group_elem._dict_elements_tags
        for tag, val in dict_tags_converter.items():
            assert isinstance(val, int), "dict_tags_converter values must be integers."
            # elements, read from the group directly: get_elements_tag raises on a miss
            elements = elements_tags.get(tag)
            if elements is not None:
                element_tags[elements] = int(val)
        list_elements.append(element_tags)

    cell_data = {cell_type: list_elements}

    point_sets = _get_point_sets(list_group_elem)

    # import in meshio
    try:
        meshio_mesh = meshio.Mesh(
            mesh.coord,
            cells_dict,
            None,
            cell_data,
            field_data=_get_field_data(mesh, dict_tags_converter),
            point_sets=point_sets,
        )

    except KeyError as err:
        raise KeyError(
            f"To support {mesh.elem_type} elements, you need to install meshio using the following meshio fork (https://github.com/matnoel/meshio/tree/medit_higher_order_elements)."
        ) from err

    return meshio_mesh


def _get_point_sets(list_group_elem: list[_GroupElem]) -> dict[str, _types.IntArray]:
    """Converts EasyFEA tags to meshio named point sets.

    A tag is a set of nodes: set_tag derives the elements from them, Mesh.set_tag hands the same
    nodes to every group, and Mesh.save keeps only _dict_nodes_tags. Writing cell_sets as well
    would promise element sets that nothing in EasyFEA stores, so only the nodes are written.
    """

    nodes_tags = [group_elem._dict_nodes_tags for group_elem in list_group_elem]

    tags = _sort_tags({tag for dict_tags in nodes_tags for tag in dict_tags})

    return {
        tag: np.unique(
            np.concatenate(
                [d[tag] for d in nodes_tags if tag in d] or [np.empty(0, dtype=int)]
            )
        ).astype(int)
        for tag in tags
    }


@requires_meshio
def _meshio_to_easyfea(meshio_mesh: meshio.Mesh) -> Mesh:
    """Converts meshio mesh to EasyFEA format.

    Parameters
    ----------
    meshio_mesh : meshio.Mesh
        Meshio mesh object.

    Returns
    -------
    Mesh
        Converted EasyFEA mesh object.
    """

    import meshio

    assert isinstance(meshio_mesh, meshio.Mesh), "meshio_mesh must be a meshio mesh!"

    dict_group_elem: dict[ElemType, _GroupElem] = {}

    # get coordinates
    nn, dim = meshio_mesh.points.shape
    coordinates = np.zeros((nn, 3))
    coordinates[:, :dim] = meshio_mesh.points

    for meshio_type, connect in meshio_mesh.cells_dict.items():
        # get associated elem_type
        elem_type = DICT_MESHIO_TO_ELEMTYPE[meshio_type]

        # reorder vtk idx to gmsh/easyfea indexes
        cell_type = DICT_ELEMTYPE_TO_VTK[elem_type]
        if cell_type in DICT_VTK_TO_EASYFEA_INDEXES:
            indexes = DICT_VTK_TO_EASYFEA_INDEXES[cell_type]
            connect = connect[:, indexes]

        # get group_elem
        group_elem = GroupElemFactory.create(elem_type, connect, coordinates)
        dict_group_elem[elem_type] = group_elem

    mesh = Mesh(dict_group_elem)

    terminal.print_color("Successfully imported the mesh in EasyFEA.\n")
    print(mesh)

    # named sets keep the tags verbatim; integer refs are the fallback for formats that
    # have nothing else, such as medit
    if meshio_mesh.point_sets:
        _set_point_sets(mesh, meshio_mesh)
    else:
        _set_tags(mesh, _get_dict_tags(meshio_mesh), meshio_mesh.field_data)

    return mesh


CELL_DATA_TAG_KEYS = ("gmsh:physical", "medit:ref", "cell_tags", "tags")
"""cell_data keys holding references, most meaningful first."""


def _get_dict_tags(meshio_mesh: meshio.Mesh) -> dict[str, _types.IntArray]:
    """Picks the cell_data array holding the references, as meshio type: references.

    Only one array is used. Flattening every array would let a later key overwrite an earlier one
    for the same cell type, and gmsh writes a gmsh:geometrical array of zeros next to the
    gmsh:physical one, which would wipe out every reference.
    """

    cell_data_dict = meshio_mesh.cell_data_dict

    def integers(values: dict[str, _types.IntArray]) -> dict[str, _types.IntArray]:
        return {
            meshio_type: tags
            for meshio_type, tags in values.items()
            if np.issubdtype(tags.dtype, np.integer)
        }

    for key in CELL_DATA_TAG_KEYS:
        if key in cell_data_dict:
            return integers(cell_data_dict[key])

    for key, values in cell_data_dict.items():
        if key == "gmsh:geometrical":
            continue
        dict_tags = integers(values)
        if dict_tags:
            return dict_tags

    return {}


def _set_point_sets(mesh: Mesh, meshio_mesh: meshio.Mesh) -> None:
    """Restores EasyFEA tags from meshio named point sets.

    field_data gives the dimension each tag belongs to, which is what says whether a tag is a
    surface or a volume one. Without it the nodes go to every group, as Mesh.set_tag does.
    """

    dict_dims = {
        name: int(value[1])
        for name, value in meshio_mesh.field_data.items()
        if len(value) >= 2
    }

    for tag, nodes in meshio_mesh.point_sets.items():
        dim = dict_dims.get(tag)
        list_group_elem = (
            mesh.get_list_group_elem(dim)
            if dim is not None
            else mesh.dict_group_elem.values()
        )
        for group_elem in list_group_elem:
            group_elem.set_tag(np.asarray(nodes, dtype=int), tag)


def _set_tags(
    mesh: Mesh,
    dict_tags: dict[str, _types.IntArray],
    field_data: dict[str, _types.IntArray] | None = None,
):
    """Set tags for nodes and elements in the EasyFEA mesh.

    Parameters
    ----------
    mesh : Mesh
        EasyFEA mesh object.
    dict_tags : dict[str, _types.IntArray]
        Dictionary of tags for elements.
    field_data : dict[str, _types.IntArray], optional
        meshio name: (reference, dimension) table, gmsh's $PhysicalNames. Names found here are
        used as they are; the rest fall back to the {P,L,S,V}{reference} Mesher builds.
    """

    if field_data is None:
        field_data = {}
    assert isinstance(mesh, Mesh), "mesh must be a EasyFEA mesh!"
    assert isinstance(dict_tags, dict), "dict_tags must be a dictionnary!"

    # (reference, dimension): name
    dict_names = {
        (int(value[0]), int(value[1])): name
        for name, value in field_data.items()
        if len(value) >= 2
    }

    # retrieve tags

    for elem_type, tags in dict_tags.items():
        if elem_type not in DICT_MESHIO_TO_ELEMTYPE:
            raise Exception(f"elem_type {elem_type} is unknown.")
        # (gmshId, npe, dim, order, num_vertices, num_edges, num_faces, num_volumes)
        dim = GroupElemFactory.DICT_ELEMTYPE[DICT_MESHIO_TO_ELEMTYPE[elem_type]][2]
        t = DIM_TO_TAG_LETTER[dim]

        # unique_tags = np.unique(tags)
        unique_tags, inverse = np.unique(tags, return_inverse=True)
        list_elems = [np.where(inverse == i)[0] for i in range(len(unique_tags))]

        for group_elem in mesh.get_list_group_elem(dim):
            # exact match: "triangle" is a substring of "triangle6", so a linear block
            # would otherwise be applied to a quadratic group of the same dimension
            if elem_type != DICT_ELEMTYPE_TO_MESHIO[group_elem.elem_type]:
                continue
            for elems, tag in zip(list_elems, unique_tags):
                name = dict_names.get((int(tag), dim))
                if name is None:
                    # writers store 0 for an element belonging to no group, so an unnamed 0
                    # would invent a tag on a mesh that never had one
                    if int(tag) == 0:
                        continue
                    name = t + str(tag)
                nodes = np.unique(group_elem.connect[elems])
                # the elements are known: recomputing them from the nodes would overlap neighbouring tags
                group_elem.set_tag(nodes=nodes, tag=name, elements=elems)

            print(f"{group_elem.elem_type} -> ne = {group_elem.num_elements}")
