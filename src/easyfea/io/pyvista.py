# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Conversions between EasyFEA and PyVista meshes (https://pyvista.org/)."""

from __future__ import annotations
from collections import Counter
from typing import TYPE_CHECKING
import numpy as np

from ..utilities import _types
from ..utilities._requires import create_requires_decorator
from ..fem._mesh import Mesh
from ..fem._utils import ElemType
from ..fem._group_elem import _GroupElem, GroupElemFactory
from ._vtk import (
    VTKCellType,
    DICT_ELEMTYPE_TO_VTK,
    DICT_VTK_TO_ELEMTYPE,
    DICT_EASYFEA_TO_VTK_INDEXES,
    DICT_VTK_TO_EASYFEA_INDEXES,
)

if TYPE_CHECKING:
    import pyvista as pv

requires_pyvista = create_requires_decorator("matplotlib", "pyvista")


def surface_reconstruction(mesh: Mesh) -> Mesh:
    """Reconstructs the missing surfaces in a mesh."""

    assert isinstance(mesh, Mesh), "mesh must be a EasyFEA mesh!"

    if mesh.dim != 3:
        # No need to reconstruct elements for 0D, 1D or 2D meshes
        return mesh

    # get coordinates with orphan nodes
    coordinates = mesh.coord  # DON'T remove orphan nodes!

    all_connect: list[_types.IntArray] = []
    all_ids: list[tuple[int]] = []
    elem_types: list[ElemType] = []
    num_faces = 0

    # A mesh can hold several groups of elements in its dimension, prisms next to
    # hexahedrons for instance. Their faces are collected together: a face shared by two
    # groups is then created twice, just like a face shared by two elements of the same
    # group, and is recognized as an interior one below.
    for group_elem in mesh.get_list_group_elem(mesh.dim):
        connectivity = group_elem.connect

        # get faces to access nodes in connectivity
        faces = group_elem.faces
        num_faces += group_elem.num_elements * len(faces)

        # loop over each indices
        for face in faces:
            # get connect for the idx
            connect = connectivity[:, face]
            all_connect.extend(connect.copy())

            # Ensure that generated IDs (tuples in this case) are unique
            connect = np.sort(connect, axis=1)

            # add unique ids
            all_ids.extend([tuple(nodes) for nodes in connect])

        # a prism gives both triangles and quadrangles, and two groups can give the same
        elem_types.extend(GroupElemFactory._get_2d_element_types(group_elem.elem_type))

    # make sure all nodes are imported
    assert len(all_connect) == num_faces

    # counts the number of repetitions of each identifier
    counts = Counter(all_ids)
    # get unique nodes in all created nodes
    unique_nodes: list[_types.IntArray] = [
        all_connect[i] for i, id in enumerate(all_ids) if counts[id] == 1
    ]

    # contstruct the new group of elements from the existing ones
    new_dict_group_elem: dict[ElemType, _GroupElem] = {
        elem_type: group_elem
        for elem_type, group_elem in mesh.dict_group_elem.items()
        if group_elem.dim != 2
    }

    # create new elements 2d elements
    for elem_type in dict.fromkeys(elem_types):
        # get connect
        npe = GroupElemFactory.DICT_ELEMTYPE[elem_type][1]
        connect = np.asarray(
            [nodes for nodes in unique_nodes if nodes.size == npe], dtype=int
        )

        if connect.size == 0:
            # a group can give a type of face that the boundary does not use, e.g. a prism
            # whose triangular caps are all shared with its neighbors
            continue

        # create the new group of elements
        new_group_elem = GroupElemFactory.create(elem_type, connect, coordinates)
        new_dict_group_elem[elem_type] = new_group_elem

    # create the new mesh
    new_mesh = Mesh(new_dict_group_elem)

    return new_mesh


@requires_pyvista
def _get_pyvista_cell(group_elem: _GroupElem) -> tuple[VTKCellType, _types.IntArray]:

    elem_type = group_elem.elem_type

    if elem_type not in DICT_ELEMTYPE_TO_VTK:
        raise TypeError(f"{elem_type} is not implemented yet.")

    # reorder gmsh idx to vtk indexes
    if elem_type in DICT_EASYFEA_TO_VTK_INDEXES:
        vtk_indexes = DICT_EASYFEA_TO_VTK_INDEXES[elem_type]
    elif elem_type in [ElemType.TRI10, ElemType.TRI15]:
        # forced to do this because pyvista simply does not have LAGRANGE_TRIANGLE
        # do not put in DICT_VTK_INDEXES because paraview can read LAGRANGE_TRIANGLE without changing the indices
        vtk_indexes = np.reshape(group_elem.triangles, (-1, 3)).tolist()
        elem_type = ElemType.TRI3
    else:
        vtk_indexes = np.arange(group_elem.num_nodes_per_element).tolist()

    # get groupelem connectivity
    connect = group_elem.connect[:, vtk_indexes]
    connect = np.reshape(connect, (-1, np.shape(vtk_indexes)[-1]))

    # create cellData
    cell_type = DICT_ELEMTYPE_TO_VTK[elem_type]

    return cell_type, connect


@requires_pyvista
def easyfea_to_pyvista(
    mesh: Mesh,
    coord: _types.FloatArray | None = None,
    use_all_elements=True,
) -> pv.UnstructuredGrid:
    """Converts EasyFEA mesh to PyVista Multiblock format.

    Parameters
    ----------
    mesh : Mesh
        EasyFEA mesh object.
    coord : _types.FloatArray, optional
        mesh coordinates, by default None
    use_all_elements : bool, optional
        Use all group of elements, by default True
        Uses only the main group of elements if set to False.

    Returns
    -------
    pv.UnstructuredGrid
        pyvista mesh

    Examples
    --------
    Convert and inspect the PyVista mesh:

    >>> from easyfea import io
    >>> pvMesh = io.pyvista.easyfea_to_pyvista(mesh)
    >>> print(pvMesh)
    """

    import pyvista as pv

    assert isinstance(mesh, Mesh), "mesh must be a EasyFEA mesh!"

    # init dict of cell data
    dict_cell_data: dict[VTKCellType, np.ndarray] = {}

    # use_all_elements -> every group (all dimensions); otherwise only the groups of the main dimension.
    # The latter follows get_list_group_elem(mesh.dim) order so the cells stay aligned with the element ordering of any per-element field (mesh.num_elements concatenation order).
    if use_all_elements:
        list_group_elem = list(mesh.dict_group_elem.values())
    else:
        list_group_elem = mesh.get_list_group_elem(mesh.dim)

    for group_elem in list_group_elem:
        cell_type, connect = _get_pyvista_cell(group_elem)
        dict_cell_data[cell_type] = connect

    # get mesh coordinates
    if coord is None:
        coordinates = mesh.coord
    else:
        expected_shape = mesh.coord.shape
        assert coord.shape == expected_shape, f"coord must be a {expected_shape} array"
        coordinates = coord

    # get UnstructuredGrid
    py_vista_mesh = pv.UnstructuredGrid(dict_cell_data, coordinates)

    return py_vista_mesh


@requires_pyvista
def _group_elem_to_pyvista(
    group_elem: _GroupElem,
    elements: _types.IntArray | None = None,
) -> pv.UnstructuredGrid:
    """Converts EasyFEA mesh to PyVista Multiblock format.

    Parameters
    ----------
    mesh : Mesh
        EasyFEA mesh object.
    elements : _types.IntArray, optional
        mesh coordinates, by default None

    Returns
    -------
    pv.UnstructuredGrid
        pyvista mesh
    """

    import pyvista as pv

    assert isinstance(group_elem, _GroupElem), "group_elem must be a group of elements!"

    cell_type, connect = _get_pyvista_cell(group_elem)
    connect = group_elem._nodes_idx[connect]

    if isinstance(elements, np.ndarray):
        assert elements.min() >= 0
        assert elements.max() < group_elem.num_elements
        connect = connect[elements]

    py_vista_mesh = pv.UnstructuredGrid({cell_type: connect}, group_elem.coord)

    return py_vista_mesh


@requires_pyvista
def pyvista_to_easyfea(py_vista_mesh: pv.UnstructuredGrid | pv.MultiBlock) -> Mesh:
    """Converts PyVista mesh to EasyFEA format.

    Parameters
    ----------
    py_vista_mesh : pv.UnstructuredGrid | pv.MultiBlock
        PyVista mesh object.

    Returns
    -------
    Mesh
        Converted EasyFEA mesh object.
    """

    import pyvista as pv

    dict_group_elem: dict[ElemType, _GroupElem] = {}

    def read_grid(grid: pv.UnstructuredGrid, part: int):

        coordinates = grid.points

        cell_types = grid.celltypes.astype(int)

        for cell_type_id in list(set(cell_types)):
            # get cell and element types
            cell_type = VTKCellType(cell_type_id)
            elem_type = DICT_VTK_TO_ELEMTYPE[cell_type]

            # get connect
            connect = grid.cells_dict[cell_type_id].astype(int)
            # reorder vtk idx to gmsh/easyfea indexes
            if cell_type in DICT_VTK_TO_EASYFEA_INDEXES:
                indexes = DICT_VTK_TO_EASYFEA_INDEXES[cell_type]
                connect = connect[:, indexes]

            if elem_type not in dict_group_elem:
                group_elem = GroupElemFactory.create(elem_type, connect, coordinates)
                group_elem.set_tag(group_elem.nodes, str(part))
            else:
                group_elem = dict_group_elem[elem_type]
                # get previous tags
                tags = group_elem.node_tags
                node_tags = [group_elem.get_nodes_tag(tag) for tag in tags]

                # concate new data in previous group_elem
                new_nodes = np.array(list(set(connect.ravel())))
                connect = np.concat((group_elem.connect, connect), axis=0)
                group_elem = GroupElemFactory.create(elem_type, connect, coordinates)

                # add previous tags
                for nodes, tag in zip(node_tags, tags):
                    group_elem.set_tag(nodes, tag)
                # add new tags
                group_elem.set_tag(new_nodes, str(part))

            dict_group_elem[elem_type] = group_elem

    if isinstance(py_vista_mesh, pv.MultiBlock):
        py_vista_mesh = py_vista_mesh.as_unstructured_grid_blocks()

        # loop over blocks
        for part in range(py_vista_mesh.n_blocks):
            grid = py_vista_mesh.get_block(part)
            if isinstance(grid, pv.UnstructuredGrid):
                read_grid(grid, part)

    elif isinstance(py_vista_mesh, pv.UnstructuredGrid):
        read_grid(py_vista_mesh, 0)
    else:
        raise TypeError("Wrong type.")

    mesh = Mesh(dict_group_elem)

    return mesh
