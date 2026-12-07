# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module providing functions used to save FEM-solutions for vizir (https://pyamg.saclay.inria.fr/vizir4.html)."""

from typing import TYPE_CHECKING, Iterator, Sequence
from contextlib import contextmanager
import numpy as np
import scipy.sparse as sp
import io

from ..utilities import paths, _types
from ..utilities import mpi
from ..fem._group_elem import GroupElemFactory
from ..fem._utils import ElemType
from . import Medit
from ._utils import _Check_gathered, _Sampled_iterations

from ..geoms._utils import (
    _get_bary_centric_coordinates_in_triangle,
    _get_bary_centric_coordinates_in_tetrahedron,
    _get_bary_centric_coordinates_in_segment,
)

if TYPE_CHECKING:
    from ..fem._mesh import Mesh
    from ..fem._group_elem import _GroupElem
    from ..simulations._simu import _Simu


def __Get_vizir_HOSolAt_key(groupElem: "_GroupElem") -> str:
    """Returns the appropriate keyword for a given element type.

    Parameters
    ----------
    groupElem : _GroupElem
        An object representing a group element with an `elemType` attribute.

    Returns
    -------
    str
        The keyword corresponding to the specified element type.
    """

    elemType = groupElem.elem_type

    if elemType.startswith("SEG"):
        keyword = "HOSolAtEdgesP"
    elif elemType.startswith("HEXA"):
        keyword = "HOSolAtHexahedraQ"
    elif elemType.startswith("PRISM"):
        keyword = "HOSolAtPrismsP"
    elif elemType.startswith("QUAD"):
        keyword = "HOSolAtQuadrilateralsQ"
    elif elemType.startswith("TETRA"):
        keyword = "HOSolAtTetrahedraP"
    elif elemType.startswith("TRI"):
        keyword = "HOSolAtTrianglesP"
    else:
        raise TypeError("Unknown element type")

    return keyword


def _Get_BaryCentric_Coordinates(groupElem: "_GroupElem") -> _types.FloatArray:
    """Computes the barycentric coordinates for a given group element based on its type.

    Parameters
    ----------
    groupElem : _GroupElem
        An object representing a group element.

    Returns
    -------
    _types.FloatArray
        The barycentric coordinates corresponding to the specified element type.
    """

    elemType = groupElem.elem_type
    local_coords = groupElem.get_local_coords()
    vertices_coords = local_coords[: groupElem.num_vertices]

    if elemType.startswith("SEG"):
        coordinates = _get_bary_centric_coordinates_in_segment(
            vertices_coords, local_coords
        )
    elif elemType.startswith("TETRA"):
        coordinates = _get_bary_centric_coordinates_in_tetrahedron(
            vertices_coords, local_coords
        )
    elif elemType.startswith("TRI"):
        coordinates = _get_bary_centric_coordinates_in_triangle(
            vertices_coords, local_coords
        )
    else:
        raise TypeError("Unknown element type")

    return coordinates


def __Get_NodesPositions(groupElem: "_GroupElem") -> _types.FloatArray:
    """Retrieves the nodes positions for a given group element based on its type.

    Parameters
    ----------
    groupElem : _GroupElem
        An object representing a group element.

    Returns
    -------
    _types.FloatArray
        The nodes positions corresponding to the specified element type.
    """

    elemType = groupElem.elem_type
    local_coords = groupElem.get_local_coords().astype(float)

    if elemType.startswith(("SEG", "TETRA", "TRI")):
        nodes_positions = _Get_BaryCentric_Coordinates(groupElem)
    elif elemType.startswith("PRISM"):
        local_coords2d = local_coords.copy()
        local_coords2d[:, 2] = 0
        nodes_positions = _get_bary_centric_coordinates_in_triangle(
            local_coords2d[:3], local_coords2d
        )
        # get z coords withn 0 and 1
        z_coords = local_coords[:, 2].reshape(-1, 1)
        z_coords -= groupElem.origin[2]
        z_coords /= z_coords.max()

        nodes_positions = np.concatenate((nodes_positions, z_coords), axis=1)
    else:
        nodes_positions = local_coords
        nodes_positions -= groupElem.origin
        nodes_positions /= nodes_positions.max()

    return nodes_positions


def _Get_empty_groupElem(groupElem: "_GroupElem", order: int):
    """Generates an empty group element based on the specified order.

    Parameters
    ----------
    groupElem : _GroupElem
        An object representing a group element.
    order : int
        The desired order for the new group element.

    Returns
    -------
    _GroupElem
        An empty group element of the specified order.
    """

    if groupElem.order != order and groupElem.elem_type is not ElemType.POINT:
        # get the new elemType
        unavailable_elemTypes = [ElemType.QUAD8, ElemType.HEXA20, ElemType.PRISM15]
        filtered_dict = {
            elemType: values
            for elemType, values in GroupElemFactory.DICT_ELEMTYPE.items()
            if elemType.startswith(groupElem.topology)
            and values[3] == order
            and elemType not in unavailable_elemTypes
        }
        assert len(filtered_dict) == 1
        elemType = next(iter(filtered_dict))

        # create empty groupElem
        emptyArray = np.empty((0), dtype=int)
        groupElem = GroupElemFactory._create(
            filtered_dict[elemType][0], emptyArray, emptyArray
        )

    else:
        emptyArray = np.empty((0), dtype=int)
        groupElem = GroupElemFactory.create(groupElem.elem_type, emptyArray, emptyArray)

    return groupElem


def __Write_HOSolAt_Element(
    file: io.TextIOWrapper, groupElem: "_GroupElem", order: int
) -> None:
    """Writes HOSolAt Element data for a given element to a file.

    Parameters
    ----------
    file : io.TextIOWrapper
        The file object where the element data will be written.
    groupElem : _GroupElem
        An object representing a group element.
    order : int
        The order of the element for which data is being written.
    """

    # set groupElem info
    keyword = __Get_vizir_HOSolAt_key(groupElem)
    file.write(f"{keyword}{groupElem.order}NodesPositions\n")

    groupElem = _Get_empty_groupElem(groupElem, order)

    # write ref geom element
    file.write(f"{groupElem.num_nodes_per_element}\n")
    nodesPositions = __Get_NodesPositions(groupElem)
    np.savetxt(file, nodesPositions)


def __Write_HOSolAt_Solution(
    file: io.TextIOWrapper,
    groupElem: "_GroupElem",
    dofsValues: _types.FloatArray,
    assembly_e: _types.IntArray,
    type: int,
    order: int,
) -> None:
    """Writes HOSolAt solution data for a given element to a file.

    Parameters
    ----------
    file : io.TextIOWrapper
        The file object where the solution data will be written.
    groupElem : _GroupElem
        An object representing a group element.
    dofsValues : _types.FloatArray
        Array of degree of freedom values.
    assembly_e : _types.IntArray
        Assembly information array.
    type : int
        The type of solution being written.
    order : int
        The order of the element for which data is being written.
    """

    # assembly_e informations
    Ne = assembly_e.shape[0]
    assert assembly_e.ndim == 2 and Ne == groupElem.num_elements, (
        "assembly_e must be a (Ne, nPe*dof_n) array"
    )

    # get dofsValues as a (Ne, nPe*dof_n) array
    dofsValues_e = dofsValues[assembly_e]

    # write solution
    keyword = __Get_vizir_HOSolAt_key(groupElem)
    file.write(f"\n{keyword}{groupElem.order}\n{Ne}\n")
    file.write(f"1 {type}\n")
    newGroupElem = _Get_empty_groupElem(groupElem, order)
    nPe = newGroupElem.num_nodes_per_element
    file.write(f"{order} {nPe}\n")

    dof_n = dofsValues_e.size // Ne // nPe

    if dof_n == 2:
        # get dofsValues as a (Ne, nPe, 2) array
        dofsValues_e = dofsValues_e.reshape(Ne, nPe, dof_n)
        # reshape dofsValues_e as a (Ne, nPe, 3) array
        dofsValues_e = np.concat((dofsValues_e, np.zeros((Ne, nPe, 1))), axis=2)
        # reshape dofsValues_e as a (Ne, nPe*3) array
        dofsValues_e = dofsValues_e.reshape(Ne, -1)

    # write solution array
    np.savetxt(file, dofsValues_e)
    file.write("\n")


def _Get_values_per_group(
    mesh: "Mesh", values_e: _types.FloatArray, dim: int
) -> dict["_GroupElem", _types.FloatArray]:
    """Returns the (Ne, i) values of each group of dimension dim from the (Ne, i) values of the main-dimension elements, given in get_list_group_elem() order.

    A lower-dimension element takes the mean of the main-dimension elements holding all its nodes: a boundary face, the value of its single element.
    """

    groupElems = mesh.get_list_group_elem()
    splits = np.cumsum([groupElem.num_elements for groupElem in groupElems])[:-1]

    if dim == mesh.dim:
        return dict(zip(groupElems, np.split(values_e, splits)))

    connect_n_e = mesh.get_connectivity()

    values_per_group: dict["_GroupElem", _types.FloatArray] = {}
    for groupElem in mesh.get_list_group_elem(dim):
        counts = (groupElem.get_connectivity().T @ connect_n_e).tocoo()
        isParent = counts.data == groupElem.num_nodes_per_element
        parents = sp.csr_matrix(
            (np.ones(isParent.sum()), (counts.row[isParent], counts.col[isParent])),
            shape=counts.shape,
        )
        Nparents = np.asarray(parents.sum(axis=1)).reshape(-1, 1)
        values_per_group[groupElem] = (parents @ values_e) / np.maximum(Nparents, 1)

    return values_per_group


def __Write_HOSolAt_Constant(
    file: io.TextIOWrapper,
    groupElem: "_GroupElem",
    values_e: _types.FloatArray,
    type: int,
) -> None:
    """Writes the (Ne, dof_n) values constant over each element of the group, as a degree 0 HOSolAt: unlike SolAt, it also reaches second-order elements."""

    Ne = groupElem.num_elements

    if values_e.shape[1] == 2:
        # vizir reads 3 components
        values_e = np.concat((values_e, np.zeros((Ne, 1))), axis=1)

    keyword = __Get_vizir_HOSolAt_key(groupElem)
    file.write(f"\n{keyword}{groupElem.order}\n{Ne}\n1 {type}\n0 1\n")
    np.savetxt(file, values_e)
    file.write("\n")


SOLUTION_TYPES = [1, 2]


def __Get_dof_n(mesh: "Mesh", type: int) -> int:
    """Returns the number of components of a solution type."""

    if type == 1:
        return 1
    elif type == 2:
        return mesh.in_dim
    else:
        raise TypeError("type error")


@contextmanager
def __Open_solution_file(
    mesh: "Mesh",
    folder: str,
    filename: str,
    warpVector_n: _types.FloatArray | None,
    deformFactor: float,
) -> Iterator[io.TextIOWrapper]:
    """Opens the solution file folder/filename.sol with its header and warp vector written, and ends it on exit."""

    # init solution file
    solutionFile = paths.join(folder, f"{filename}.sol", mkdir=True)

    if warpVector_n is not None:
        if warpVector_n.ndim == 2:
            with open(
                paths.join(paths.dirname(folder), "default.vizir"),
                "w",
                encoding="utf-8",
            ) as f:
                # write WarpVec
                f.write(f"WarpVec\n1\n{deformFactor}\n\n")

    Nn = mesh.coord.shape[0]

    with open(solutionFile, "w", encoding="utf-8") as f:
        # write first lines
        f.write("MeshVersionFormatted 2\n")
        f.write("Dimension 3\n\n")  # the mesh is always in a 3d space

        if warpVector_n is not None:
            # write SolAtVertices
            assert warpVector_n.shape[0] == Nn and warpVector_n.ndim == 2, (
                "nodesValues must be a (Nn, ...) array"
            )
            assert warpVector_n.shape[1] <= 3
            nodesValues_type = 1 if warpVector_n.shape[1] == 1 else 2
            f.write(f"SolAtVertices\n{Nn}\n1 {nodesValues_type}\n")
            np.savetxt(f, warpVector_n)
            f.write("\n")

        yield f

        f.write("End\n")


def _Write_solution_file(
    mesh: "Mesh",
    dofsValues: _types.FloatArray,
    assembly_e: _types.IntArray,
    type: int,
    order: int,
    folder: str,
    filename: str,
    warpVector_n: _types.FloatArray | None = None,
    deformFactor: float = 1.0,
) -> str:
    """Writes a solution file for a given mesh and solution data.

    Parameters
    ----------
    mesh : Mesh
        The mesh object for which the solution is being written.
    dofsValues : _types.FloatArray
        Array of degree of freedom values.
    assembly_e : _types.IntArray
        Assembly information array.
    type : int
        The type of solution being written.
    order : int
        The order of the elements for which data is being written.
    folder : str
        The directory where the solution file will be saved.
    filename : str
        The name of the solution file.
    warpVector_n : _types.FloatArray | None, optional
        Warp vector values for mesh deformation.
    deformFactor : float, optional
        Deformation factor for the warp vector, default is 1.0.

    Returns
    -------
    str
        The path to the created solution file.
    """

    dof_n = __Get_dof_n(mesh, type)

    with __Open_solution_file(mesh, folder, filename, warpVector_n, deformFactor) as f:
        for groupElem in mesh.get_list_group_elem(2):
            __Write_HOSolAt_Element(f, groupElem, order)

            if assembly_e is None or assembly_e.shape[0] != groupElem.num_elements:
                # Build assembly using only the solution-order nodes (first
                # nPe_sol entries of connect).  Using all nPe_geom geometric
                # nodes would make dof_n = (nPe_geom*dof_n)//nPe_sol wrong
                # when solution_order < geom_order (e.g. P1 solution on
                # QUAD9 or TRI6 boundary elements of a PRISM18 mesh).
                nPe_sol = _Get_empty_groupElem(groupElem, order).num_nodes_per_element
                sol_connect = groupElem.connect[:, :nPe_sol]
                assembly_e = groupElem._get_assembly(sol_connect, dof_n)

            __Write_HOSolAt_Solution(f, groupElem, dofsValues, assembly_e, type, order)

    return f.name


def _Write_element_solution_file(
    mesh: "Mesh",
    values_e: _types.FloatArray,
    type: int,
    folder: str,
    filename: str,
    warpVector_n: _types.FloatArray | None = None,
    deformFactor: float = 1.0,
) -> str:
    """Writes a solution file for values constant over each element.

    Parameters
    ----------
    mesh : Mesh
        The mesh object for which the solution is being written.
    values_e : _types.FloatArray
        (Ne, dof_n) values of the main-dimension elements, in get_list_group_elem() order.
    type : int
        The type of solution being written.
    folder : str
        The directory where the solution file will be saved.
    filename : str
        The name of the solution file.
    warpVector_n : _types.FloatArray | None, optional
        Warp vector values for mesh deformation.
    deformFactor : float, optional
        Deformation factor for the warp vector, default is 1.0.

    Returns
    -------
    str
        The path to the created solution file.
    """

    dof_n = __Get_dof_n(mesh, type)
    if values_e.size != mesh.num_elements * dof_n:
        raise ValueError(
            f"values_e must hold {mesh.num_elements * dof_n} values, one per element and component, not {values_e.size}."
        )
    values_e = values_e.reshape(mesh.num_elements, dof_n)

    with __Open_solution_file(mesh, folder, filename, warpVector_n, deformFactor) as f:
        # vizir draws the surfaces from their own solution, and the volumes on cut planes
        for dim in sorted({2, mesh.dim}):
            for groupElem, values in _Get_values_per_group(mesh, values_e, dim).items():
                __Write_HOSolAt_Constant(f, groupElem, values, type)

    return f.name


@mpi.rank0_only
def Save_simu(
    simu: "_Simu",
    folder: str,
    N: int | None = None,
    *,
    results: Sequence[str] = (),
    types: Sequence[int] = (),
) -> str:
    """Saves simulation results to files and prepares a command for visualization.

    Parameters
    ----------
    simu : _Simu
        The simulation object containing the results to be saved.
    folder : str
        The directory where the results will be saved.
    N : int | None, optional
        The number of iterations to sample from the simulation. If None, all iterations are used.
    results : Sequence[str], optional
        A list of result names to be saved.
    types : Sequence[int], optional
        A list of types corresponding to each result.

    Returns
    -------
    str
        A command string for visualizing the saved results using vizir.
    """

    _Check_gathered(simu, "Vizir.Save_simu")

    if len(types) != len(results):
        raise ValueError("types must give one solution type per result.")

    # sample the results
    Niter = simu.num_iterations
    if N is None:
        N = Niter

    # init sols files and make checks
    for result, type in zip(results, types):
        with open(
            paths.join(folder, f"{result}.sols", mkdir=True), "w", encoding="utf-8"
        ) as file:
            # do nothing
            pass
        assert type in SOLUTION_TYPES

    with simu._iter_visit():
        for i in _Sampled_iterations(Niter, N):
            # Update simulation iteration
            simu.set_iter(i)

            for result, type in zip(results, types):
                # get dofsValues
                dofsValues = simu.result(result, at_nodes=True).ravel()
                dof_n = dofsValues.size // simu.mesh.num_nodes
                assembly_e = simu.mesh.get_assembly(dof_n)

                # init sols file
                with open(
                    paths.join(folder, f"{result}.sols"), "a", encoding="utf-8"
                ) as file:
                    filename = f"{result}.{i}"

                    # save the solution
                    solution_file = _Write_solution_file(
                        simu.mesh,
                        dofsValues,  # type: ignore [arg-type]
                        assembly_e,
                        type,
                        simu.mesh.group_elem.order,
                        folder,
                        filename,
                        simu.results_displacement_matrix()[:, : simu.mesh.in_dim],
                        100,
                    )
                    file.write(solution_file + "\n")

        # save the mesh in Medit format
        mesh_file = Medit.Save_mesh(simu.mesh, folder, "mesh")

    sols_files = " ".join([f"{paths.join(folder, result)}.sols" for result in results])
    command = f"vizir4 -in {mesh_file} -sols {sols_files}"

    return command
