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
from . import medit
from ._utils import _check_gathered, _sampled_iterations

from ..geoms._utils import (
    _get_bary_centric_coordinates_in_triangle,
    _get_bary_centric_coordinates_in_tetrahedron,
    _get_bary_centric_coordinates_in_segment,
)

if TYPE_CHECKING:
    from ..fem._mesh import Mesh
    from ..fem._group_elem import _GroupElem
    from ..simulations._simu import _Simu


def __get_vizir_ho_sol_at_key(group_elem: "_GroupElem") -> str:
    """Returns the appropriate keyword for a given element type.

    Parameters
    ----------
    group_elem : _GroupElem
        An object representing a group element with an `elem_type` attribute.

    Returns
    -------
    str
        The keyword corresponding to the specified element type.
    """

    elem_type = group_elem.elem_type

    if elem_type.startswith("SEG"):
        keyword = "HOSolAtEdgesP"
    elif elem_type.startswith("HEXA"):
        keyword = "HOSolAtHexahedraQ"
    elif elem_type.startswith("PRISM"):
        keyword = "HOSolAtPrismsP"
    elif elem_type.startswith("QUAD"):
        keyword = "HOSolAtQuadrilateralsQ"
    elif elem_type.startswith("TETRA"):
        keyword = "HOSolAtTetrahedraP"
    elif elem_type.startswith("TRI"):
        keyword = "HOSolAtTrianglesP"
    else:
        raise TypeError("Unknown element type")

    return keyword


def _get_barycentric_coordinates(group_elem: "_GroupElem") -> _types.FloatArray:
    """Computes the barycentric coordinates for a given group element based on its type.

    Parameters
    ----------
    group_elem : _GroupElem
        An object representing a group element.

    Returns
    -------
    _types.FloatArray
        The barycentric coordinates corresponding to the specified element type.
    """

    elem_type = group_elem.elem_type
    local_coords = group_elem.get_local_coords()
    vertices_coords = local_coords[: group_elem.num_vertices]

    if elem_type.startswith("SEG"):
        coordinates = _get_bary_centric_coordinates_in_segment(
            vertices_coords, local_coords
        )
    elif elem_type.startswith("TETRA"):
        coordinates = _get_bary_centric_coordinates_in_tetrahedron(
            vertices_coords, local_coords
        )
    elif elem_type.startswith("TRI"):
        coordinates = _get_bary_centric_coordinates_in_triangle(
            vertices_coords, local_coords
        )
    else:
        raise TypeError("Unknown element type")

    return coordinates


def __get_nodes_positions(group_elem: "_GroupElem") -> _types.FloatArray:
    """Retrieves the nodes positions for a given group element based on its type.

    Parameters
    ----------
    group_elem : _GroupElem
        An object representing a group element.

    Returns
    -------
    _types.FloatArray
        The nodes positions corresponding to the specified element type.
    """

    elem_type = group_elem.elem_type
    local_coords = group_elem.get_local_coords().astype(float)

    if elem_type.startswith(("SEG", "TETRA", "TRI")):
        nodes_positions = _get_barycentric_coordinates(group_elem)
    elif elem_type.startswith("PRISM"):
        local_coords2d = local_coords.copy()
        local_coords2d[:, 2] = 0
        nodes_positions = _get_bary_centric_coordinates_in_triangle(
            local_coords2d[:3], local_coords2d
        )
        # get z coords withn 0 and 1
        z_coords = local_coords[:, 2].reshape(-1, 1)
        z_coords -= group_elem.origin[2]
        z_coords /= z_coords.max()

        nodes_positions = np.concatenate((nodes_positions, z_coords), axis=1)
    else:
        nodes_positions = local_coords
        nodes_positions -= group_elem.origin
        nodes_positions /= nodes_positions.max()

    return nodes_positions


def _get_empty_group_elem(group_elem: "_GroupElem", order: int):
    """Generates an empty group element based on the specified order.

    Parameters
    ----------
    group_elem : _GroupElem
        An object representing a group element.
    order : int
        The desired order for the new group element.

    Returns
    -------
    _GroupElem
        An empty group element of the specified order.
    """

    if group_elem.order != order and group_elem.elem_type is not ElemType.POINT:
        # get the new elem_type
        unavailable_elem_types = [ElemType.QUAD8, ElemType.HEXA20, ElemType.PRISM15]
        filtered_dict = {
            elem_type: values
            for elem_type, values in GroupElemFactory.DICT_ELEMTYPE.items()
            if elem_type.startswith(group_elem.topology)
            and values[3] == order
            and elem_type not in unavailable_elem_types
        }
        assert len(filtered_dict) == 1
        elem_type = next(iter(filtered_dict))

        # create empty group_elem
        empty_array = np.empty((0), dtype=int)
        group_elem = GroupElemFactory._create(
            filtered_dict[elem_type][0], empty_array, empty_array
        )

    else:
        empty_array = np.empty((0), dtype=int)
        group_elem = GroupElemFactory.create(
            group_elem.elem_type, empty_array, empty_array
        )

    return group_elem


def __write_ho_sol_at_element(
    file: io.TextIOWrapper, group_elem: "_GroupElem", order: int
) -> None:
    """Writes HOSolAt Element data for a given element to a file.

    Parameters
    ----------
    file : io.TextIOWrapper
        The file object where the element data will be written.
    group_elem : _GroupElem
        An object representing a group element.
    order : int
        The order of the element for which data is being written.
    """

    # set group_elem info
    keyword = __get_vizir_ho_sol_at_key(group_elem)
    file.write(f"{keyword}{group_elem.order}NodesPositions\n")

    group_elem = _get_empty_group_elem(group_elem, order)

    # write ref geom element
    file.write(f"{group_elem.num_nodes_per_element}\n")
    nodes_positions = __get_nodes_positions(group_elem)
    np.savetxt(file, nodes_positions)


def __write_ho_sol_at_solution(
    file: io.TextIOWrapper,
    group_elem: "_GroupElem",
    dofs_values: _types.FloatArray,
    assembly_e: _types.IntArray,
    type: int,
    order: int,
) -> None:
    """Writes HOSolAt solution data for a given element to a file.

    Parameters
    ----------
    file : io.TextIOWrapper
        The file object where the solution data will be written.
    group_elem : _GroupElem
        An object representing a group element.
    dofs_values : _types.FloatArray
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
    assert assembly_e.ndim == 2 and Ne == group_elem.num_elements, (
        "assembly_e must be a (Ne, nPe*dof_n) array"
    )

    # get dofs_values as a (Ne, nPe*dof_n) array
    dofs_values_e = dofs_values[assembly_e]

    # write solution
    keyword = __get_vizir_ho_sol_at_key(group_elem)
    file.write(f"\n{keyword}{group_elem.order}\n{Ne}\n")
    file.write(f"1 {type}\n")
    new_group_elem = _get_empty_group_elem(group_elem, order)
    Nnpe = new_group_elem.num_nodes_per_element
    file.write(f"{order} {Nnpe}\n")

    Ndpn = dofs_values_e.size // Ne // Nnpe

    if Ndpn == 2:
        # get dofs_values as a (Ne, nPe, 2) array
        dofs_values_e = dofs_values_e.reshape(Ne, Nnpe, Ndpn)
        # reshape dofs_values_e as a (Ne, nPe, 3) array
        dofs_values_e = np.concat((dofs_values_e, np.zeros((Ne, Nnpe, 1))), axis=2)
        # reshape dofs_values_e as a (Ne, nPe*3) array
        dofs_values_e = dofs_values_e.reshape(Ne, -1)

    # write solution array
    np.savetxt(file, dofs_values_e)
    file.write("\n")


def _get_values_per_group(
    mesh: "Mesh", values_e: _types.FloatArray, dim: int
) -> dict["_GroupElem", _types.FloatArray]:
    """Returns the (Ne, i) values of each group of dimension dim from the (Ne, i) values of the main-dimension elements, given in get_list_group_elem() order.

    A lower-dimension element takes the mean of the main-dimension elements holding all its nodes: a boundary face, the value of its single element.
    """

    group_elems = mesh.get_list_group_elem()
    splits = np.cumsum([group_elem.num_elements for group_elem in group_elems])[:-1]

    if dim == mesh.dim:
        return dict(zip(group_elems, np.split(values_e, splits)))

    connect_n_e = mesh.get_connectivity()

    values_per_group: dict["_GroupElem", _types.FloatArray] = {}
    for group_elem in mesh.get_list_group_elem(dim):
        counts = (group_elem.get_connectivity().T @ connect_n_e).tocoo()
        is_parent = counts.data == group_elem.num_nodes_per_element
        parents = sp.csr_matrix(
            (np.ones(is_parent.sum()), (counts.row[is_parent], counts.col[is_parent])),
            shape=counts.shape,
        )
        Nparents = np.asarray(parents.sum(axis=1)).reshape(-1, 1)
        values_per_group[group_elem] = (parents @ values_e) / np.maximum(Nparents, 1)

    return values_per_group


def __write_ho_sol_at_constant(
    file: io.TextIOWrapper,
    group_elem: "_GroupElem",
    values_e: _types.FloatArray,
    type: int,
) -> None:
    """Writes the (Ne, dof_n) values constant over each element of the group, as a degree 0 HOSolAt: unlike SolAt, it also reaches second-order elements."""

    Ne = group_elem.num_elements

    if values_e.shape[1] == 2:
        # vizir reads 3 components
        values_e = np.concat((values_e, np.zeros((Ne, 1))), axis=1)

    keyword = __get_vizir_ho_sol_at_key(group_elem)
    file.write(f"\n{keyword}{group_elem.order}\n{Ne}\n1 {type}\n0 1\n")
    np.savetxt(file, values_e)
    file.write("\n")


SOLUTION_TYPES = [1, 2]


def __get_num_dofs_per_node(mesh: "Mesh", type: int) -> int:
    """Returns the number of components of a solution type."""

    if type == 1:
        return 1
    elif type == 2:
        return mesh.in_dim
    else:
        raise TypeError("type error")


@contextmanager
def __open_solution_file(
    mesh: "Mesh",
    folder: str,
    filename: str,
    warp_vector_n: _types.FloatArray | None,
    deform_factor: float,
) -> Iterator[io.TextIOWrapper]:
    """Opens the solution file folder/filename.sol with its header and warp vector written, and ends it on exit."""

    # init solution file
    solution_file = paths.join(folder, f"{filename}.sol", mkdir=True)

    if warp_vector_n is not None:
        if warp_vector_n.ndim == 2:
            with open(
                paths.join(paths.dirname(folder), "default.vizir"),
                "w",
                encoding="utf-8",
            ) as f:
                # write WarpVec
                f.write(f"WarpVec\n1\n{deform_factor}\n\n")

    Nn = mesh.coord.shape[0]

    with open(solution_file, "w", encoding="utf-8") as f:
        # write first lines
        f.write("MeshVersionFormatted 2\n")
        f.write("Dimension 3\n\n")  # the mesh is always in a 3d space

        if warp_vector_n is not None:
            # write SolAtVertices
            assert warp_vector_n.shape[0] == Nn and warp_vector_n.ndim == 2, (
                "nodesValues must be a (Nn, ...) array"
            )
            assert warp_vector_n.shape[1] <= 3
            nodes_values_type = 1 if warp_vector_n.shape[1] == 1 else 2
            f.write(f"SolAtVertices\n{Nn}\n1 {nodes_values_type}\n")
            np.savetxt(f, warp_vector_n)
            f.write("\n")

        yield f

        f.write("End\n")


def _write_solution_file(
    mesh: "Mesh",
    dofs_values: _types.FloatArray,
    assembly_e: _types.IntArray,
    type: int,
    order: int,
    folder: str,
    filename: str,
    warp_vector_n: _types.FloatArray | None = None,
    deform_factor: float = 1.0,
) -> str:
    """Writes a solution file for a given mesh and solution data.

    Parameters
    ----------
    mesh : Mesh
        The mesh object for which the solution is being written.
    dofs_values : _types.FloatArray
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
    warp_vector_n : _types.FloatArray | None, optional
        Warp vector values for mesh deformation.
    deform_factor : float, optional
        Deformation factor for the warp vector, default is 1.0.

    Returns
    -------
    str
        The path to the created solution file.
    """

    Ndpn = __get_num_dofs_per_node(mesh, type)

    with __open_solution_file(
        mesh, folder, filename, warp_vector_n, deform_factor
    ) as f:
        for group_elem in mesh.get_list_group_elem(2):
            __write_ho_sol_at_element(f, group_elem, order)

            if assembly_e is None or assembly_e.shape[0] != group_elem.num_elements:
                # Build assembly using only the solution-order nodes (first
                # Nnpe_sol entries of connect).  Using all nPe_geom geometric
                # nodes would make dof_n = (nPe_geom*dof_n)//Nnpe_sol wrong
                # when solution_order < geom_order (e.g. P1 solution on
                # QUAD9 or TRI6 boundary elements of a PRISM18 mesh).
                Nnpe_sol = _get_empty_group_elem(
                    group_elem, order
                ).num_nodes_per_element
                sol_connect = group_elem.connect[:, :Nnpe_sol]
                assembly_e = group_elem._get_assembly(sol_connect, Ndpn)

            __write_ho_sol_at_solution(
                f, group_elem, dofs_values, assembly_e, type, order
            )

    return f.name


def _write_element_solution_file(
    mesh: "Mesh",
    values_e: _types.FloatArray,
    type: int,
    folder: str,
    filename: str,
    warp_vector_n: _types.FloatArray | None = None,
    deform_factor: float = 1.0,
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
    warp_vector_n : _types.FloatArray | None, optional
        Warp vector values for mesh deformation.
    deform_factor : float, optional
        Deformation factor for the warp vector, default is 1.0.

    Returns
    -------
    str
        The path to the created solution file.
    """

    Ndpn = __get_num_dofs_per_node(mesh, type)
    if values_e.size != mesh.num_elements * Ndpn:
        raise ValueError(
            f"values_e must hold {mesh.num_elements * Ndpn} values, one per element and component, not {values_e.size}."
        )
    values_e = values_e.reshape(mesh.num_elements, Ndpn)

    with __open_solution_file(
        mesh, folder, filename, warp_vector_n, deform_factor
    ) as f:
        # vizir draws the surfaces from their own solution, and the volumes on cut planes
        for dim in sorted({2, mesh.dim}):
            for group_elem, values in _get_values_per_group(
                mesh, values_e, dim
            ).items():
                __write_ho_sol_at_constant(f, group_elem, values, type)

    return f.name


@mpi.rank0_only
def save_simu(
    simu: "_Simu",
    folder: str,
    num_samples: int | None = None,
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
    num_samples : int | None, optional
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

    _check_gathered(simu, "vizir.save_simu")

    if len(types) != len(results):
        raise ValueError("types must give one solution type per result.")

    # sample the results
    Niter = simu.num_iterations
    if num_samples is None:
        num_samples = Niter

    # init sols files and make checks
    for result, type in zip(results, types):
        with open(
            paths.join(folder, f"{result}.sols", mkdir=True), "w", encoding="utf-8"
        ) as file:
            # do nothing
            pass
        assert type in SOLUTION_TYPES

    with simu._iter_visit():
        for i in _sampled_iterations(Niter, num_samples):
            # Update simulation iteration
            simu.set_iter(i)

            for result, type in zip(results, types):
                # get dofs_values
                dofs_values = simu.result(result, at_nodes=True).ravel()
                Ndpn = dofs_values.size // simu.mesh.num_nodes
                assembly_e = simu.mesh.get_assembly(Ndpn)

                # init sols file
                with open(
                    paths.join(folder, f"{result}.sols"), "a", encoding="utf-8"
                ) as file:
                    filename = f"{result}.{i}"

                    # save the solution
                    solution_file = _write_solution_file(
                        simu.mesh,
                        dofs_values,  # type: ignore [arg-type]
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
        mesh_file = medit.save_mesh(simu.mesh, folder, "mesh")

    sols_files = " ".join([f"{paths.join(folder, result)}.sols" for result in results])
    command = f"vizir4 -in {mesh_file} -sols {sols_files}"

    return command
