# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""This module allows you to save a simulation's results on Paraview (https://www.paraview.org/)."""

import os
import numpy as np
from typing import TYPE_CHECKING, Sequence

# utilities
from ..utilities import terminal, paths, Tic
from ..utilities import mpi

from ..utilities import _types
from ..fem._kelvin_mandel import VTK_ORDER
from ._vtk import DICT_EASYFEA_TO_VTK_INDEXES, DICT_ELEMTYPE_TO_VTK
from ._utils import _init_obj, _get_sampled_iterations

if TYPE_CHECKING:
    from ..simulations._simu import _Simu
    from ..fem._mesh import Mesh


# ----------------------------------------------
# Paraview
# ----------------------------------------------
def save_simu(
    simu: "_Simu",
    folder: str,
    num_samples: int = 200,
    *,
    results: Sequence[str] = (),
    details: bool = False,
    element_fields: Sequence[str] = (),
) -> str:
    """Generates the paraview (.pvd and .vtu/.pvtu files) with a simu.

    Parameters
    ----------
    simu : _Simu
        Simulation
    folder: str
        folder in which we will create the Paraview folder
    num_samples : int, optional
        Maximal number of iterations displayed, by default 200
    results: Sequence[str], optional
        node fields saved on top of the default ones, by default ()
    details: bool, optional
        details of nodesField and elementsField used in the .vtu
    element_fields: Sequence[str], optional
        element fields saved on top of the default ones, by default ()

    Returns
    -------
    str
        Path to the .pvd file.
    """

    print("\n")

    simu = _init_obj(simu)[0]  # type: ignore

    available_results = simu.get_results_available()
    unavailable = [f for f in (*results, *element_fields) if f not in available_results]
    if unavailable:
        raise ValueError(
            f"save_simu: {unavailable} not available, must be in {available_results}"
        )

    if mpi.SIZE > 1 and simu.is_gathered:
        raise Exception(
            "save_simu: simu.isgathered must be False on all ranks when mpi.SIZE > 1. "
            "Calling simu._gather() before save_simu causes rank 0 to hold the full global mesh "
            "while other ranks keep their partitions; the resulting .pvtu references all pieces, "
            "so ParaView renders the full mesh plus every partition — producing duplicate elements "
            "and corrupted fields."
        )

    num_iterations = simu.num_iterations
    num_samples = np.min([num_iterations, num_samples])
    iterations = _get_sampled_iterations(num_iterations, num_samples)

    folder = paths.join(folder, "Paraview")

    os.makedirs(folder, exist_ok=True)

    if mpi.SIZE > 1:
        mpi.barrier(mpi.COMM)  # ensure folder exists before all ranks proceed

    default_node_fields, default_element_fields = (
        simu.get_results_node_fields_element_fields(details)
    )
    saved_node_fields = list(dict.fromkeys([*default_node_fields, *results]))
    saved_element_fields = list(
        dict.fromkeys([*default_element_fields, *element_fields])
    )

    if len(saved_node_fields) == 0 and len(saved_element_fields) == 0:
        terminal.print_error(
            "The simulation has no solution fields to display in paraview."
        )

    pv_files: list[str] = []
    times = []
    tic = Tic()

    with simu._iter_visit():
        for i, iter in enumerate(iterations):
            simu.set_iter(iter)

            # get node_results
            node_results: dict[str, _types.AnyArray] = {}
            for node_field in saved_node_fields:
                array = simu.get_result(node_field, True)
                node_field = node_field.removesuffix("_matrix")
                node_results[node_field] = array

            # get element_results, on the mesh of this iteration
            ne = simu.mesh.num_elements
            element_results: dict[str, _types.AnyArray] = {}
            for element_field in saved_element_fields:
                array = simu.get_result(element_field, False)
                if array.size / ne == 6:
                    array = array.reshape(ne, -1)[:, VTK_ORDER]
                element_results[element_field] = array

            pv_files.append(
                __make_vtu(simu.mesh, folder, iter, node_results, element_results)
            )

            times.append(tic.tac("Paraview", "Make vtu", False))

            iteration = i + 1
            rm_time = Tic.get_remaining_time(iteration, num_samples, times[-1])

            iteration = str(iteration).zfill(len(str(num_samples)))
            terminal.print_color(
                f"Generate paraview {iteration}/{num_samples} {rm_time}     ", end="\r"
            )

    print("\n")

    tic = Tic()

    pvd_file = os.path.join(folder, "simulation")
    if mpi.RANK == 0:
        __make_pvd(pvd_file, pv_files, iterations.tolist())

    tic.tac("Paraview", "Make pvd", False)

    return pvd_file + ".pvd"


def _save_mesh(
    mesh: "Mesh",
    folder: str,
    n: int,
    node_fields: dict[str, list[_types.AnyArray]] | None = None,
    element_fields: dict[str, list[_types.AnyArray]] | None = None,
):
    """Generates the paraview (.pvd and .vtu/.pvtu files) with a mesh.

    Parameters
    ----------
    mesh : Mesh
        mesh
    folder: str
        folder in which we will create the Paraview folder
    n : int
        number of iterations
    node_fields: dict[str, list[_types.AnyArray]], optional
        Additional node_fields, by default {}
    element_fields: dict[str, list[_types.AnyArray]], optional
        Additional element_fields, by default {}
    """
    if element_fields is None:
        element_fields = {}
    if node_fields is None:
        node_fields = {}
    print("\n")

    folder = paths.join(folder, "Paraview")

    os.makedirs(folder, exist_ok=True)

    if mpi.SIZE > 1:
        mpi.barrier(mpi.COMM)  # ensure folder exists before all ranks proceed

    pv_files: list[str] = []
    times = []
    tic = Tic()

    for i in range(n):
        node_results = {
            node_field: results[i] for node_field, results in node_fields.items()
        }
        element_results = {
            element_field: results[i]
            for element_field, results in element_fields.items()
        }

        pv_files.append(__make_vtu(mesh, folder, i, node_results, element_results))

        times.append(tic.tac("Paraview", "Make vtu", False))

        iteration = i + 1
        rm_time = Tic.get_remaining_time(iteration, n, times[-1])

        iteration = str(iteration).zfill(len(str(n)))
        terminal.print_color(
            f"Generate paraview {iteration}/{n} {rm_time}     ", end="\r"
        )

    print("\n")

    tic = Tic()

    if mpi.RANK == 0:
        __make_pvd(os.path.join(folder, "simulation"), pv_files, list(range(n)))

    tic.tac("Paraview", "Make pvd", False)


# ----------------------------------------------
# Functions
# ----------------------------------------------
# Offset calculator: 4-byte uint32 header + byte_size * count data bytes.
def compute_offset(offset, count, byte_size=4):
    return offset + 4 + byte_size * count


def __make_vtu(
    mesh: "Mesh",
    folder: str,
    iter: int,
    node_results: dict[str, _types.AnyArray],
    element_results: dict[str, _types.AnyArray],
) -> str:
    """Generates the .vtu file for this rank and, when mpi.SIZE > 1, the .pvtu
    descriptor (rank 0 only). Returns the path to reference in the .pvd."""

    rank_folder = paths._get_rank_dir(folder)

    os.makedirs(rank_folder, exist_ok=True)

    filename = paths.join(rank_folder, f"solution_{iter}.vtu")

    # get mesh data
    ne = mesh.num_elements
    num_coords = mesh.num_nodes
    in_dim = mesh.in_dim

    # Several element groups can share the main dimension (e.g. QUAD4 + TRI3). VTK represents such heterogeneous grids with a per-cell `types` array and cumulative `offsets`, so the cells are built by iterating over the groups (this collapses to the single-type case for a uniform mesh). The groups share one point set -- mesh.nodes, the union of their nodes, sorted -- with a local-compacted numbering, which works in serial and in MPI (where mesh.nodes are this rank's nodes, ghosts included).
    nodes = mesh.nodes
    nn = nodes.size
    coordinates = mesh.coord[nodes].ravel()

    list_connect: list[_types.IntArray] = []
    list_types: list[_types.IntArray] = []
    list_npe_e: list[_types.IntArray] = []  # node count per cell, to build the offsets
    list_ghost_cells: list[np.ndarray] = []
    # get_list_group_elem order matches mesh.num_elements / element results
    for group_elem in mesh.get_list_group_elem(mesh.dim):
        elem_type = group_elem.elem_type
        npe = group_elem.num_nodes_per_element

        # reorder gmsh idx to vtk indexes
        if elem_type in DICT_EASYFEA_TO_VTK_INDEXES:
            vtk_indexes = DICT_EASYFEA_TO_VTK_INDEXES[elem_type]
        else:
            vtk_indexes = np.arange(npe).tolist()
        # map node ids to the shared compacted numbering (equivalent to group_elem._nodes_idx since mesh.nodes is sorted)
        connect_e = np.searchsorted(nodes, group_elem.connect[:, vtk_indexes])
        list_connect.append(connect_e.ravel())
        list_types.append(
            np.full(
                group_elem.num_elements,
                DICT_ELEMTYPE_TO_VTK[elem_type].value,
                dtype=int,
            )
        )
        list_npe_e.append(np.full(group_elem.num_elements, npe, dtype=np.uint64))

        # Ghost data (MPI only): vtkGhostType marks cells/points shared with neighbours; value 1 means duplicate cells or points.
        if mpi.SIZE > 1:
            gc = np.ones(group_elem.num_elements, dtype=np.uint8)
            gc[mpi._get_owned(group_elem._element_owners, group_elem.rank)] = 0
            list_ghost_cells.append(gc)

    # connect as a vector (e.g (n1^1, n2^1, n3^1, ..., n1^e, n2^e, n3^e))
    connect = np.concatenate(list_connect)
    types = np.concatenate(list_types)
    connect_offsets = np.cumsum(np.concatenate(list_npe_e), dtype=np.uint64)

    ghost_cells: _types.IntArray = None
    ghost_points: _types.IntArray = None
    if mpi.SIZE > 1:
        ghost_cells = np.concatenate(list_ghost_cells)
        ghost_points = np.ones(nn, dtype=np.uint8)
        space = mesh._get_function_space()
        is_owned = np.zeros(mesh.num_nodes, dtype=bool)
        is_owned[mpi._get_owned(space._dof_owners, space.rank)] = True
        ghost_points[is_owned[nodes]] = 0

    global_point_ids = mesh.global_nodes[nodes].astype(np.uint64)

    endian_paraview = "LittleEndian"  # 'LittleEndian' 'BigEndian'

    with open(filename, "w", encoding="utf-8") as file:
        file.write('<?xml version="1.0" ?>\n')
        file.write(
            f'<VTKFile type="UnstructuredGrid" version="0.1" byte_order="{endian_paraview}">\n'
        )
        file.write("\t<UnstructuredGrid>\n")
        file.write(f'\t\t<Piece NumberOfPoints="{nn}" NumberOfCells="{ne}">\n')

        # Specify the nodes values
        file.write('\t\t\t<PointData scalars="scalar"> \n')
        offset = 0
        list_values_n: list[_types.FloatArray] = []
        node_fields_meta: dict[str, int] = {}
        for node_field, node_values in node_results.items():
            assert isinstance(node_values, np.ndarray), (
                "node_values must be a numpy array."
            )

            dpn = node_values.size // num_coords

            node_values = node_values.reshape(-1, dpn)[nodes].ravel()

            if dpn == 2 and in_dim == 2:
                # add new array for z values
                # otherwise we won't be able to plot the deformed mesh
                node_values = np.concatenate(
                    (node_values.reshape(nn, 2), np.zeros((nn, 1))), axis=1
                )
                dpn = 3

            list_values_n.append(node_values.ravel())
            node_fields_meta[node_field] = dpn

            file.write(
                f'\t\t\t\t<DataArray type="Float64" Name="{node_field}" NumberOfComponents="{dpn}" format="appended" offset="{offset}" />\n'
            )
            offset = compute_offset(offset, node_values.size, 8)

        if ghost_points is not None:
            file.write(
                f'\t\t\t\t<DataArray type="UInt8" Name="vtkGhostType" NumberOfComponents="1" format="appended" offset="{offset}" />\n'
            )
            offset = compute_offset(offset, nn, 1)
            file.write(
                f'\t\t\t\t<DataArray type="UInt64" Name="GlobalPointIds" NumberOfComponents="1" format="appended" offset="{offset}" />\n'
            )
            offset = compute_offset(offset, nn, 8)

        file.write("\t\t\t</PointData> \n")

        # Specify the elements values
        file.write("\t\t\t<CellData> \n")
        list_values_e: list[_types.FloatArray] = []
        element_fields_meta: dict[str, int] = {}
        for element_field, element_values in element_results.items():
            assert isinstance(element_values, np.ndarray), (
                "element_values must be a numpy array."
            )

            list_values_e.append(element_values.ravel())

            dpn = element_values.size // ne
            element_fields_meta[element_field] = dpn

            file.write(
                f'\t\t\t\t<DataArray type="Float64" Name="{element_field}" NumberOfComponents="{dpn}" format="appended" offset="{offset}" />\n'
            )
            offset = compute_offset(offset, element_values.size, 8)

        if ghost_cells is not None:
            file.write(
                f'\t\t\t\t<DataArray type="UInt8" Name="vtkGhostType" NumberOfComponents="1" format="appended" offset="{offset}" />\n'
            )
            offset = compute_offset(offset, ne, 1)

        file.write("\t\t\t</CellData> \n")

        # Points / Nodes coordinates
        file.write("\t\t\t<Points>\n")
        # NumberOfComponents must be "3"
        file.write(
            f'\t\t\t\t<DataArray type="Float64" NumberOfComponents="3" format="appended" offset="{offset}" />\n'
        )
        offset = compute_offset(offset, coordinates.size, 8)
        file.write("\t\t\t</Points>\n")

        # Elements -> Connectivity matrix
        file.write("\t\t\t<Cells>\n")
        file.write(
            f'\t\t\t\t<DataArray type="UInt64" Name="connectivity" format="appended" offset="{offset}" />\n'
        )
        offset = compute_offset(offset, connect.size, 8)
        file.write(
            f'\t\t\t\t<DataArray type="UInt64" Name="offsets" format="appended" offset="{offset}" />\n'
        )
        offset = compute_offset(offset, connect_offsets.size, 8)
        file.write(
            f'\t\t\t\t<DataArray type="Int8" Name="types" format="appended" offset="{offset}" />\n'
        )
        file.write("\t\t\t</Cells>\n")

        file.write("\t\t</Piece>\n")
        file.write("\t</UnstructuredGrid> \n")

        # Adding values
        file.write('\t<AppendedData encoding="raw"> \n_')

    # Add all values in binary (order must match XML DataArray declarations)
    with open(filename, "ab") as file:
        # Node values (float64)
        for node_values in list_values_n:
            __write_binary(8 * node_values.size, "uint32", file)
            __write_binary(node_values, "float64", file)

        # Ghost point arrays (uint8 + int64, MPI only)
        if ghost_points is not None:
            __write_binary(ghost_points.size, "uint32", file)  # byte count = nn * 1
            __write_binary(ghost_points, "uint8", file)
            # byte count = nn * 8
            __write_binary(8 * global_point_ids.size, "uint32", file)
            __write_binary(global_point_ids, "uint64", file)

        # Element values (float64)
        for element_values in list_values_e:
            __write_binary(8 * element_values.size, "uint32", file)
            __write_binary(element_values, "float64", file)

        # Ghost cell array (uint8, MPI only)
        if ghost_cells is not None:
            __write_binary(ghost_cells.size, "uint32", file)  # byte count = ne * 1
            __write_binary(ghost_cells, "uint8", file)

        # Node coordinates (float64)
        __write_binary(8 * coordinates.size, "uint32", file)
        __write_binary(coordinates, "float64", file)

        # Connectivity (uint64)
        __write_binary(8 * connect.size, "uint32", file)
        __write_binary(connect, "uint64", file)

        # Offsets (uint64)
        __write_binary(8 * ne, "uint32", file)
        __write_binary(connect_offsets, "uint64", file)

        # Element types (int8)
        __write_binary(types.size, "uint32", file)
        __write_binary(types, "int8", file)

    with open(filename, "a", encoding="utf-8") as file:
        file.write("\n\t</AppendedData>\n")
        file.write("</VTKFile> \n")

    if mpi.SIZE > 1:
        mpi.barrier(mpi.COMM)  # wait for all ranks to finish writing their .vtu

        if mpi.RANK == 0:
            piece_files = [
                paths.join(folder, f"Rank{r}", f"solution_{iter}.vtu")
                for r in range(mpi.SIZE)
            ]
            return __make_pvtu(
                paths.join(folder, f"solution_{iter}"),
                piece_files,
                node_fields_meta,
                element_fields_meta,
                ghost_level=1,
            )
        else:
            return ""

    else:
        return filename


def __make_pvd(filename: str, pv_files: list[str], timesteps: list[int]):
    """Makes .pvd file to link the .vtu or .pvtu files, each at its iteration index."""

    tic = Tic()

    endian_paraview = "LittleEndian"  # 'LittleEndian' 'BigEndian'

    filename = filename + ".pvd"

    dir = paths.dirname(filename)

    with open(filename, "w", encoding="utf-8") as file:
        file.write('<?xml version="1.0" ?>\n')
        file.write(
            f'<VTKFile type="Collection" version="0.1" byte_order="{endian_paraview}">\n'
        )
        file.write("\t<Collection>\n")

        for t, pv_file in zip(timesteps, pv_files):
            pv_file = pv_file.replace(dir, ".")
            file.write(
                f'\t\t<DataSet timestep="{t}" group="" part="1" file="{pv_file}"/>\n'
            )

        file.write("\t</Collection>\n")
        file.write("</VTKFile>\n")

    tic.tac("Paraview", "Make pvd", False)


def __make_pvtu(
    filename: str,
    piece_files: list[str],
    node_fields_meta: dict[str, int],
    element_fields_meta: dict[str, int],
    ghost_level: int = 0,
) -> str:
    """Generates a .pvtu parallel descriptor file referencing per-rank .vtu pieces.\n
    https://docs.vtk.org/en/latest/vtk_file_formats/vtkxml_file_format.html#parallel-file-formats
    """

    endian_paraview = "LittleEndian"
    pvtu_filename = filename + ".pvtu"
    dir = paths.dirname(pvtu_filename)

    with open(pvtu_filename, "w", encoding="utf-8") as file:
        file.write('<?xml version="1.0" ?>\n')
        file.write(
            f'<VTKFile type="PUnstructuredGrid" version="0.1" byte_order="{endian_paraview}">\n'
        )
        file.write(f'\t<PUnstructuredGrid GhostLevel="{ghost_level}">\n')

        file.write("\t\t<PPointData>\n")
        file.writelines(
            f'\t\t\t<PDataArray type="Float64" Name="{name}" NumberOfComponents="{n_comp}"/>\n'
            for name, n_comp in node_fields_meta.items()
        )
        if ghost_level > 0:
            file.write(
                '\t\t\t<PDataArray type="UInt8" Name="vtkGhostType" NumberOfComponents="1"/>\n'
            )
            file.write(
                '\t\t\t<PDataArray type="UInt64" Name="GlobalPointIds" NumberOfComponents="1"/>\n'
            )
        file.write("\t\t</PPointData>\n")

        file.write("\t\t<PCellData>\n")
        file.writelines(
            f'\t\t\t<PDataArray type="Float64" Name="{name}" NumberOfComponents="{n_comp}"/>\n'
            for name, n_comp in element_fields_meta.items()
        )
        if ghost_level > 0:
            file.write(
                '\t\t\t<PDataArray type="UInt8" Name="vtkGhostType" NumberOfComponents="1"/>\n'
            )
        file.write("\t\t</PCellData>\n")

        file.write("\t\t<PPoints>\n")
        file.write('\t\t\t<PDataArray type="Float64" NumberOfComponents="3"/>\n')
        file.write("\t\t</PPoints>\n")

        for piece_file in piece_files:
            rel = piece_file.replace(dir, ".")
            file.write(f'\t\t<Piece Source="{rel}"/>\n')

        file.write("\t</PUnstructuredGrid>\n")
        file.write("</VTKFile>\n")

    return pvtu_filename


def __write_binary(value, type: str, file):
    """Converts value (int or array) to binary."""

    if type == "uint32":
        value = np.uint32(value)
    elif type == "float32":
        value = np.float32(value)
    elif type == "float64":
        value = np.float64(value)
    elif type == "int32":
        value = np.int32(value)
    elif type == "int8":
        value = np.int8(value)
    elif type == "uint8":
        value = np.uint8(value)
    elif type == "int64":
        value = np.int64(value)
    elif type == "uint64":
        value = np.uint64(value)
    else:
        raise NotImplementedError

    file.write(value.tobytes())
