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
from ._utils import _Init_obj, _Sampled_iterations

if TYPE_CHECKING:
    from ..simulations._simu import _Simu
    from ..fem._mesh import Mesh


# ----------------------------------------------
# Paraview
# ----------------------------------------------
def Save_simu(
    simu: "_Simu",
    folder: str,
    N: int = 200,
    *,
    results: Sequence[str] = (),
    details: bool = False,
    elementFields: Sequence[str] = (),
) -> str:
    """Generates the paraview (.pvd and .vtu/.pvtu files) with a simu.

    Parameters
    ----------
    simu : _Simu
        Simulation
    folder: str
        folder in which we will create the Paraview folder
    N : int, optional
        Maximal number of iterations displayed, by default 200
    results: Sequence[str], optional
        node fields saved on top of the default ones, by default ()
    details: bool, optional
        details of nodesField and elementsField used in the .vtu
    elementFields: Sequence[str], optional
        element fields saved on top of the default ones, by default ()

    Returns
    -------
    str
        Path to the .pvd file.
    """

    print("\n")

    simu = _Init_obj(simu)[0]  # type: ignore

    availableResults = simu.results_available()
    unavailable = [f for f in (*results, *elementFields) if f not in availableResults]
    if unavailable:
        raise ValueError(
            f"Save_simu: {unavailable} not available, must be in {availableResults}"
        )

    if mpi.SIZE > 1 and simu.is_gathered:
        raise Exception(
            "Save_simu: simu.isgathered must be False on all ranks when mpi.SIZE > 1. "
            "Calling simu._gather() before Save_simu causes rank 0 to hold the full global mesh "
            "while other ranks keep their partitions; the resulting .pvtu references all pieces, "
            "so ParaView renders the full mesh plus every partition — producing duplicate elements "
            "and corrupted fields."
        )

    Niter = simu.num_iterations
    N = np.min([Niter, N])
    iterations = _Sampled_iterations(Niter, N)

    folder = paths.join(folder, "Paraview")

    os.makedirs(folder, exist_ok=True)

    if mpi.SIZE > 1:
        mpi.COMM.Barrier()  # ensure folder exists before all ranks proceed

    defaultNodeFields, defaultElementFields = simu.results_node_fields_element_fields(
        details
    )
    savedNodeFields = list(dict.fromkeys([*defaultNodeFields, *results]))
    savedElementFields = list(dict.fromkeys([*defaultElementFields, *elementFields]))

    if len(savedNodeFields) == 0 and len(savedElementFields) == 0:
        terminal.print_error(
            "The simulation has no solution fields to display in paraview."
        )

    pvFiles: list[str] = []
    times = []
    tic = Tic()

    with simu._iter_visit():
        for i, iter in enumerate(iterations):
            simu.set_iter(iter)

            # get nodeResults
            nodeResults: dict[str, _types.AnyArray] = {}
            for nodeField in savedNodeFields:
                array = simu.result(nodeField, True)
                nodeField = nodeField.removesuffix("_matrix")
                nodeResults[nodeField] = array

            # get elementResults, on the mesh of this iteration
            Ne = simu.mesh.num_elements
            elementResults: dict[str, _types.AnyArray] = {}
            for elementField in savedElementFields:
                array = simu.result(elementField, False)
                if array.size / Ne == 6:
                    array = array.reshape(Ne, -1)[:, VTK_ORDER]
                elementResults[elementField] = array

            pvFiles.append(
                __Make_vtu(simu.mesh, folder, iter, nodeResults, elementResults)
            )

            times.append(tic.tac("Paraview", "Make vtu", False))

            iteration = i + 1
            rmTime = Tic.get_remaining_time(iteration, N, times[-1])

            iteration = str(iteration).zfill(len(str(N)))
            terminal.print_color(
                f"Generate paraview {iteration}/{N} {rmTime}     ", end="\r"
            )

    print("\n")

    tic = Tic()

    pvdFile = os.path.join(folder, "simulation")
    if mpi.RANK == 0:
        __Make_pvd(pvdFile, pvFiles, iterations.tolist())

    tic.tac("Paraview", "Make pvd", False)

    return pvdFile + ".pvd"


def _Save_mesh(
    mesh: "Mesh",
    folder: str,
    N: int,
    nodeFields: dict[str, list[_types.AnyArray]] | None = None,
    elementFields: dict[str, list[_types.AnyArray]] | None = None,
):
    """Generates the paraview (.pvd and .vtu/.pvtu files) with a mesh.

    Parameters
    ----------
    mesh : Mesh
        mesh
    folder: str
        folder in which we will create the Paraview folder
    N : int
        number of iterations
    nodeFields: dict[str, list[_types.AnyArray]], optional
        Additional nodeFields, by default {}
    elementFields: dict[str, list[_types.AnyArray]], optional
        Additional elementFields, by default {}
    """
    if elementFields is None:
        elementFields = {}
    if nodeFields is None:
        nodeFields = {}
    print("\n")

    folder = paths.join(folder, "Paraview")

    os.makedirs(folder, exist_ok=True)

    if mpi.SIZE > 1:
        mpi.COMM.Barrier()  # ensure folder exists before all ranks proceed

    pvFiles: list[str] = []
    times = []
    tic = Tic()

    for i in range(N):
        nodeResults = {
            nodeField: results[i] for nodeField, results in nodeFields.items()
        }
        elementResults = {
            elementField: results[i] for elementField, results in elementFields.items()
        }

        pvFiles.append(__Make_vtu(mesh, folder, i, nodeResults, elementResults))

        times.append(tic.tac("Paraview", "Make vtu", False))

        iteration = i + 1
        rmTime = Tic.get_remaining_time(iteration, N, times[-1])

        iteration = str(iteration).zfill(len(str(N)))
        terminal.print_color(
            f"Generate paraview {iteration}/{N} {rmTime}     ", end="\r"
        )

    print("\n")

    tic = Tic()

    if mpi.RANK == 0:
        __Make_pvd(os.path.join(folder, "simulation"), pvFiles, list(range(N)))

    tic.tac("Paraview", "Make pvd", False)


# ----------------------------------------------
# Functions
# ----------------------------------------------
# Offset calculator: 4-byte uint32 header + biteSize * count data bytes.
def CalcOffset(offset, count, biteSize=4):
    return offset + 4 + biteSize * count


def __Make_vtu(
    mesh: "Mesh",
    folder: str,
    iter: int,
    nodeResults: dict[str, _types.AnyArray],
    elementResults: dict[str, _types.AnyArray],
) -> str:
    """Generates the .vtu file for this rank and, when mpi.SIZE > 1, the .pvtu
    descriptor (rank 0 only). Returns the path to reference in the .pvd."""

    rank_folder = paths.rank_dir(folder)

    os.makedirs(rank_folder, exist_ok=True)

    filename = paths.join(rank_folder, f"solution_{iter}.vtu")

    # get mesh data
    Ne = mesh.num_elements
    Ncoords = mesh.num_nodes
    inDim = mesh.in_dim

    # Several element groups can share the main dimension (e.g. QUAD4 + TRI3). VTK represents such heterogeneous grids with a per-cell `types` array and cumulative `offsets`, so the cells are built by iterating over the groups (this collapses to the single-type case for a uniform mesh). The groups share one point set -- mesh.nodes, the union of their nodes, sorted -- with a local-compacted numbering, which works in serial and in MPI (where mesh.nodes are this rank's nodes, ghosts included).
    nodes = mesh.nodes
    Nn = nodes.size
    coordinates = mesh.coord[nodes].ravel()

    list_connect: list[_types.IntArray] = []
    list_types: list[_types.IntArray] = []
    list_nPe_e: list[_types.IntArray] = []  # node count per cell, to build the offsets
    list_ghostCells: list[np.ndarray] = []
    # get_list_group_elem order matches mesh.num_elements / element results
    for groupElem in mesh.get_list_group_elem(mesh.dim):
        elemType = groupElem.elem_type
        nPe = groupElem.num_nodes_per_element

        # reorder gmsh idx to vtk indexes
        if elemType in DICT_EASYFEA_TO_VTK_INDEXES:
            vtkIndexes = DICT_EASYFEA_TO_VTK_INDEXES[elemType]
        else:
            vtkIndexes = np.arange(nPe).tolist()
        # map node ids to the shared compacted numbering (equivalent to groupElem._nodes_idx since mesh.nodes is sorted)
        connect_e = np.searchsorted(nodes, groupElem.connect[:, vtkIndexes])
        list_connect.append(connect_e.ravel())
        list_types.append(
            np.full(
                groupElem.num_elements, DICT_ELEMTYPE_TO_VTK[elemType].value, dtype=int
            )
        )
        list_nPe_e.append(np.full(groupElem.num_elements, nPe, dtype=np.uint64))

        # Ghost data (MPI only): vtkGhostType marks cells/points shared with neighbours; value 1 means duplicate cells or points.
        if mpi.SIZE > 1:
            gc = np.ones(groupElem.num_elements, dtype=np.uint8)
            gc[mpi._owned(groupElem._element_owners, groupElem.rank)] = 0
            list_ghostCells.append(gc)

    # connect as a vector (e.g (n1^1, n2^1, n3^1, ..., n1^e, n2^e, n3^e))
    connect = np.concatenate(list_connect)
    types = np.concatenate(list_types)
    connect_offsets = np.cumsum(np.concatenate(list_nPe_e), dtype=np.uint64)

    ghostCells: _types.IntArray = None
    ghostPoints: _types.IntArray = None
    if mpi.SIZE > 1:
        ghostCells = np.concatenate(list_ghostCells)
        ghostPoints = np.ones(Nn, dtype=np.uint8)
        space = mesh._get_function_space()
        is_owned = np.zeros(mesh.num_nodes, dtype=bool)
        is_owned[mpi._owned(space._dof_owners, space.rank)] = True
        ghostPoints[is_owned[nodes]] = 0

    globalPointIds = mesh.global_nodes[nodes].astype(np.uint64)

    endian_paraview = "LittleEndian"  # 'LittleEndian' 'BigEndian'

    with open(filename, "w", encoding="utf-8") as file:
        file.write('<?xml version="1.0" ?>\n')
        file.write(
            f'<VTKFile type="UnstructuredGrid" version="0.1" byte_order="{endian_paraview}">\n'
        )
        file.write("\t<UnstructuredGrid>\n")
        file.write(f'\t\t<Piece NumberOfPoints="{Nn}" NumberOfCells="{Ne}">\n')

        # Specify the nodes values
        file.write('\t\t\t<PointData scalars="scalar"> \n')
        offset = 0
        list_values_n: list[_types.FloatArray] = []
        nodeFields_meta: dict[str, int] = {}
        for nodeField, nodeValues in nodeResults.items():
            assert isinstance(nodeValues, np.ndarray), (
                "nodeValues must be a numpy array."
            )

            dof_n = nodeValues.size // Ncoords

            nodeValues = nodeValues.reshape(-1, dof_n)[nodes].ravel()

            if dof_n == 2 and inDim == 2:
                # add new array for z values
                # otherwise we won't be able to plot the deformed mesh
                nodeValues = np.concatenate(
                    (nodeValues.reshape(Nn, 2), np.zeros((Nn, 1))), axis=1
                )
                dof_n = 3

            list_values_n.append(nodeValues.ravel())
            nodeFields_meta[nodeField] = dof_n

            file.write(
                f'\t\t\t\t<DataArray type="Float64" Name="{nodeField}" NumberOfComponents="{dof_n}" format="appended" offset="{offset}" />\n'
            )
            offset = CalcOffset(offset, nodeValues.size, 8)

        if ghostPoints is not None:
            file.write(
                f'\t\t\t\t<DataArray type="UInt8" Name="vtkGhostType" NumberOfComponents="1" format="appended" offset="{offset}" />\n'
            )
            offset = CalcOffset(offset, Nn, 1)
            file.write(
                f'\t\t\t\t<DataArray type="UInt64" Name="GlobalPointIds" NumberOfComponents="1" format="appended" offset="{offset}" />\n'
            )
            offset = CalcOffset(offset, Nn, 8)

        file.write("\t\t\t</PointData> \n")

        # Specify the elements values
        file.write("\t\t\t<CellData> \n")
        list_values_e: list[_types.FloatArray] = []
        elementFields_meta: dict[str, int] = {}
        for elementField, elementValues in elementResults.items():
            assert isinstance(elementValues, np.ndarray), (
                "elementValues must be a numpy array."
            )

            list_values_e.append(elementValues.ravel())

            dof_n = elementValues.size // Ne
            elementFields_meta[elementField] = dof_n

            file.write(
                f'\t\t\t\t<DataArray type="Float64" Name="{elementField}" NumberOfComponents="{dof_n}" format="appended" offset="{offset}" />\n'
            )
            offset = CalcOffset(offset, elementValues.size, 8)

        if ghostCells is not None:
            file.write(
                f'\t\t\t\t<DataArray type="UInt8" Name="vtkGhostType" NumberOfComponents="1" format="appended" offset="{offset}" />\n'
            )
            offset = CalcOffset(offset, Ne, 1)

        file.write("\t\t\t</CellData> \n")

        # Points / Nodes coordinates
        file.write("\t\t\t<Points>\n")
        # NumberOfComponents must be "3"
        file.write(
            f'\t\t\t\t<DataArray type="Float64" NumberOfComponents="3" format="appended" offset="{offset}" />\n'
        )
        offset = CalcOffset(offset, coordinates.size, 8)
        file.write("\t\t\t</Points>\n")

        # Elements -> Connectivity matrix
        file.write("\t\t\t<Cells>\n")
        file.write(
            f'\t\t\t\t<DataArray type="UInt64" Name="connectivity" format="appended" offset="{offset}" />\n'
        )
        offset = CalcOffset(offset, connect.size, 8)
        file.write(
            f'\t\t\t\t<DataArray type="UInt64" Name="offsets" format="appended" offset="{offset}" />\n'
        )
        offset = CalcOffset(offset, connect_offsets.size, 8)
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
        for nodeValues in list_values_n:
            __WriteBinary(8 * nodeValues.size, "uint32", file)
            __WriteBinary(nodeValues, "float64", file)

        # Ghost point arrays (uint8 + int64, MPI only)
        if ghostPoints is not None:
            __WriteBinary(ghostPoints.size, "uint32", file)  # byte count = Nn * 1
            __WriteBinary(ghostPoints, "uint8", file)
            # byte count = Nn * 8
            __WriteBinary(8 * globalPointIds.size, "uint32", file)
            __WriteBinary(globalPointIds, "uint64", file)

        # Element values (float64)
        for elementValues in list_values_e:
            __WriteBinary(8 * elementValues.size, "uint32", file)
            __WriteBinary(elementValues, "float64", file)

        # Ghost cell array (uint8, MPI only)
        if ghostCells is not None:
            __WriteBinary(ghostCells.size, "uint32", file)  # byte count = Ne * 1
            __WriteBinary(ghostCells, "uint8", file)

        # Node coordinates (float64)
        __WriteBinary(8 * coordinates.size, "uint32", file)
        __WriteBinary(coordinates, "float64", file)

        # Connectivity (uint64)
        __WriteBinary(8 * connect.size, "uint32", file)
        __WriteBinary(connect, "uint64", file)

        # Offsets (uint64)
        __WriteBinary(8 * Ne, "uint32", file)
        __WriteBinary(connect_offsets, "uint64", file)

        # Element types (int8)
        __WriteBinary(types.size, "uint32", file)
        __WriteBinary(types, "int8", file)

    with open(filename, "a", encoding="utf-8") as file:
        file.write("\n\t</AppendedData>\n")
        file.write("</VTKFile> \n")

    if mpi.SIZE > 1:
        mpi.COMM.Barrier()  # wait for all ranks to finish writing their .vtu

        if mpi.RANK == 0:
            piece_files = [
                paths.join(folder, f"Rank{r}", f"solution_{iter}.vtu")
                for r in range(mpi.SIZE)
            ]
            return __Make_pvtu(
                paths.join(folder, f"solution_{iter}"),
                piece_files,
                nodeFields_meta,
                elementFields_meta,
                ghostLevel=1,
            )
        else:
            return ""

    else:
        return filename


def __Make_pvd(filename: str, pvFiles: list[str], timesteps: list[int]):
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

        for t, pvFile in zip(timesteps, pvFiles):
            pvFile = pvFile.replace(dir, ".")
            file.write(
                f'\t\t<DataSet timestep="{t}" group="" part="1" file="{pvFile}"/>\n'
            )

        file.write("\t</Collection>\n")
        file.write("</VTKFile>\n")

    tic.tac("Paraview", "Make pvd", False)


def __Make_pvtu(
    filename: str,
    piece_files: list[str],
    nodeFields_meta: dict[str, int],
    elementFields_meta: dict[str, int],
    ghostLevel: int = 0,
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
        file.write(f'\t<PUnstructuredGrid GhostLevel="{ghostLevel}">\n')

        file.write("\t\t<PPointData>\n")
        file.writelines(
            f'\t\t\t<PDataArray type="Float64" Name="{name}" NumberOfComponents="{n_comp}"/>\n'
            for name, n_comp in nodeFields_meta.items()
        )
        if ghostLevel > 0:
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
            for name, n_comp in elementFields_meta.items()
        )
        if ghostLevel > 0:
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


def __WriteBinary(value, type: str, file):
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
