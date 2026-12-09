# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Gmsh meshes (.msh)."""

from __future__ import annotations
import os
import sys
from typing import TYPE_CHECKING, Sequence
import gmsh
import numpy as np

from ..utilities import paths, terminal, _types
from ..utilities._requires import create_requires_decorator
from ..fem._mesh import Mesh
from ._utils import _get_sampled_iterations
from ._meshio import (
    requires_meshio,
    _easyfea_to_meshio,
    _meshio_to_easyfea,
    _get_dict_tags_converter,
)

if TYPE_CHECKING:
    import meshio
    from ..simulations._simu import _Simu

requires_matplotlib = create_requires_decorator("matplotlib")


@requires_meshio
def save_mesh(
    mesh: Mesh, folder: str, name: str, *, use_binary: bool | None = None
) -> str:
    """Converts EasyFEA mesh to Gmsh format.

    Parameters
    ----------
    mesh : Mesh
        EasyFEA mesh object.
    folder : str
        Directory to save the Gmsh file.
    name : str
        The name of the Gmsh file, without the extension.
    use_binary : bool, optional
        Whether to save as binary, by default None (text).

    Returns
    -------
    str
        Path to the saved Gmsh file.

    Examples
    --------
    >>> from easyfea import io
    >>> io.gmsh.save_mesh(mesh, folder="results", name="my_mesh")
    """

    import meshio

    assert isinstance(mesh, Mesh), "mesh must be a EasyFEA mesh!"

    dict_tags_converter = _get_dict_tags_converter(mesh)

    # gmsh:physical is the only key meshio writes as an element reference; anything else lands
    # in $ElementData, where the references are lost and the zeroed gmsh:physical wins on read
    meshio_mesh = _easyfea_to_meshio(mesh, dict_tags_converter, "gmsh:physical")

    # gmsh resolves a physical group through the geometrical entities it holds, so leaving
    # gmsh:geometrical unset puts every element in entity 0 and each group then covers the whole
    # mesh. Giving each tag its own entity keeps the groups apart, which is what
    # Mesher.create_mesh_from_file reads back through getNodesForPhysicalGroup.
    meshio_mesh.cell_data["gmsh:geometrical"] = [
        data.copy() for data in meshio_mesh.cell_data["gmsh:physical"]
    ]

    filename = paths.join(folder, f"{name}.msh", mkdir=True)

    terminal.print_color(f"\nCreation of: {filename}", "green")

    meshio.gmsh.write(filename, meshio_mesh, "2.2", bool(use_binary))
    # Error with 4.1

    return filename


@requires_meshio
def load_mesh(path: str) -> Mesh:
    """Converts Gmsh mesh to EasyFEA format.

    Args:
        path (str): Path to the Gmsh mesh file.

    Returns:
        Mesh: Converted EasyFEA mesh object.

    Examples
    --------
    >>> from easyfea import io
    >>> mesh = io.gmsh.load_mesh("mesh.msh")
    """

    import meshio

    meshio_mesh: meshio.Mesh = meshio.gmsh.read(path)

    if len(meshio_mesh.cells) == 0:
        terminal.print_error(
            f"The gmsh mesh:\n {path}\n does not contain any elements!"
        )
        return None  # type: ignore [return-value]

    mesh = _meshio_to_easyfea(meshio_mesh)

    return mesh


@requires_matplotlib
def save_simu(
    simu: _Simu,
    folder: str,
    num_samples: int = 200,
    *,
    results: Sequence[str] = (),
    details: bool = False,
    edgecolor: str = "black",
    plot_mesh: bool = True,
    show_axes: bool = False,
    open_gmsh: bool = False,
) -> str:
    """Save the simulation in gmsh.msh format: the mesh, then one nodal view per result, high-order elements included.

    Parameters
    ----------
    simu : _Simu
        simulation
    folder : str
        folder used to save the simu.msh file
    num_samples : int, optional
        Maximal number of iterations saved, by default 200
    results : Sequence[str], optional
        results saved on top of the default ones, by default ()
    details : bool, optional
        get default result values with details or not see `simu.Results_nodesField_elementsField(details)`, by default False
    edgecolor : str, optional
        color used to plot the edges, by default 'black'
    plot_mesh : bool, optional
        plot the mesh, by default True
    show_axes : bool, optional
        show the axes, by default False
    open_gmsh : bool, optional
        opens the gmsh window, by default False

    Returns
    -------
    str
        Path to the simu.msh file.
    """

    results = list(results)
    path = paths.join(folder, "simu.msh", mkdir=True)
    if os.path.exists(path):
        # each view is appended to the file
        os.remove(path)

    # get mesh informations
    mesh = simu.mesh

    from matplotlib.colors import to_rgb

    if not gmsh.isInitialized():
        gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 0)

    def get_color(c: str):
        """transform matplotlib color to rgb"""
        rgb = np.asarray(to_rgb(c)) * 255
        rgb = np.asarray(rgb, dtype=int)
        return rgb

    color_elems = get_color(edgecolor)

    # the views hold nodal data on this model, so high-order elements keep all their nodes
    model = "simu"
    gmsh.model.add(model)
    entity = gmsh.model.addDiscreteEntity(mesh.dim)
    node_tags = np.arange(1, mesh.num_nodes + 1)
    gmsh.model.mesh.addNodes(mesh.dim, entity, node_tags, mesh.coord.ravel())
    for group_elem in mesh.get_list_group_elem(mesh.dim):
        gmsh.model.mesh.addElementsByType(
            entity, group_elem.gmsh_id, [], (group_elem.connect + 1).ravel()
        )
    # the mesh draws the edges, curved for high-order elements; the views only the fields
    gmsh.option.setNumber("Mesh.SurfaceEdges", int(plot_mesh))
    gmsh.option.setNumber("Mesh.VolumeEdges", int(plot_mesh))
    gmsh.option.setNumber("Mesh.NumSubEdges", 8)
    gmsh.option.setNumber("Mesh.ColorCarousel", 0)
    for elements in (
        "Lines",
        "Triangles",
        "Quadrangles",
        "Tetrahedra",
        "Hexahedra",
        "Pyramids",
        "Prisms",
    ):
        gmsh.option.setColor(f"Mesh.{elements}", *color_elems)

    # get nodes and elements field to plot
    nodes_field, elements_field = simu.get_results_node_fields_element_fields(details)
    [
        results.append(result)  # type: ignore [func-returns-value]
        for result in (nodes_field + elements_field)
        if result not in results
    ]

    dict_results: dict[str, list[_types.FloatArray]] = {
        result: [] for result in results
    }

    num_iterations = simu.num_iterations
    iterations = _get_sampled_iterations(num_iterations, num_samples)

    with simu._iter_visit():
        for i in iterations:
            simu.set_iter(i)
            for result in results:
                dict_results[result].append(
                    np.asarray(simu.get_result(result))
                )  # raw nodal field

    def add_view(name: str, list_values: list[_types.FloatArray]):
        """Add a view; list_values holds one nodal field per iteration."""

        if name == "displacement_matrix_0":
            name = "ux"
        elif name == "displacement_matrix_1":
            name = "uy"
        elif name == "displacement_matrix_2":
            name = "uz"

        view = gmsh.view.add(name)

        gmsh.view.option.setNumber(view, "IntervalsType", 3)
        # (1: iso, 2: continuous, 3: discrete, 4: numeric)
        gmsh.view.option.setNumber(view, "NbIso", 10)

        if mesh.group_elem.order > 1:
            # draws high-order fields with their own interpolation, not linearly
            gmsh.view.option.setNumber(view, "AdaptVisualizationGrid", 1)
            gmsh.view.option.setNumber(view, "MaxRecursionLevel", mesh.group_elem.order)

        if show_axes:
            gmsh.view.option.setNumber(view, "Axes", 1)
            # (0: none, 1: simple axes, 2: box, 3: full grid, 4: open grid, 5: ruler)

        for step, values in enumerate(list_values):
            gmsh.view.addHomogeneousModelData(
                view, step, model, "NodeData", node_tags, values, time=step
            )

        # the mesh is written with the first view only
        gmsh.option.setNumber("PostProcessing.SaveMesh", int(not os.path.exists(path)))
        gmsh.view.write(view, path, True)

        return view

    for result, list_values in dict_results.items():
        num_iterations = len(list_values)

        if num_iterations == 0:
            continue

        dpn = np.reshape(list_values[0], (mesh.num_nodes, -1)).shape[1]

        if dpn == 1:
            add_view(result, list_values)
        else:
            [
                add_view(
                    result + f"_{n}",
                    [np.reshape(v, (mesh.num_nodes, -1))[:, n] for v in list_values],
                )
                for n in range(dpn)
            ]

    # gmsh reads simu.msh.opt when it opens simu.msh, so the views keep their options
    gmsh.write(path + ".opt")

    # Launch the GUI to see the results:
    if "-nopopup" not in sys.argv and open_gmsh:
        gmsh.fltk.run()

    gmsh.finalize()

    return path
