# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module providing an interface with PyVista (https://docs.pyvista.org/version/stable/).\n
https://docs.pyvista.org/api/plotting/plotting.html"""

from __future__ import annotations
from typing import Callable, TYPE_CHECKING, Any, Iterable
import numpy as np
from functools import singledispatch

# utilities
from ..utilities import paths, terminal, Tic, _types
from ..io._utils import (
    _check_gathered,
    _init_obj,
    _get_values,
    _get_space_coord,
    _sampled_iterations,
)
from ..io.pyvista import _get_pyvista_cell, easyfea_to_pyvista
from ._utils import (
    _Get_arrow_tails,
    _Get_bc_vectors,
    _Get_tags_to_draw,
    tab10_colors,
    PlotOptions,
    _Flatten_geoms,
    _Check_kwargs,
    _Gauss_points_averaged,
    _View_box,
    _Movie_fps,
)
from .. import geoms

# fem
from ..fem import GroupElemFactory

if TYPE_CHECKING:
    from typing import Unpack
    from ..simulations._simu import _Simu
    from ..fem._mesh import Mesh
    from ..fem._group_elem import _GroupElem

from ..utilities._requires import create_requires_decorator
from ..utilities import mpi

try:
    import pyvista as pv
except ImportError:
    pass
requires_pyvista = create_requires_decorator("matplotlib", "pyvista")


# pyvista spellings of our options, refused in **kwargs
_KWARGS_ALIASES: dict[str, tuple[str, ...]] = {
    "result": ("scalars",),
    "plotMesh": ("show_edges",),
    "edgecolor": ("edge_color",),
    "linewidth": ("line_width",),
    "plotNodes": ("show_vertices",),
    "nodeSize": ("point_size",),
    "alpha": ("opacity",),
    "nColors": ("n_colors",),
    "plotColorbar": ("show_scalar_bar",),
    "scalar_bar_kwargs": ("scalar_bar_args",),
    "showGrid": ("show_grid",),
}


@requires_pyvista
def Plot(
    obj: _Simu | Mesh | _GroupElem | Any,
    result: str | _types.FloatArray | dict | None = None,
    deformFactor: float = 0.0,
    coef: float = 1.0,
    nodeValues: bool = True,
    *,
    cmap: str = "jet",
    nColors: int = 256,
    clim: tuple[float, float] | None = None,
    colorbarTitle: str | None = None,
    plotColorbar: bool = True,
    verticalColorbar: bool = True,
    color: str | None = None,
    edgecolor: str = "k",
    linewidth: float | None = None,
    alpha: float = 1.0,
    plotMesh: bool = False,
    plotNodes: bool = False,
    nodeSize: float | None = None,
    title: str = "",
    label: str | None = None,
    showGrid: bool = False,
    bounds: _types.Numbers | None = None,
    plotter: pv.Plotter | None = None,
    style: str = "surface",
    scalar_bar_kwargs: dict | None = None,
    **kwargs,
):
    """Plots the object obj that can be either a simu, mesh, MultiBlock, PolyData.\\n
    If you want to plot the solution use plotter.show().

    Parameters
    ----------
    obj : _Simu | Mesh | _GroupElem | MultiBlock | PolyData | UnstructuredGrid
        The object to plot and will be transformed to a mesh
    result : str | _types.FloatArray | dict, optional
        Scalars used to “color” the mesh, an (Ne, nPg) array or a per-group parameter ``{_GroupElem: scalar | (Ne_g,) | (Ne_g, nPg)}`` (Gauss points averaged), by default None
    deformFactor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    coef : float, optional
        Coef to apply to the solution, by default 1.0
    nodeValues : bool, optional
        Displays result to nodes otherwise displays it to elements, by default True
    cmap : str, optional
        If a string, this is the name of the matplotlib colormap to use when mapping the scalars, by default "jet"\\n
        ["jet", "seismic", "binary"] -> https://matplotlib.org/stable/tutorials/colors/colormaps.html
    nColors : int, optional
        Number of colors to use when displaying scalars, by default 256
    clim : sequence[float], optional
        Two item color bar range for scalars. Defaults to minimum and maximum of scalars array. Example: [-1, 2], by default None
    colorbarTitle: str, optional
        colorbar title, by default None (the result's name)
    plotColorbar : bool, optional
        displays the colorbar, by default True
    verticalColorbar : bool, optional
        color bar is vertical, by default True
    color : str, optional
        Use to make the entire mesh have a single solid color, by default None
    edgecolor : str, optional
        The solid color to give the edges when plotMesh=True, by default 'k'
    linewidth : float, optional
        Thickness of lines. Only valid for wireframe and surface representations, by default None
    alpha : float | str | ndarray, optional
        Opacity of the mesh, by default 1.0
    plotMesh : bool, optional
        Shows the edges of a mesh. Does not apply to a wireframe representation, by default False
    plotNodes : bool, optional
        Shows the nodes, by default False
    nodeSize : float, optional
        Point size of the nodes plotted when plotNodes=True, by default None
    title : str, optional
        title, by default ""
    label : str, optional
        legend label, by default None
    showGrid : bool, optional
        Show the grid, by default False
    bounds : sequence[float], optional
        fixed view box (xmin, xmax, ymin, ymax, zmin, zmax), by default None (fits everything drawn)
    plotter : pv.Plotter, optional
        The pyvista plotter, by default None and create a new Plotter instance
    style : str, optional
        Visualization style of the mesh. One of the following: ['surface', 'wireframe', 'points', 'points_gaussian'], by default 'surface'
    scalar_bar_kwargs : dict, optional
        Extra scalar-bar options, merged over the ones built from ``colorbarTitle`` and ``verticalColorbar`` and taking precedence over them, by default None.
        Useful when the defaults are unreadable — a horizontal bar in a narrow subplot needs ``n_labels`` and ``fmt`` to stop the ticks overlapping::

            PyVista.Plot(simu, "uz", verticalColorbar=False,
                         scalar_bar_kwargs={"n_labels": 3, "fmt": "%.1e"})

        Note that pyvista keys scalar bars by title, so several bars in one figure need distinct ``title`` entries.
        Everything accepted by https://docs.pyvista.org/api/plotting/_autosummary/pyvista.plotter.add_scalar_bar
    **kwargs:
        Everything that can goes in add_mesh function https://docs.pyvista.org/version/stable/api/plotting/_autosummary/pyvista.Plotter.add_mesh.html#pyvista.Plotter.add_mesh, our options excepted

    Returns
    -------
    pv.Plotter
        The pyvista plotter

    Examples
    --------
    Von Mises stress in MPa (elastic simulation):

    >>> from EasyFEA import PyVista
    >>> plotter = PyVista.Plot(simu, result="Svm", coef=1e-6, colorbarTitle="σ_vm [MPa]")
    >>> plotter.show()

    With deformed mesh:

    >>> plotter = PyVista.Plot(simu, result="displacement_norm", deformFactor=100)
    >>> plotter.show()

    Mesh only (no scalar field):

    >>> plotter = PyVista.Plot(mesh)
    >>> plotter.show()
    """

    _Check_kwargs(kwargs, _KWARGS_ALIASES)

    tic = Tic()

    # initilize the obj to construct the grid
    edges = None  # element outlines drawn instead of vtk's edges, which split high-order cells
    if isinstance(obj, (pv.MultiBlock, pv.PolyData, pv.UnstructuredGrid)):
        inDim = 3
        pvMesh = obj
        result = result if result in pvMesh.array_names else None

    else:
        pvMesh = _pvMesh(obj, result, deformFactor, nodeValues)
        inDim = _init_obj(obj)[-1]
        if plotMesh:
            edges = _pvEdges(_init_obj(obj)[1], pvMesh.points)

    if pvMesh is None:
        # something do not work during the grid creation≠
        raise TypeError("Issue during UnstructuredGrid creation process")

    # apply coef to the array
    name = "array" if isinstance(result, (np.ndarray, dict)) else result
    name = None if pvMesh.n_arrays == 0 else name
    if name is not None:
        pvMesh[name] *= coef  # type: ignore [operator, call-overload]

    colorbarTitle = name if colorbarTitle is None else colorbarTitle

    if plotter is None:
        plotter = _Plotter()

    if verticalColorbar:
        pos = "position_x"
        val = 0.85
    else:
        pos = "position_y"
        val = 0.025

    # caller options win, so `scalar_bar_kwargs` can override the title, the orientation or the position as well as add to them
    scalar_bar_args = {
        "title": colorbarTitle,
        "vertical": verticalColorbar,
        pos: val,
    }
    if scalar_bar_kwargs is not None:
        scalar_bar_args.update(scalar_bar_kwargs)

    actor = plotter.add_mesh(
        pvMesh,
        scalars=name,
        color=color,
        show_edges=plotMesh and edges is None,
        edge_color=edgecolor,
        line_width=linewidth,
        show_vertices=plotNodes,
        point_size=nodeSize,
        opacity=alpha,
        style=style,  # type: ignore [arg-type]
        cmap=cmap,  # type: ignore [arg-type]
        n_colors=nColors,
        clim=clim,
        show_scalar_bar=plotColorbar if name is not None else None,
        scalar_bar_args=scalar_bar_args,  # type: ignore [arg-type]
        label=label,
        **kwargs,
    )

    if edges is not None:
        # pushes the faces back so that the outlines lying on them stay visible
        actor.mapper.SetResolveCoincidentTopologyToPolygonOffset()
        actor.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(1, 1)
        plotter.add_mesh(edges, color=edgecolor, line_width=linewidth)

    _Annotate(
        plotter,
        inDim,
        title,
        showGrid,
        bounds,
    )

    tic.tac("PyVista", "Plot")

    return plotter


@requires_pyvista
def Plot_Mesh(
    obj: _Simu | Mesh | Any,
    deformFactor: float = 0.0,
    *,
    color: str | None = "cyan",
    edgecolor: str = "black",
    linewidth: float | None = 0.5,
    alpha: float = 1.0,
    plotMesh: bool = True,
    plotNodes: bool = False,
    nodeSize: float | None = None,
    title: str = "",
    label: str | None = None,
    showGrid: bool = False,
    bounds: _types.Numbers | None = None,
    plotter: pv.Plotter | None = None,
):
    """Plots the mesh.

    Parameters
    ----------
    obj : _Simu | Mesh | MultiBlock | PolyData | UnstructuredGrid
        object containing the mesh
    deformFactor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    color: str, optional
        face colors, default 'cyan'
    edgecolor: str, optional
        edge color, default 'black'
    linewidth: float, optional
        line width, default 0.5
    alpha : float, optional
        face opacity, default 1.0
    plotMesh : bool, optional
        shows the edges, default True
    plotNodes : bool, optional
        shows the nodes, default False
    nodeSize : float, optional
        node size, default None
    title : str, optional
        title, by default ""
    label : str, optional
        legend label, by default None
    showGrid : bool, optional
        Show the grid, by default False
    bounds : sequence[float], optional
        fixed view box (xmin, xmax, ymin, ymax, zmin, zmax), by default None (fits everything drawn)
    plotter : pv.Plotter, optional
        The pyvista plotter, by default None and create a new Plotter instance

    Returns
    -------
    pv.Plotter
        The pyvista plotter

    Examples
    --------
    Undeformed mesh:

    >>> from EasyFEA import PyVista
    >>> plotter = PyVista.Plot_Mesh(mesh)
    >>> plotter.show()

    Deformed mesh with transparency:

    >>> plotter = PyVista.Plot_Mesh(simu, deformFactor=50, alpha=0.5)
    >>> plotter.show()
    """

    plotter = Plot(
        obj,
        None,
        deformFactor,
        color=color,
        edgecolor=edgecolor,
        linewidth=linewidth,
        alpha=alpha,
        plotMesh=plotMesh,
        plotNodes=plotNodes,
        nodeSize=nodeSize,
        title=title,
        label=label,
        showGrid=showGrid,
        bounds=bounds,
        plotter=plotter,
    )

    return plotter


@requires_pyvista
def Plot_Nodes(
    obj: _Simu | Mesh,
    nodes: _types.IntArray | None = None,
    showId: bool = False,
    *,
    deformFactor: float = 0.0,
    color: str | None = "red",
    alpha: float = 1.0,
    nodeSize: float | None = None,
    title: str = "",
    label: str | None = None,
    showGrid: bool = False,
    bounds: _types.Numbers | None = None,
    plotter: pv.Plotter | None = None,
):
    """Plots mesh's nodes.

    Parameters
    ----------
    obj : _Simu | Mesh
        object containing the mesh
    nodes : _types.IntArray, optional
        nodes to display, or a (n, 3) array of points, default None (all)
    showId : bool, optional
        display node numbers, default False
    deformFactor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    color : str, optional
        color, default 'red'
    alpha : float, optional
        opacity, default 1.0
    nodeSize : float, optional
        point size, default None
    title : str, optional
        title, by default ""
    label : str, optional
        label, by default None
    showGrid : bool, optional
        Show the grid, by default False
    bounds : sequence[float], optional
        fixed view box (xmin, xmax, ymin, ymax, zmin, zmax), by default None (fits everything drawn)
    plotter : pv.Plotter, optional
        The pyvista plotter, by default None and create a new Plotter instance

    Returns
    -------
    pv.Plotter
        The pyvista plotter
    """

    _, mesh, coord, inDim = _init_obj(obj, deformFactor)

    if nodes is None:
        nodes = mesh.nodes
        coord = coord[nodes]
    else:
        nodes = np.asarray(nodes)

        if nodes.ndim == 1:
            if nodes.size == 0:
                terminal.print_error("The list of nodes is empty.")
                return
            if nodes.size > mesh.num_nodes:
                terminal.print_error("The list of nodes must be of size <= mesh.Nn")
                return
            else:
                coord = coord[nodes]
        elif nodes.ndim == 2 and nodes.shape[1] == 3:
            coord = nodes  # type: ignore [assignment]
        else:
            terminal.print_error(
                "Nodes must be either a list of nodes or a matrix of 3D vectors of dimension (n, 3)."
            )
            return

    if plotter is None:
        plotter = Plot(
            obj,
            None,
            deformFactor,
            style="wireframe",
            color="k",
        )

    pvData = pv.PolyData(coord)  # type: ignore [arg-type]

    if showId:
        myLabels: list[str] = [f"{node}" for node in nodes]
        pvData["myLabels"] = myLabels  # type: ignore [type-var]
        plotter.add_point_labels(
            pvData,
            "myLabels",
            point_color=color,
            point_size=nodeSize,
            render_points_as_spheres=True,
        )
    else:
        plotter.add_mesh(
            pvData,
            color=color,
            opacity=alpha,
            point_size=nodeSize,
            label=label,
            render_points_as_spheres=True,
        )

    _Annotate(
        plotter,
        inDim,
        title,
        showGrid,
        bounds,
    )

    return plotter


@requires_pyvista
def Plot_Elements(
    obj: _Simu | Mesh,
    nodes: _types.IntArray | None = None,
    dimElem: int | None = None,
    showId: bool = False,
    *,
    deformFactor: float = 0.0,
    color: str | None = "red",
    edgecolor: str = "black",
    linewidth: float | None = None,
    alpha: float = 1.0,
    plotMesh: bool = False,
    plotNodes: bool = False,
    nodeSize: float | None = None,
    title: str = "",
    label: str | None = None,
    showGrid: bool = False,
    bounds: _types.Numbers | None = None,
    plotter: pv.Plotter | None = None,
):
    """Plots the mesh elements corresponding to the given nodes.

    Parameters
    ----------
    obj : _Simu | Mesh
        object containing the mesh
    nodes : _types.IntArray, optional
        nodes used by elements, default None (all elements)
    dimElem : int, optional
        dimension of elements, by default None (mesh.dim)
    showId : bool, optional
        display numbers, by default False
    deformFactor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    color : str, optional
        color used to display faces, by default 'red
    edgecolor : str, optional
        color used to display segments, by default 'black'
    linewidth : float, optional
        Thickness of lines, by default None
    alpha : float, optional
        transparency of faces, by default 1.0
    plotMesh : bool, optional
        shows the edges, by default False
    plotNodes : bool, optional
        shows the nodes, by default False
    nodeSize : float, optional
        node size, by default None
    title : str, optional
        title, by default ""
    label : str, optional
        label, by default None
    showGrid : bool, optional
        Show the grid, by default False
    bounds : sequence[float], optional
        fixed view box (xmin, xmax, ymin, ymax, zmin, zmax), by default None (fits everything drawn)
    plotter : pv.Plotter, optional
        The pyvista plotter, by default None and create a new Plotter instance

    Returns
    -------
    pv.Plotter
        The pyvista plotter
    """

    _, mesh, coord, inDim = _init_obj(obj, deformFactor)

    dimElem = mesh.dim if dimElem is None else dimElem

    if plotter is None:
        plotter = _Plotter()

    for groupElem in mesh.get_list_group_elem(dimElem):
        # get the elements associated with the nodes
        if nodes is not None and len(nodes) > 0:
            elements = groupElem.get_elements_nodes(nodes)
        else:
            elements = np.arange(groupElem.num_elements)

        if elements.size == 0:
            continue

        # construct the new group element by changing the connectivity matrix
        connect = groupElem.connect[elements]
        newGroupElem = GroupElemFactory.create(groupElem.elem_type, connect, coord)

        pvGroup = _pvMesh(newGroupElem)  # type: ignore [arg-type]

        Plot(
            pvGroup,
            color=color,
            edgecolor=edgecolor,
            linewidth=linewidth,
            alpha=alpha,
            plotMesh=plotMesh,
            plotNodes=plotNodes,
            nodeSize=nodeSize,
            label=label,
            plotter=plotter,
        )

        if showId:
            centers = np.mean(coord[groupElem.connect[elements]], axis=1)
            pvData = pv.PolyData(centers)
            myLabels = [f"{element}" for element in elements]
            pvData["myLabels"] = myLabels  # type: ignore [type-var]
            plotter.add_point_labels(
                pvData, "myLabels", point_color="k", render_points_as_spheres=True
            )

    _Annotate(
        plotter,
        inDim,
        title,
        showGrid,
        bounds,
    )

    return plotter


@requires_pyvista
def Plot_Arrows(
    obj: _Simu | Mesh,
    nodes: _types.IntArray,
    vectors: _types.FloatArray,
    deformFactor: float = 0.0,
    magnitudeCoef: float = 0.1,
    alpha: float = 1.0,
    color: str = "red",
    linewidth: float | None = None,
    label: str | None = None,
    plotter: pv.Plotter | None = None,
):
    """Plots the mesh elements corresponding to the given nodes.

    Parameters
    ----------
    obj : _Simu | Mesh
        object containing the mesh
    nodes : _types.IntArray
        mesh nodes
    vectors : _types.FloatArray
        vectors on nodes
    deformFactor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    magnitudeCoef : float, optional
        coef used to scale the average distance between the coordinates and the center, by default 0.1
    alpha : float, optional
        transparency of faces, by default 1.0
    color : str, optional
        color used to display faces, by default 'red
    linewidth : float, optional
        Thickness of lines, by default None
    label : str, optional
        label, by default None
    plotter : pv.Plotter, optional
        The pyvista plotter, by default None and create a new Plotter instance

    Returns
    -------
    pv.Plotter
        The pyvista plotter
    """

    _, mesh, coord, _ = _init_obj(obj, deformFactor)

    nodes = np.asarray(nodes, dtype=int)
    assert nodes.ndim == 1
    vectors = np.asarray(vectors, dtype=float)
    assert vectors.ndim == 2 and vectors.shape[0] == nodes.size

    if plotter is None:
        plotter = _Plotter()

    magnitude = mesh._get_realistic_vector_magnitude(magnitudeCoef)
    plotter.add_arrows(
        coord[nodes],  # type: ignore [arg-type]
        vectors,  # type: ignore [arg-type]
        magnitude,
        opacity=alpha,
        color=color,
        line_width=linewidth,
        label=label,
    )

    return plotter


@requires_pyvista
def Plot_BoundaryConditions(
    simu: _Simu,
    *,
    deformFactor: float = 0.0,
    alpha: float = 0.1,
    nodeSize: float | None = None,
    title: str = "Boundary conditions",
    showGrid: bool = False,
    plotLegend: bool = True,
    bounds: _types.Numbers | None = None,
    plotter: pv.Plotter | None = None,
):
    """Plots simulation's boundary conditions.

    Parameters
    ----------
    simu : Simu
        simulation
    deformFactor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    alpha : float, optional
        opacity of the mesh drawn underneath, default 0.1
    nodeSize : float, optional
        point size, default None
    title : str, optional
        title, by default "Boundary conditions"
    showGrid : bool, optional
        Show the grid, by default False
    plotLegend : bool, optional
        displays the legend, by default True
    bounds : sequence[float], optional
        fixed view box (xmin, xmax, ymin, ymax, zmin, zmax), by default None (fits everything drawn)
    plotter : pv.Plotter, optional
        The pyvista plotter, by default None and create a new Plotter instance, default None

    Returns
    -------
    pv.Plotter
        The pyvista plotter
    """

    tic = Tic()

    simu, mesh, coord, inDim = _init_obj(simu, deformFactor)  # type: ignore [assignment]

    if simu is None:
        terminal.print_error("simu must be a _Simu object")
        return

    # get dirichlet and neumann boundary conditions
    dirchlets = simu.bc_dirichlet
    boundaryConditions = dirchlets
    neumanns = simu.bc_neumann
    boundaryConditions.extend(neumanns)
    displays = (
        simu.bc_display
    )  # boundary conditions for display used for lagrangian boundary conditions
    boundaryConditions.extend(displays)

    if plotter is None:
        plotter = Plot_Elements(
            simu,
            None,
            1,
            deformFactor=deformFactor,
            color="k",
        )
        Plot(
            simu,
            None,
            deformFactor,
            alpha=alpha,
            color="gray",
            plotter=plotter,
        )

    colors = tab10_colors * np.ceil(len(boundaryConditions) / 10).astype(int)

    for bc, color in zip(boundaryConditions, colors):
        problemType = bc.problem_type
        unknowns = bc.unknowns
        dofs = bc.dofs
        nodes = bc.nodes
        description = bc.description
        nDir = len(unknowns)

        dof_n = simu.get_num_dofs_per_node(problemType)
        nDof = simu._get_function_space(problemType).num_nodes * dof_n

        # label
        unknowns_str = str(unknowns).replace("'", "")
        label = f"{description} {unknowns_str}"

        # every node, those a non-isoparametric space adds included
        nodes = np.asarray(list(set(nodes)), dtype=int)
        bcCoord = _get_space_coord(simu, problemType, coord, deformFactor)

        unknowns_rot = ["rx", "ry", "rz"]

        if dof_n == 1:
            # plot points, only one for a condition on every node
            isOnEveryNode = len(nodes) == nDof
            plotter.add_mesh(
                pv.PolyData(  # type: ignore [arg-type]
                    bcCoord.mean(0, keepdims=True) if isOnEveryNode else bcCoord[nodes]
                ),
                render_points_as_spheres=False,
                point_size=nodeSize,
                label=label,
                color=color,
            )

        else:
            # will try to display as an arrow
            # if dofsValues are null, will display as points

            # two display vectors (translation and rotation)
            start = bcCoord[nodes]
            vector, vectorRot = _Get_bc_vectors(simu, bc, nodes)
            isVector, isVectorRot = vector.any(), vectorRot.any()

            factor = mesh._get_realistic_vector_magnitude(0.1)

            if dofs.size / nDir > nDof / dof_n:
                # values are applied on every nodes of the mesh
                # the plot only one arrow
                factor = mesh._get_realistic_vector_magnitude(0.5)
                start = mesh.center
                vector = np.mean(vector, 0)
                vectorRot = np.mean(vectorRot, 0)
                tails = start - vector * factor
            else:
                tails = _Get_arrow_tails(
                    simu,
                    bc,
                    nodes,
                    start,
                    vector * factor,
                )

            # plot vector
            if not isVector:
                # vector is a matrix of zeros
                pvData = pv.PolyData(bcCoord[nodes])  # type: ignore [arg-type]
                plotter.add_mesh(
                    pvData,
                    render_points_as_spheres=True,
                    point_size=nodeSize,
                    label=label,
                    color=color,
                )
            else:
                plotter.add_arrows(
                    tails,
                    vector,
                    factor,
                    label=label,
                    color=color,  # type: ignore [arg-type]
                )

            if True in [direction in unknowns_rot for direction in unknowns]:
                # plot vectorRot
                if not isVectorRot:
                    # vectorRot is a matrix of zeros
                    pvData = pv.PolyData(bcCoord[nodes])  # type: ignore [arg-type]
                    plotter.add_mesh(
                        pvData,
                        render_points_as_spheres=True,
                        point_size=nodeSize,
                        label=label,
                        color=color,
                    )
                else:
                    # here the arrow will end at the node coordinates
                    plotter.add_arrows(
                        start,  # type: ignore [arg-type]
                        vectorRot,  # type: ignore [arg-type]
                        factor / 2,
                        label=label,
                        color=color,
                    )

    if plotLegend and len(boundaryConditions) > 0:
        plotter.add_legend(bcolor="white", face="o")  # type: ignore [call-arg]

    _Annotate(
        plotter,
        inDim,
        title,
        showGrid,
        bounds,
    )

    tic.tac("PyVista", "Plot_BoundaryConditions")

    return plotter


@requires_pyvista
def Plot_Tags(
    obj,
    *,
    deformFactor: float = 0.0,
    alpha: float = 1.0,
    linewidth: float | None = None,
    title: str = "",
    showId: bool = True,
    showGrid: bool = False,
    useColorCycler: bool = False,
    dimElems: list[int] | None = None,
    bounds: _types.Numbers | None = None,
    plotter: pv.Plotter | None = None,
) -> pv.Plotter:
    """Plots the mesh's elements tags, from volumes to points.

    Parameters
    ----------
    obj : _Simu | Mesh | _GroupElem
        object containing the mesh
    deformFactor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    alpha : float, optional
        opacity of the surfaces and volumes, times 0.3 in 3D or with useColorCycler, by default 1.0
    linewidth : float, optional
        width of the tagged lines, by default None (3)
    title : str, optional
        title, by default ""
    showId : bool, optional
        writes the tags, by default True
    showGrid : bool, optional
        Show the grid, by default False
    useColorCycler : bool, optional
        the highest surfaces or volumes drawn and their names loop on a color cycler, by default False
    dimElems : list[int], optional
        the dimensions to draw and name, the lines always being drawn, by default None (the mesh's two highest)
    bounds : sequence[float], optional
        fixed view box (xmin, xmax, ymin, ymax, zmin, zmax), by default None (fits everything drawn)
    plotter : pv.Plotter, optional
        The pyvista plotter, by default None and create a new Plotter instance.

    Returns
    -------
    pv.Plotter
        The pyvista plotter
    """

    tic = Tic()

    __, mesh, coord, inDim = _init_obj(obj, deformFactor)

    # check if there is available tags in the mesh
    nTtags = [
        np.max([len(groupElem.node_tags), len(groupElem.element_tags)])
        for groupElem in mesh.dict_group_elem.values()
    ]
    if np.max(nTtags) == 0:
        terminal.print_error(
            "There is no tags available in the mesh, so don't forget to use the '_set_physical_groups()' function before meshing your geometry with in the gmsh interface."
        )
        return None  # type: ignore [return-value]

    if plotter is None:
        plotter = _Plotter()

    Plot(
        obj,
        None,
        deformFactor,
        alpha=0.1,
        plotter=plotter,
    )

    for tag in _Get_tags_to_draw(
        mesh,
        coord,
        alpha,
        useColorCycler,
        dimElems,
    ):
        dim = tag.groupElem.dim
        cellType, connect = _get_pyvista_cell(tag.groupElem)
        grid = pv.UnstructuredGrid({cellType: connect[tag.elements]}, coord)

        if dim == 0:
            plotter.add_mesh(
                grid, color=tag.color, render_points_as_spheres=True, point_size=8
            )
        elif dim == 1:
            plotter.add_mesh(
                grid,
                color=tag.color,
                line_width=3 if linewidth is None else linewidth,
                render_lines_as_tubes=True,
            )
        else:
            plotter.add_mesh(
                grid,
                color=tag.color,
                opacity=tag.opacity,
                ambient=0.7,
                diffuse=0.3,
            )

        if showId and tag.namePosition is not None:
            # a point's name stays beside its marker, the others sit on their tag
            plotter.add_point_labels(
                tag.namePosition.reshape(1, 3),  # type: ignore [arg-type]
                [tag.name],  # type: ignore [arg-type]
                always_visible=True,
                show_points=False,
                font_size=16,
                bold=False,
                text_color=tag.nameColor,
                shape=None,
                background_color="white",
                background_opacity=0.85,
                justification_horizontal="left" if dim == 0 else "center",
                justification_vertical="bottom" if dim == 0 else "center",
            )

    tic.tac("PyVista", "Plot_Tags")

    _Annotate(
        plotter,
        inDim,
        title,
        showGrid,
        bounds,
    )

    return plotter


@requires_pyvista
def Plot_Geoms(
    *geoms: geoms._Geom | list[geoms._Geom],
    color: str | None = None,
    linewidth: float | None = 2,
    alpha: float = 1.0,
    title: str = "",
    label: str | None = None,
    showGrid: bool = False,
    plotLegend: bool = True,
    bounds: _types.Numbers | None = None,
    plotter: pv.Plotter | None = None,
    **kwargs,
) -> pv.Plotter:
    """Plots _Geom objects

    Parameters
    ----------
    *geoms : _Geom | list[_Geom]
        geom objects, or lists of them
    color : str, optional
        color of every geom, by default None (one color per geom)
    linewidth : float, optional
        Thickness of lines, by default 2
    alpha : float, optional
        opacity, by default 1.0
    title : str, optional
        title, by default ""
    label : str, optional
        legend label replacing each geom's name, by default None
    showGrid : bool, optional
        Show the grid, by default False
    plotLegend : bool,
        plot the legend, by default True
    bounds : sequence[float], optional
        fixed view box (xmin, xmax, ymin, ymax, zmin, zmax), by default None (fits everything drawn)
    plotter : pv.Plotter, optional
        The pyvista plotter, by default None and create a new Plotter instance
    **kwargs:
        Everything that can goes in Plot() and add_mesh function https://docs.pyvista.org/version/stable/api/plotting/_autosummary/pyvista.Plotter.add_mesh.html#pyvista.Plotter.add_mesh

    Returns
    -------
    pv.Plotter
        The pyvista plotter
    """

    geoms = _Flatten_geoms(geoms)  # type: ignore [assignment]

    if plotter is None:
        plotter = _Plotter()

    if color is None:
        colors = iter(tab10_colors * np.ceil(len(geoms) / 10).astype(int))
    else:
        colors = iter([color] * len(geoms))

    for geom, geomColor in zip(geoms, colors):
        dataSet = _pvGeom(geom)

        if dataSet is None:
            continue

        name = getattr(geom, "name", None) if label is None else label
        dataSets = dataSet if isinstance(dataSet, list) else [dataSet]
        for d, data in enumerate(dataSets):
            Plot(
                data,
                color=geomColor,
                linewidth=linewidth,
                alpha=alpha,
                label=name if d == 0 else None,
                plotter=plotter,
                **kwargs,
            )

    if plotLegend:
        plotter.add_legend(bcolor="white", face="o")  # type: ignore [call-arg]

    _Annotate(
        plotter,
        3,
        title,
        showGrid,
        bounds,
    )

    return plotter


# ----------------------------------------------
# Movie
# ----------------------------------------------
@mpi.rank0_only
@requires_pyvista
def Movie_simu(
    simu: _Simu,
    result: str,
    folder: str,
    filename: str = "video.gif",
    N: int = 200,
    deformFactor: float = 0.0,
    coef: float = 1.0,
    nodeValues: bool = True,
    *,
    fps: int | None = None,
    **kwargs: Unpack[PlotOptions],
) -> None:
    """Generates a movie from a simulation's result.

    Parameters
    ----------
    simu : _Simu
        simulation
    result : str
        result that you want to plot
    folder : str
        folder where you want to save the video
    filename : str, optional
        filename of the video with the extension (gif, mp4), by default 'video.gif'
    N : int, optional
        Maximal number of iterations displayed, by default 200
    deformFactor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    coef : float, optional
        Coef to apply to the solution, by default 1.0
    nodeValues : bool, optional
        Displays result to nodes otherwise displays it to elements, by default True
    fps : int, optional
        frames per second, by default 10 for a gif, 24 for a movie
    **kwargs:
        `Plot` options, e.g. `plotMesh`, `clim` or `bounds`
    """

    simu = _init_obj(simu)[0]  # type: ignore [assignment]

    if simu is None:
        terminal.print_error("Must give a simulation.")
        return

    _check_gathered(simu, "Movie_simu")

    Niter = simu.num_iterations
    iterations = _sampled_iterations(Niter, N)

    def DoAnim(plotter, i):
        simu.set_iter(iterations[i])
        Plot(simu, result, deformFactor, coef, nodeValues, plotter=plotter, **kwargs)
        plotter.add_title(f"{result} {iterations[i]:d}/{Niter - 1:d}")

    with simu._iter_visit():
        Movie_func(
            DoAnim,
            iterations.size,
            folder,
            filename,
            fps=fps,
        )


@mpi.rank0_only
@requires_pyvista
def Movie_func(
    func: Callable[[pv.Plotter, int], None],
    N: int,
    folder: str,
    filename: str = "video.gif",
    *,
    fps: int | None = None,
) -> None:
    """Generates the movie for the specified function.\\n
    This function will peform a loop in range(N); the view of the first frame is kept for the others.

    Parameters
    ----------
    func : Callable[[pv.Plotter, int], None]
        The function that will use in first argument the plotter and in second argument the iter step such that.\\n
        def func(plotter, i) -> None
    N : int
        number of iteration
    folder : str
        folder where you want to save the video
    filename : str, optional
        filename of the video with the extension (gif, mp4), by default 'video.gif'
    fps : int, optional
        frames per second, by default 10 for a gif, 24 for a movie
    """

    plotter = _Plotter(True)

    filename = paths.join(folder, filename, mkdir=True)

    if ".gif" in filename:
        plotter.open_gif(filename, fps=_Movie_fps(filename, fps))
    else:
        plotter.open_movie(filename, framerate=_Movie_fps(filename, fps))

    tic = Tic()
    print()

    for i in range(N):
        plotter.clear()

        func(plotter, i)

        # the view no longer moves: frames stay comparable
        setattr(plotter, _FROZEN_VIEW, True)

        plotter.write_frame()

        time = tic.tac("PyVista", "Movie_func", False)

        iteration = i + 1
        rmTime = Tic.get_remaining_time(iteration, N, time)

        iteration = str(iteration).zfill(len(str(N)))  # type: ignore [assignment]
        terminal.print_color(f"Generate movie {iteration}/{N} {rmTime}    ", end="\r")

    print()
    plotter.close()


# ----------------------------------------------
# Functions
# ----------------------------------------------


# view state kept on the plotter
_UPDATE_CAMERA = "_easyfea_update_camera"
_FROZEN_VIEW = "_easyfea_frozen_view"


@requires_pyvista
def _Plotter(off_screen=False, add_axes=True, shape=(1, 1), linkViews=True):
    plotter = pv.Plotter(off_screen=off_screen or pv.OFF_SCREEN, shape=shape)
    setattr(plotter, _UPDATE_CAMERA, True)
    if add_axes:
        plotter.add_axes()
    if linkViews:
        plotter.link_views()
    plotter.subplot(0, 0)
    return plotter


@requires_pyvista
def _Annotate(
    plotter: pv.Plotter,
    inDim: int,
    title: str = "",
    showGrid: bool = False,
    bounds: _types.Numbers | None = None,
) -> None:
    """Adds the title and grid, then frames the view on everything drawn, or on the fixed `bounds`."""
    if title != "":
        plotter.add_title(title)
    if showGrid:
        plotter.show_grid()  # type: ignore [call-arg]
    if getattr(plotter, _FROZEN_VIEW, False):
        return
    if getattr(plotter, _UPDATE_CAMERA, False):
        # orientation, once per plotter
        _setCameraPosition(plotter, inDim)
        setattr(plotter, _UPDATE_CAMERA, False)
    if bounds is not None:
        if inDim == 2:
            plotter.enable_parallel_projection()  # type: ignore [call-arg]
        plotter.reset_camera(bounds=_View_box(bounds).ravel())  # type: ignore [call-arg]
    else:
        plotter.reset_camera()  # type: ignore [call-arg]


@requires_pyvista
def _setCameraPosition(
    plotter: pv.Plotter,
    inDim: int,
    camera_position="xy",
    roll=0,
    elevation=25,
    azimuth=10,
    bounds=None,
):
    """Sets the camera position, then controls the camera and resets the clipping range if `inDim == 3`.\n
    https://docs.pyvista.org/api/core/camera.html#controlling-camera-rotation

    Parameters
    ----------
    plotter : pv.Plotter
        pyvista plotter
    inDim : int
        dimension in which the objects lies.
    camera_position : str, optional
        camera position of the active render window., by default "xy"
    roll : int, optional
        this will spin the camera about its axis., by default 0
    elevation : int, optional
        the vertical rotation of the scene, by default 25
    azimuth : int, optional
        the azimuth of the camera, by default 10
    bounds : tuple, optional
        fixed view box (xmin, xmax, ymin, ymax, zmin, zmax) to frame the camera on, analogous to matplotlib's xlim/ylim/zlim; keeps the view steady across frames instead of refitting to the (deforming) scene bounds. by default None (fit the scene). For a 2D view only the first four entries matter; pass (…, 0, 0) for the z range.
    """
    # see
    plotter.camera_position = camera_position
    if inDim == 3:
        plotter.camera.roll = roll
        plotter.camera.elevation = elevation
        plotter.camera.azimuth = azimuth
        plotter.camera.reset_clipping_range()

    if bounds is not None:
        # Frame the camera on a fixed bounding box (like matplotlib xlim/ylim/zlim).
        # reset_camera fits the box along the current view direction and sets a
        # sensible clipping range from it; aspect ratio is preserved (VTK cannot
        # stretch axes independently), so the non-limiting axis shows a bit extra.
        if inDim == 2:
            plotter.enable_parallel_projection()  # type: ignore [call-arg]
        plotter.reset_camera(bounds=bounds)  # type: ignore [call-arg]


@requires_pyvista
def _pvMesh(
    obj: _Simu | Mesh | _GroupElem,
    result: str | _types.AnyArray | dict | None = None,
    deformFactor=0.0,
    nodeValues=True,
    clipAxis=None,
    clipCenter=None,
) -> pv.UnstructuredGrid:
    """Creates the pyvista mesh from obj (_Simu, Mesh and _GroupElem objects)"""

    simu, mesh, coord, __ = _init_obj(obj, deformFactor)
    result = _Gauss_points_averaged(mesh, result)

    unstructuredGrid = easyfea_to_pyvista(mesh, coord, use_all_elements=False)

    values = _get_values(simu, mesh, result, nodeValues)  # type: ignore [arg-type]

    # Add the result
    if isinstance(result, str) and result != "":
        unstructuredGrid[result] = values
        unstructuredGrid.set_active_scalars(result)

    elif isinstance(result, np.ndarray):
        name = "array"  # here result is an array
        unstructuredGrid[name] = values
        unstructuredGrid.set_active_scalars(name)

    if clipAxis is not None:
        clipCenter = mesh.center if clipCenter is None else clipCenter
        unstructuredGrid = unstructuredGrid.clip(clipAxis, origin=clipCenter)

    return unstructuredGrid


def _pvEdges(mesh: Mesh, points: _types.FloatArray) -> pv.PolyData | None:
    """Element outlines through their mid-side nodes: every element in 2D, the boundary faces in 3D; None for a line mesh."""

    if mesh.dim < 2:
        return None

    # (Nf, nPoly) contour loops, padded with their first node to one length
    list_loops = []
    for groupElem in mesh.get_list_group_elem(mesh.dim):
        surfaces = groupElem.surfaces  # (nFace, nPoly)
        list_loops.append(groupElem.connect[:, surfaces].reshape(-1, surfaces.shape[1]))
    nPoly = max(loops.shape[1] for loops in list_loops)
    loops = np.concatenate(
        [
            np.pad(
                loops,
                ((0, 0), (0, nPoly - loops.shape[1])),
                mode="edge",
            )
            for loops in list_loops
        ]
    )

    if mesh.dim == 3:
        # a face shared by two elements is inside; faces compare by their distinct nodes,
        # as the padding differs ([a, b, c, c] for a tetra, [a, b, c, a] for a prism)
        keys = np.sort(loops, axis=1)
        keys[:, 1:][np.diff(keys, axis=1) == 0] = -1
        _, inverse, counts = np.unique(
            np.sort(keys, axis=1),
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        loops = loops[counts[inverse.ravel()] == 1]

    # closed polylines: [nPoly + 1, i0, ..., i_nPoly-1, i0]
    lines = np.column_stack(
        [np.full(len(loops), nPoly + 1), loops, loops[:, 0]]
    ).ravel()

    return pv.PolyData(points, lines=lines)


@singledispatch
def _pvGeom(geom) -> pv.DataSet | list[pv.DataSet]:
    terminal.print_error(
        "geom must be in [Point, Line, Domain, Circle, CircleArc, Contour, Points]"
    )
    return None  # type: ignore [return-value]


@_pvGeom.register
def _(line: geoms.Line):
    return pv.Line(line.pt1.coord, line.pt2.coord)  # type: ignore [arg-type]


@_pvGeom.register
def _(circleArc: geoms.CircleArc):
    return pv.CircularArc(
        pointa=circleArc.pt1.coord,  # type: ignore [arg-type]
        pointb=circleArc.pt2.coord,  # type: ignore [arg-type]
        center=circleArc.center.coord,  # type: ignore [arg-type]
        negative=circleArc.coef == -1,
    )


@_pvGeom.register
def _(geom: geoms.Point):
    return pv.PolyData(geom.coord)


@_pvGeom.register
def _(geom: geoms.Domain):
    xMin, xMax = geom.pt1.x, geom.pt2.x
    yMin, yMax = geom.pt1.y, geom.pt2.y
    zMin, zMax = geom.pt1.z, geom.pt2.z
    return pv.Box((xMin, xMax, yMin, yMax, zMin, zMax)).outline()


@_pvGeom.register
def _(geom: geoms.Circle):
    arc1 = pv.CircularArc(
        pointa=geom.pt1.coord,  # type: ignore [arg-type]
        pointb=geom.pt3.coord,  # type: ignore [arg-type]
        center=geom.center.coord,  # type: ignore [arg-type]
    )
    arc2 = pv.CircularArc(
        pointa=geom.pt1.coord,  # type: ignore [arg-type]
        pointb=geom.pt3.coord,  # type: ignore [arg-type]
        center=geom.center.coord,  # type: ignore [arg-type]
        negative=True,
    )
    return [arc1, arc2]


@_pvGeom.register
def _(geom: geoms.Points):
    geoms = geom.get_contour().geoms[:-1]
    dataSets: list[pv.DataSet] = []
    for geom in geoms:
        newData = _pvGeom(geom)
        if isinstance(newData, Iterable):
            dataSets.extend(newData)
        else:
            dataSets.append(newData)
    return dataSets


@_pvGeom.register
def _(geom: geoms.Contour):
    geoms = geom.geoms
    dataSets: list[pv.DataSet] = []
    for geom in geoms:
        newData = _pvGeom(geom)
        if isinstance(newData, Iterable):
            dataSets.extend(newData)
        else:
            dataSets.append(newData)
    return dataSets
