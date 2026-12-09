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
    _get_sampled_iterations,
)
from ..io.pyvista import _get_pyvista_cell, easyfea_to_pyvista
from ._utils import (
    _get_arrow_tails,
    _get_bc_vectors,
    _get_tags_to_draw,
    tab10_colors,
    PlotOptions,
    _flatten_geoms,
    _check_kwargs,
    _average_quadrature_points,
    _get_view_box,
    _get_movie_fps,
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
    "plot_mesh": ("show_edges",),
    "edgecolor": ("edge_color",),
    "linewidth": ("line_width",),
    "plot_nodes": ("show_vertices",),
    "node_size": ("point_size",),
    "alpha": ("opacity",),
    "num_colors": ("n_colors",),
    "plot_colorbar": ("show_scalar_bar",),
    "scalar_bar_kwargs": ("scalar_bar_args",),
}


@requires_pyvista
def plot(
    obj: _Simu | Mesh | _GroupElem | Any,
    result: str | _types.FloatArray | dict | None = None,
    deform_factor: float = 0.0,
    coef: float = 1.0,
    at_nodes: bool = True,
    *,
    cmap: str = "jet",
    num_colors: int = 256,
    clim: tuple[float, float] | None = None,
    colorbar_title: str | None = None,
    plot_colorbar: bool = True,
    vertical_colorbar: bool = True,
    color: str | None = None,
    edgecolor: str = "k",
    linewidth: float | None = None,
    alpha: float = 1.0,
    plot_mesh: bool = False,
    plot_nodes: bool = False,
    node_size: float | None = None,
    title: str = "",
    label: str | None = None,
    show_grid: bool = False,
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
        Scalars used to “color” the mesh, an (ne, nq) array or a per-group parameter ``{_GroupElem: scalar | (num_elements_g,) | (num_elements_g, nq)}`` (quadrature points averaged), by default None
    deform_factor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    coef : float, optional
        Coef to apply to the solution, by default 1.0
    at_nodes : bool, optional
        Displays result to nodes otherwise displays it to elements, by default True
    cmap : str, optional
        If a string, this is the name of the matplotlib colormap to use when mapping the scalars, by default "jet"\\n
        ["jet", "seismic", "binary"] -> https://matplotlib.org/stable/tutorials/colors/colormaps.html
    num_colors : int, optional
        Number of colors to use when displaying scalars, by default 256
    clim : sequence[float], optional
        Two item color bar range for scalars. Defaults to minimum and maximum of scalars array. Example: [-1, 2], by default None
    colorbar_title: str, optional
        colorbar title, by default None (the result's name)
    plot_colorbar : bool, optional
        displays the colorbar, by default True
    vertical_colorbar : bool, optional
        color bar is vertical, by default True
    color : str, optional
        Use to make the entire mesh have a single solid color, by default None
    edgecolor : str, optional
        The solid color to give the edges when plot_mesh=True, by default 'k'
    linewidth : float, optional
        Thickness of lines. Only valid for wireframe and surface representations, by default None
    alpha : float | str | ndarray, optional
        Opacity of the mesh, by default 1.0
    plot_mesh : bool, optional
        Shows the edges of a mesh. Does not apply to a wireframe representation, by default False
    plot_nodes : bool, optional
        Shows the nodes, by default False
    node_size : float, optional
        Point size of the nodes plotted when plot_nodes=True, by default None
    title : str, optional
        title, by default ""
    label : str, optional
        legend label, by default None
    show_grid : bool, optional
        Show the grid, by default False
    bounds : sequence[float], optional
        fixed view box (xmin, xmax, ymin, ymax, zmin, zmax), by default None (fits everything drawn)
    plotter : pv.Plotter, optional
        The pyvista plotter, by default None and create a new Plotter instance
    style : str, optional
        Visualization style of the mesh. One of the following: ['surface', 'wireframe', 'points', 'points_gaussian'], by default 'surface'
    scalar_bar_kwargs : dict, optional
        Extra scalar-bar options, merged over the ones built from ``colorbar_title`` and ``vertical_colorbar`` and taking precedence over them, by default None.
        Useful when the defaults are unreadable — a horizontal bar in a narrow subplot needs ``n_labels`` and ``fmt`` to stop the ticks overlapping::

            viz.pyvista.plot(simu, "uz", vertical_colorbar=False,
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

    >>> from easyfea import viz
    >>> plotter = viz.pyvista.plot(simu, result="Svm", coef=1e-6, colorbar_title="σ_vm [MPa]")
    >>> plotter.show()

    With deformed mesh:

    >>> plotter = viz.pyvista.plot(simu, result="displacement_norm", deform_factor=100)
    >>> plotter.show()

    Mesh only (no scalar field):

    >>> plotter = viz.pyvista.plot(mesh)
    >>> plotter.show()
    """

    _check_kwargs(kwargs, _KWARGS_ALIASES)

    tic = Tic()

    # initilize the obj to construct the grid
    edges = None  # element outlines drawn instead of vtk's edges, which split high-order cells
    if isinstance(obj, (pv.MultiBlock, pv.PolyData, pv.UnstructuredGrid)):
        in_dim = 3
        pv_mesh = obj
        result = result if result in pv_mesh.array_names else None

    else:
        pv_mesh = _create_pv_mesh(obj, result, deform_factor, at_nodes)
        in_dim = _init_obj(obj)[-1]
        if plot_mesh:
            edges = _create_pv_edges(_init_obj(obj)[1], pv_mesh.points)

    if pv_mesh is None:
        # something do not work during the grid creation≠
        raise TypeError("Issue during UnstructuredGrid creation process")

    # apply coef to the array
    name = "array" if isinstance(result, (np.ndarray, dict)) else result
    name = None if pv_mesh.n_arrays == 0 else name
    if name is not None:
        pv_mesh[name] *= coef  # type: ignore [operator, call-overload]

    colorbar_title = name if colorbar_title is None else colorbar_title

    if plotter is None:
        plotter = _get_plotter()

    if vertical_colorbar:
        pos = "position_x"
        val = 0.85
    else:
        pos = "position_y"
        val = 0.025

    # caller options win, so `scalar_bar_kwargs` can override the title, the orientation or the position as well as add to them
    scalar_bar_args = {
        "title": colorbar_title,
        "vertical": vertical_colorbar,
        pos: val,
    }
    if scalar_bar_kwargs is not None:
        scalar_bar_args.update(scalar_bar_kwargs)

    actor = plotter.add_mesh(
        pv_mesh,
        scalars=name,
        color=color,
        show_edges=plot_mesh and edges is None,
        edge_color=edgecolor,
        line_width=linewidth,
        show_vertices=plot_nodes,
        point_size=node_size,
        opacity=alpha,
        style=style,  # type: ignore [arg-type]
        cmap=cmap,  # type: ignore [arg-type]
        n_colors=num_colors,
        clim=clim,
        show_scalar_bar=plot_colorbar if name is not None else None,
        scalar_bar_args=scalar_bar_args,  # type: ignore [arg-type]
        label=label,
        **kwargs,
    )

    if edges is not None:
        # pushes the faces back so that the outlines lying on them stay visible
        actor.mapper.SetResolveCoincidentTopologyToPolygonOffset()
        actor.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(1, 1)
        plotter.add_mesh(edges, color=edgecolor, line_width=linewidth)

    _annotate(
        plotter,
        in_dim,
        title,
        show_grid,
        bounds,
    )

    tic.tac("PyVista", "plot")

    return plotter


@requires_pyvista
def plot_mesh(
    obj: _Simu | Mesh | Any,
    deform_factor: float = 0.0,
    *,
    color: str | None = "cyan",
    edgecolor: str = "black",
    linewidth: float | None = 0.5,
    alpha: float = 1.0,
    plot_mesh: bool = True,
    plot_nodes: bool = False,
    node_size: float | None = None,
    title: str = "",
    label: str | None = None,
    show_grid: bool = False,
    bounds: _types.Numbers | None = None,
    plotter: pv.Plotter | None = None,
):
    """Plots the mesh.

    Parameters
    ----------
    obj : _Simu | Mesh | MultiBlock | PolyData | UnstructuredGrid
        object containing the mesh
    deform_factor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    color: str, optional
        face colors, default 'cyan'
    edgecolor: str, optional
        edge color, default 'black'
    linewidth: float, optional
        line width, default 0.5
    alpha : float, optional
        face opacity, default 1.0
    plot_mesh : bool, optional
        shows the edges, default True
    plot_nodes : bool, optional
        shows the nodes, default False
    node_size : float, optional
        node size, default None
    title : str, optional
        title, by default ""
    label : str, optional
        legend label, by default None
    show_grid : bool, optional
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

    >>> from easyfea import viz
    >>> plotter = viz.pyvista.plot_mesh(mesh)
    >>> plotter.show()

    Deformed mesh with transparency:

    >>> plotter = viz.pyvista.plot_mesh(simu, deform_factor=50, alpha=0.5)
    >>> plotter.show()
    """

    plotter = plot(
        obj,
        None,
        deform_factor,
        color=color,
        edgecolor=edgecolor,
        linewidth=linewidth,
        alpha=alpha,
        plot_mesh=plot_mesh,
        plot_nodes=plot_nodes,
        node_size=node_size,
        title=title,
        label=label,
        show_grid=show_grid,
        bounds=bounds,
        plotter=plotter,
    )

    return plotter


@requires_pyvista
def plot_nodes(
    obj: _Simu | Mesh,
    nodes: _types.IntArray | None = None,
    show_id: bool = False,
    *,
    deform_factor: float = 0.0,
    color: str | None = "red",
    alpha: float = 1.0,
    node_size: float | None = None,
    title: str = "",
    label: str | None = None,
    show_grid: bool = False,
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
    show_id : bool, optional
        display node numbers, default False
    deform_factor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    color : str, optional
        color, default 'red'
    alpha : float, optional
        opacity, default 1.0
    node_size : float, optional
        point size, default None
    title : str, optional
        title, by default ""
    label : str, optional
        label, by default None
    show_grid : bool, optional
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

    _, mesh, coord, in_dim = _init_obj(obj, deform_factor)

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
                terminal.print_error(
                    "The list of nodes must be of size <= mesh.num_nodes"
                )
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
        plotter = plot(
            obj,
            None,
            deform_factor,
            style="wireframe",
            color="k",
        )

    pv_data = pv.PolyData(coord)  # type: ignore [arg-type]

    if show_id:
        my_labels: list[str] = [f"{node}" for node in nodes]
        pv_data["myLabels"] = my_labels  # type: ignore [type-var]
        plotter.add_point_labels(
            pv_data,
            "myLabels",
            point_color=color,
            point_size=node_size,
            render_points_as_spheres=True,
        )
    else:
        plotter.add_mesh(
            pv_data,
            color=color,
            opacity=alpha,
            point_size=node_size,
            label=label,
            render_points_as_spheres=True,
        )

    _annotate(
        plotter,
        in_dim,
        title,
        show_grid,
        bounds,
    )

    return plotter


@requires_pyvista
def plot_elements(
    obj: _Simu | Mesh,
    nodes: _types.IntArray | None = None,
    dim_elem: int | None = None,
    show_id: bool = False,
    *,
    deform_factor: float = 0.0,
    color: str | None = "red",
    edgecolor: str = "black",
    linewidth: float | None = None,
    alpha: float = 1.0,
    plot_mesh: bool = False,
    plot_nodes: bool = False,
    node_size: float | None = None,
    title: str = "",
    label: str | None = None,
    show_grid: bool = False,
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
    dim_elem : int, optional
        dimension of elements, by default None (mesh.dim)
    show_id : bool, optional
        display numbers, by default False
    deform_factor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    color : str, optional
        color used to display faces, by default 'red
    edgecolor : str, optional
        color used to display segments, by default 'black'
    linewidth : float, optional
        Thickness of lines, by default None
    alpha : float, optional
        transparency of faces, by default 1.0
    plot_mesh : bool, optional
        shows the edges, by default False
    plot_nodes : bool, optional
        shows the nodes, by default False
    node_size : float, optional
        node size, by default None
    title : str, optional
        title, by default ""
    label : str, optional
        label, by default None
    show_grid : bool, optional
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

    _, mesh, coord, in_dim = _init_obj(obj, deform_factor)

    dim_elem = mesh.dim if dim_elem is None else dim_elem

    if plotter is None:
        plotter = _get_plotter()

    for group_elem in mesh.get_list_group_elem(dim_elem):
        # get the elements associated with the nodes
        if nodes is not None and len(nodes) > 0:
            elements = group_elem.get_elements_nodes(nodes)
        else:
            elements = np.arange(group_elem.num_elements)

        if elements.size == 0:
            continue

        # construct the new group element by changing the connectivity matrix
        connect = group_elem.connect[elements]
        new_group_elem = GroupElemFactory.create(group_elem.elem_type, connect, coord)

        pv_group = _create_pv_mesh(new_group_elem)  # type: ignore [arg-type]

        plot(
            pv_group,
            color=color,
            edgecolor=edgecolor,
            linewidth=linewidth,
            alpha=alpha,
            plot_mesh=plot_mesh,
            plot_nodes=plot_nodes,
            node_size=node_size,
            label=label,
            plotter=plotter,
        )

        if show_id:
            centers = np.mean(coord[group_elem.connect[elements]], axis=1)
            pv_data = pv.PolyData(centers)
            my_labels = [f"{element}" for element in elements]
            pv_data["myLabels"] = my_labels  # type: ignore [type-var]
            plotter.add_point_labels(
                pv_data, "myLabels", point_color="k", render_points_as_spheres=True
            )

    _annotate(
        plotter,
        in_dim,
        title,
        show_grid,
        bounds,
    )

    return plotter


@requires_pyvista
def plot_arrows(
    obj: _Simu | Mesh,
    nodes: _types.IntArray,
    vectors: _types.FloatArray,
    deform_factor: float = 0.0,
    magnitude_coef: float = 0.1,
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
    deform_factor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    magnitude_coef : float, optional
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

    _, mesh, coord, _ = _init_obj(obj, deform_factor)

    nodes = np.asarray(nodes, dtype=int)
    assert nodes.ndim == 1
    vectors = np.asarray(vectors, dtype=float)
    assert vectors.ndim == 2 and vectors.shape[0] == nodes.size

    if plotter is None:
        plotter = _get_plotter()

    magnitude = mesh._get_realistic_vector_magnitude(magnitude_coef)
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
def plot_boundary_conditions(
    simu: _Simu,
    *,
    deform_factor: float = 0.0,
    alpha: float = 0.1,
    node_size: float | None = None,
    title: str = "Boundary conditions",
    show_grid: bool = False,
    plot_legend: bool = True,
    bounds: _types.Numbers | None = None,
    plotter: pv.Plotter | None = None,
):
    """Plots simulation's boundary conditions.

    Parameters
    ----------
    simu : Simu
        simulation
    deform_factor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    alpha : float, optional
        opacity of the mesh drawn underneath, default 0.1
    node_size : float, optional
        point size, default None
    title : str, optional
        title, by default "Boundary conditions"
    show_grid : bool, optional
        Show the grid, by default False
    plot_legend : bool, optional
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

    simu, mesh, coord, in_dim = _init_obj(simu, deform_factor)  # type: ignore [assignment]

    if simu is None:
        terminal.print_error("simu must be a _Simu object")
        return

    # get dirichlet and neumann boundary conditions
    dirchlets = simu.list_bc_dirichlet
    boundary_conditions = dirchlets
    neumanns = simu.list_bc_neumann
    boundary_conditions.extend(neumanns)
    displays = (
        simu.list_bc_display
    )  # boundary conditions for display used for lagrangian boundary conditions
    boundary_conditions.extend(displays)

    if plotter is None:
        plotter = plot_elements(
            simu,
            None,
            1,
            deform_factor=deform_factor,
            color="k",
        )
        plot(
            simu,
            None,
            deform_factor,
            alpha=alpha,
            color="gray",
            plotter=plotter,
        )

    colors = tab10_colors * np.ceil(len(boundary_conditions) / 10).astype(int)

    for bc, color in zip(boundary_conditions, colors):
        problem_type = bc.problem_type
        unknowns = bc.unknowns
        dofs = bc.dofs
        nodes = bc.nodes
        description = bc.description
        num_directions = len(unknowns)

        dpn = simu.get_num_dofs_per_node(problem_type)
        num_dofs = simu._get_function_space(problem_type).num_nodes * dpn

        # label
        unknowns_str = str(unknowns).replace("'", "")
        label = f"{description} {unknowns_str}"

        # every node, those a non-isoparametric space adds included
        nodes = np.asarray(list(set(nodes)), dtype=int)
        bc_coord = _get_space_coord(simu, problem_type, coord, deform_factor)

        unknowns_rot = ["rx", "ry", "rz"]

        if dpn == 1:
            # plot points, only one for a condition on every node
            is_on_every_node = len(nodes) == num_dofs
            plotter.add_mesh(
                pv.PolyData(  # type: ignore [arg-type]
                    bc_coord.mean(0, keepdims=True)
                    if is_on_every_node
                    else bc_coord[nodes]
                ),
                render_points_as_spheres=False,
                point_size=node_size,
                label=label,
                color=color,
            )

        else:
            # will try to display as an arrow
            # if dofs_values are null, will display as points

            # two display vectors (translation and rotation)
            start = bc_coord[nodes]
            vector, vector_rot = _get_bc_vectors(simu, bc, nodes)
            is_vector, is_vector_rot = vector.any(), vector_rot.any()

            factor = mesh._get_realistic_vector_magnitude(0.1)

            if dofs.size / num_directions > num_dofs / dpn:
                # values are applied on every nodes of the mesh
                # the plot only one arrow
                factor = mesh._get_realistic_vector_magnitude(0.5)
                start = mesh.center
                vector = np.mean(vector, 0)
                vector_rot = np.mean(vector_rot, 0)
                tails = start - vector * factor
            else:
                tails = _get_arrow_tails(
                    simu,
                    bc,
                    nodes,
                    start,
                    vector * factor,
                )

            # plot vector
            if not is_vector:
                # vector is a matrix of zeros
                pv_data = pv.PolyData(bc_coord[nodes])  # type: ignore [arg-type]
                plotter.add_mesh(
                    pv_data,
                    render_points_as_spheres=True,
                    point_size=node_size,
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
                # plot vector_rot
                if not is_vector_rot:
                    # vector_rot is a matrix of zeros
                    pv_data = pv.PolyData(bc_coord[nodes])  # type: ignore [arg-type]
                    plotter.add_mesh(
                        pv_data,
                        render_points_as_spheres=True,
                        point_size=node_size,
                        label=label,
                        color=color,
                    )
                else:
                    # here the arrow will end at the node coordinates
                    plotter.add_arrows(
                        start,  # type: ignore [arg-type]
                        vector_rot,  # type: ignore [arg-type]
                        factor / 2,
                        label=label,
                        color=color,
                    )

    if plot_legend and len(boundary_conditions) > 0:
        plotter.add_legend(bcolor="white", face="o")  # type: ignore [call-arg]

    _annotate(
        plotter,
        in_dim,
        title,
        show_grid,
        bounds,
    )

    tic.tac("PyVista", "plot_boundary_conditions")

    return plotter


@requires_pyvista
def plot_tags(
    obj,
    *,
    deform_factor: float = 0.0,
    alpha: float = 1.0,
    linewidth: float | None = None,
    title: str = "",
    show_id: bool = True,
    show_grid: bool = False,
    use_color_cycler: bool = False,
    dim_elems: list[int] | None = None,
    bounds: _types.Numbers | None = None,
    plotter: pv.Plotter | None = None,
) -> pv.Plotter:
    """Plots the mesh's elements tags, from volumes to points.

    Parameters
    ----------
    obj : _Simu | Mesh | _GroupElem
        object containing the mesh
    deform_factor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    alpha : float, optional
        opacity of the surfaces and volumes, times 0.3 in 3D or with use_color_cycler, by default 1.0
    linewidth : float, optional
        width of the tagged lines, by default None (3)
    title : str, optional
        title, by default ""
    show_id : bool, optional
        writes the tags, by default True
    show_grid : bool, optional
        Show the grid, by default False
    use_color_cycler : bool, optional
        the highest surfaces or volumes drawn and their names loop on a color cycler, by default False
    dim_elems : list[int], optional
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

    __, mesh, coord, in_dim = _init_obj(obj, deform_factor)

    # check if there is available tags in the mesh
    list_num_tags = [
        np.max([len(group_elem.node_tags), len(group_elem.element_tags)])
        for group_elem in mesh.dict_group_elem.values()
    ]
    if np.max(list_num_tags) == 0:
        terminal.print_error(
            "There is no tags available in the mesh, so don't forget to use the '_set_physical_groups()' function before meshing your geometry with in the gmsh interface."
        )
        return None  # type: ignore [return-value]

    if plotter is None:
        plotter = _get_plotter()

    plot(
        obj,
        None,
        deform_factor,
        alpha=0.1,
        plotter=plotter,
    )

    for tag in _get_tags_to_draw(
        mesh,
        coord,
        alpha,
        use_color_cycler,
        dim_elems,
    ):
        dim = tag.group_elem.dim
        cell_type, connect = _get_pyvista_cell(tag.group_elem)
        grid = pv.UnstructuredGrid({cell_type: connect[tag.elements]}, coord)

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

        if show_id and tag.name_position is not None:
            # a point's name stays beside its marker, the others sit on their tag
            plotter.add_point_labels(
                tag.name_position.reshape(1, 3),  # type: ignore [arg-type]
                [tag.name],  # type: ignore [arg-type]
                always_visible=True,
                show_points=False,
                font_size=16,
                bold=False,
                text_color=tag.name_color,
                shape=None,
                background_color="white",
                background_opacity=0.85,
                justification_horizontal="left" if dim == 0 else "center",
                justification_vertical="bottom" if dim == 0 else "center",
            )

    tic.tac("PyVista", "plot_tags")

    _annotate(
        plotter,
        in_dim,
        title,
        show_grid,
        bounds,
    )

    return plotter


@requires_pyvista
def plot_geoms(
    *geoms: geoms._Geom | list[geoms._Geom],
    color: str | None = None,
    linewidth: float | None = 2,
    alpha: float = 1.0,
    title: str = "",
    label: str | None = None,
    show_grid: bool = False,
    plot_legend: bool = True,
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
    show_grid : bool, optional
        Show the grid, by default False
    plot_legend : bool,
        plot the legend, by default True
    bounds : sequence[float], optional
        fixed view box (xmin, xmax, ymin, ymax, zmin, zmax), by default None (fits everything drawn)
    plotter : pv.Plotter, optional
        The pyvista plotter, by default None and create a new Plotter instance
    **kwargs:
        Everything that can goes in plot() and add_mesh function https://docs.pyvista.org/version/stable/api/plotting/_autosummary/pyvista.Plotter.add_mesh.html#pyvista.Plotter.add_mesh

    Returns
    -------
    pv.Plotter
        The pyvista plotter
    """

    geoms = _flatten_geoms(geoms)  # type: ignore [assignment]

    if plotter is None:
        plotter = _get_plotter()

    if color is None:
        colors = iter(tab10_colors * np.ceil(len(geoms) / 10).astype(int))
    else:
        colors = iter([color] * len(geoms))

    for geom, geom_color in zip(geoms, colors):
        data_set = _create_pv_geom(geom)

        if data_set is None:
            continue

        name = getattr(geom, "name", None) if label is None else label
        data_sets = data_set if isinstance(data_set, list) else [data_set]
        for d, data in enumerate(data_sets):
            plot(
                data,
                color=geom_color,
                linewidth=linewidth,
                alpha=alpha,
                label=name if d == 0 else None,
                plotter=plotter,
                **kwargs,
            )

    if plot_legend:
        plotter.add_legend(bcolor="white", face="o")  # type: ignore [call-arg]

    _annotate(
        plotter,
        3,
        title,
        show_grid,
        bounds,
    )

    return plotter


# ----------------------------------------------
# Movie
# ----------------------------------------------
@mpi.rank0_only
@requires_pyvista
def create_movie_simu(
    simu: _Simu,
    result: str,
    folder: str,
    filename: str = "video.gif",
    num_samples: int = 200,
    deform_factor: float = 0.0,
    coef: float = 1.0,
    at_nodes: bool = True,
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
    deform_factor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    coef : float, optional
        Coef to apply to the solution, by default 1.0
    at_nodes : bool, optional
        Displays result to nodes otherwise displays it to elements, by default True
    fps : int, optional
        frames per second, by default 10 for a gif, 24 for a movie
    **kwargs:
        `plot` options, e.g. `plot_mesh`, `clim` or `bounds`
    """

    simu = _init_obj(simu)[0]  # type: ignore [assignment]

    if simu is None:
        terminal.print_error("Must give a simulation.")
        return

    _check_gathered(simu, "create_movie_simu")

    num_iterations = simu.num_iterations
    iterations = _get_sampled_iterations(num_iterations, num_samples)

    def do_anim(plotter, i):
        simu.set_iter(iterations[i])
        plot(simu, result, deform_factor, coef, at_nodes, plotter=plotter, **kwargs)
        plotter.add_title(f"{result} {iterations[i]:d}/{num_iterations - 1:d}")

    with simu._iter_visit():
        create_movie_func(
            do_anim,
            iterations.size,
            folder,
            filename,
            fps=fps,
        )


@mpi.rank0_only
@requires_pyvista
def create_movie_func(
    func: Callable[[pv.Plotter, int], None],
    num_frames: int,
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

    plotter = _get_plotter(True)

    filename = paths.join(folder, filename, mkdir=True)

    if ".gif" in filename:
        plotter.open_gif(filename, fps=_get_movie_fps(filename, fps))
    else:
        plotter.open_movie(filename, framerate=_get_movie_fps(filename, fps))

    tic = Tic()
    print()

    for i in range(num_frames):
        plotter.clear()

        func(plotter, i)

        # the view no longer moves: frames stay comparable
        setattr(plotter, _FROZEN_VIEW, True)

        plotter.write_frame()

        time = tic.tac("PyVista", "create_movie_func", False)

        iteration = i + 1
        rm_time = Tic.get_remaining_time(iteration, num_frames, time)

        iteration = str(iteration).zfill(len(str(num_frames)))  # type: ignore [assignment]
        terminal.print_color(
            f"Generate movie {iteration}/{num_frames} {rm_time}    ", end="\r"
        )

    print()
    plotter.close()


# ----------------------------------------------
# Functions
# ----------------------------------------------


# view state kept on the plotter
_UPDATE_CAMERA = "_easyfea_update_camera"
_FROZEN_VIEW = "_easyfea_frozen_view"


@requires_pyvista
def _get_plotter(off_screen=False, add_axes=True, shape=(1, 1), link_views=True):
    plotter = pv.Plotter(off_screen=off_screen or pv.OFF_SCREEN, shape=shape)
    setattr(plotter, _UPDATE_CAMERA, True)
    if add_axes:
        plotter.add_axes()
    if link_views:
        plotter.link_views()
    plotter.subplot(0, 0)
    return plotter


@requires_pyvista
def _annotate(
    plotter: pv.Plotter,
    in_dim: int,
    title: str = "",
    show_grid: bool = False,
    bounds: _types.Numbers | None = None,
) -> None:
    """Adds the title and grid, then frames the view on everything drawn, or on the fixed `bounds`."""
    if title != "":
        plotter.add_title(title)
    if show_grid:
        plotter.show_grid()  # type: ignore [call-arg]
    if getattr(plotter, _FROZEN_VIEW, False):
        return
    if getattr(plotter, _UPDATE_CAMERA, False):
        # orientation, once per plotter
        _set_camera_position(plotter, in_dim)
        setattr(plotter, _UPDATE_CAMERA, False)
    if bounds is not None:
        if in_dim == 2:
            plotter.enable_parallel_projection()  # type: ignore [call-arg]
        plotter.reset_camera(bounds=_get_view_box(bounds).ravel())  # type: ignore [call-arg]
    else:
        plotter.reset_camera()  # type: ignore [call-arg]


@requires_pyvista
def _set_camera_position(
    plotter: pv.Plotter,
    in_dim: int,
    camera_position="xy",
    roll=0,
    elevation=25,
    azimuth=10,
    bounds=None,
):
    """Sets the camera position, then controls the camera and resets the clipping range if `in_dim == 3`.\n
    https://docs.pyvista.org/api/core/camera.html#controlling-camera-rotation

    Parameters
    ----------
    plotter : pv.Plotter
        pyvista plotter
    in_dim : int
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
    if in_dim == 3:
        plotter.camera.roll = roll
        plotter.camera.elevation = elevation
        plotter.camera.azimuth = azimuth
        plotter.camera.reset_clipping_range()

    if bounds is not None:
        # Frame the camera on a fixed bounding box (like matplotlib xlim/ylim/zlim).
        # reset_camera fits the box along the current view direction and sets a
        # sensible clipping range from it; aspect ratio is preserved (VTK cannot
        # stretch axes independently), so the non-limiting axis shows a bit extra.
        if in_dim == 2:
            plotter.enable_parallel_projection()  # type: ignore [call-arg]
        plotter.reset_camera(bounds=bounds)  # type: ignore [call-arg]


@requires_pyvista
def _create_pv_mesh(
    obj: _Simu | Mesh | _GroupElem,
    result: str | _types.AnyArray | dict | None = None,
    deform_factor=0.0,
    at_nodes=True,
    clip_axis=None,
    clip_center=None,
) -> pv.UnstructuredGrid:
    """Creates the pyvista mesh from obj (_Simu, Mesh and _GroupElem objects)"""

    simu, mesh, coord, __ = _init_obj(obj, deform_factor)
    result = _average_quadrature_points(mesh, result)

    unstructured_grid = easyfea_to_pyvista(mesh, coord, use_all_elements=False)

    values = _get_values(simu, mesh, result, at_nodes)  # type: ignore [arg-type]

    # Add the result
    if isinstance(result, str) and result != "":
        unstructured_grid[result] = values
        unstructured_grid.set_active_scalars(result)

    elif isinstance(result, np.ndarray):
        name = "array"  # here result is an array
        unstructured_grid[name] = values
        unstructured_grid.set_active_scalars(name)

    if clip_axis is not None:
        clip_center = mesh.center if clip_center is None else clip_center
        unstructured_grid = unstructured_grid.clip(clip_axis, origin=clip_center)

    return unstructured_grid


def _create_pv_edges(mesh: Mesh, points: _types.FloatArray) -> pv.PolyData | None:
    """Element outlines through their mid-side nodes: every element in 2D, the boundary faces in 3D; None for a line mesh."""

    if mesh.dim < 2:
        return None

    # (Nf, num_poly_nodes) contour loops, padded with their first node to one length
    list_loops = []
    for group_elem in mesh.get_list_group_elem(mesh.dim):
        surfaces = group_elem.surfaces  # (nFace, num_poly_nodes)
        list_loops.append(
            group_elem.connect[:, surfaces].reshape(-1, surfaces.shape[1])
        )
    num_poly_nodes = max(loops.shape[1] for loops in list_loops)
    loops = np.concatenate(
        [
            np.pad(
                loops,
                ((0, 0), (0, num_poly_nodes - loops.shape[1])),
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

    # closed polylines: [num_poly_nodes + 1, i0, ..., i_nPoly-1, i0]
    lines = np.column_stack(
        [np.full(len(loops), num_poly_nodes + 1), loops, loops[:, 0]]
    ).ravel()

    return pv.PolyData(points, lines=lines)


@singledispatch
def _create_pv_geom(geom) -> pv.DataSet | list[pv.DataSet]:
    terminal.print_error(
        "geom must be in [Point, Line, Domain, Circle, CircleArc, Contour, Points]"
    )
    return None  # type: ignore [return-value]


@_create_pv_geom.register
def _(line: geoms.Line):
    return pv.Line(line.pt1.coord, line.pt2.coord)  # type: ignore [arg-type]


@_create_pv_geom.register
def _(circle_arc: geoms.CircleArc):
    return pv.CircularArc(
        pointa=circle_arc.pt1.coord,  # type: ignore [arg-type]
        pointb=circle_arc.pt2.coord,  # type: ignore [arg-type]
        center=circle_arc.center.coord,  # type: ignore [arg-type]
        negative=circle_arc.coef == -1,
    )


@_create_pv_geom.register
def _(geom: geoms.Point):
    return pv.PolyData(geom.coord)


@_create_pv_geom.register
def _(geom: geoms.Domain):
    x_min, x_max = geom.pt1.x, geom.pt2.x
    y_min, y_max = geom.pt1.y, geom.pt2.y
    z_min, z_max = geom.pt1.z, geom.pt2.z
    return pv.Box((x_min, x_max, y_min, y_max, z_min, z_max)).outline()


@_create_pv_geom.register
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


@_create_pv_geom.register
def _(geom: geoms.Points):
    geoms = geom.get_contour().geoms[:-1]
    data_sets: list[pv.DataSet] = []
    for geom in geoms:
        new_data = _create_pv_geom(geom)
        if isinstance(new_data, Iterable):
            data_sets.extend(new_data)
        else:
            data_sets.append(new_data)
    return data_sets


@_create_pv_geom.register
def _(geom: geoms.Contour):
    geoms = geom.geoms
    data_sets: list[pv.DataSet] = []
    for geom in geoms:
        new_data = _create_pv_geom(geom)
        if isinstance(new_data, Iterable):
            data_sets.extend(new_data)
        else:
            data_sets.append(new_data)
    return data_sets
