# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module containing functions used to display simulations and meshes with matplotlib (https://matplotlib.org/)."""

from __future__ import annotations
import os
from typing import Callable, TYPE_CHECKING, Any, Sequence, TypeAlias
import numpy as np
import re

from ..utilities import paths, terminal, Tic, _types
from ..utilities import mpi
from ..io._utils import (
    _check_gathered,
    _init_obj,
    _get_values,
    _get_space_coord,
    _get_sampled_iterations,
)
from ._utils import tab10_colors as tab10_colors  # public
from ._utils import tab20_colors as tab20_colors  # public
from ._utils import (
    _get_arrow_tails,
    _get_bc_vectors,
    _get_tags_to_draw,
    PlotOptions,
    _flatten_geoms,
    _check_kwargs,
    _merge_bounds,
    _get_view_box,
    _average_quadrature_points,
    _get_movie_fps,
)

if TYPE_CHECKING:
    from typing import Unpack
    from ..simulations._simu import _Simu
    from ..fem._mesh import Mesh
    from ..fem._group_elem import _GroupElem
    from ..geoms._geom import _Geom

from ..utilities._requires import create_requires_decorator

# Matplotlib: https://matplotlib.org/
try:
    from matplotlib import colors
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    from matplotlib.collections import PolyCollection, LineCollection
    from matplotlib.patheffects import withStroke
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
    from mpl_toolkits.axes_grid1 import (
        make_axes_locatable,
    )  # use to do colorbar_is_close
    from matplotlib import animation

    Axes: TypeAlias = plt.Axes | Axes3D
except ImportError:
    pass
requires_matplotlib = create_requires_decorator("matplotlib")

# Ideas: https://www.python-graph-gallery.com/


# ----------------------------------------------
# Plot core (matplotlib analogue of viz.pyvista.plot)
# ----------------------------------------------
def __get_vertices(
    mesh: Mesh,
    coord: _types.FloatArray,
    in_dim: int,
    dim_elem: int,
) -> _types.FloatArray:
    """Returns the (ne, num_points, dim) vertex array used to build a matplotlib collection.\n
    Shared by `plot` and `plot_mesh`. Branches exactly as the historical code to avoid display regressions.
    """

    if in_dim == 3:
        # When the mesh uses 3D elements, only the 2D surfaces are displayed.
        dim_elem = 2 if dim_elem == 3 else dim_elem
        if dim_elem == 1:
            list_connect: list[_types.IntArray] = []
            for group_elem in mesh.get_list_group_elem(dim_elem):
                list_connect.extend(group_elem.connect[:, group_elem.segments[0]])
            vertices = coord[list_connect]
        else:
            # construct the surface connection matrix across every 2D element group
            list_connect = []
            list_group_elem = mesh.get_list_group_elem(dim_elem)
            list_surfaces = _get_list_surfaces(mesh, dim_elem)
            for group_elem, surfaces in zip(list_group_elem, list_surfaces):
                list_connect.extend(group_elem.connect[:, surfaces])  # type: ignore [attr-defined]
            vertices = coord[list_connect]
    else:
        # one or several element groups of dimension dim_elem; build the polygons (or segments) following get_list_group_elem(dim_elem) order so they match the element ordering of any per-element field. When the groups mix element types (e.g. QUAD4 + TRI3) the polygons have different vertex counts, so a ragged list is returned instead of an ndarray.
        list_verts: list[_types.FloatArray] = []
        num_points: int | None = None
        homogeneous = True
        for group_elem in mesh.get_list_group_elem(dim_elem):
            idx = group_elem.segments[0] if dim_elem == 1 else group_elem.surfaces[0]
            verts = coord[group_elem.connect[:, idx], :2]  # (num_elements_g, nPts_g, 2)
            if num_points is None:
                num_points = verts.shape[1]
            elif verts.shape[1] != num_points:
                homogeneous = False
            list_verts.append(verts)
        if homogeneous:
            vertices = np.concatenate(list_verts, axis=0)
        else:
            vertices = [poly for verts in list_verts for poly in verts]  # type: ignore [assignment]

    return vertices


@requires_matplotlib
def __get_outer_faces(
    group_elem: _GroupElem, connect: _types.IntArray
) -> _types.IntArray:
    """The display faces, as node ids, that only one of these volume elements holds."""
    faces = connect[:, group_elem.surfaces].reshape(-1, group_elem.surfaces.shape[1])
    _, inverse, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    return faces[counts[inverse.ravel()] == 1]


def __add_collection(
    ax: Axes,
    vertices: _types.FloatArray,
    in_dim: int,
    dim_elem: int,
    *,
    array: _types.FloatArray | None = None,
    norm=None,
    cmap: str | None = None,
    facecolors=None,
    edgecolor=None,
    linewidth: float | None = 0.5,
    alpha: float = 1.0,
    zorder: float | None = None,
    clim: tuple | None = None,
    label: str | None = None,
    **kwargs,
):
    """Builds and adds the matplotlib collection matching ``in_dim`` × ``dim_elem`` to ``ax``.\n
    This is the matplotlib analogue of ``pyvista.Plotter.add_mesh``. Returns the collection.
    """

    is3d = in_dim == 3
    is_line = dim_elem == 1

    if is_line:
        coll = Line3DCollection if is3d else LineCollection
    else:
        coll = Poly3DCollection if is3d else PolyCollection

    params: dict[str, Any] = {"lw": linewidth, "label": label, **kwargs}
    if zorder is not None:
        params["zorder"] = zorder
    if cmap is not None:
        params["cmap"] = cmap
    if norm is not None:
        params["norm"] = norm
    if edgecolor is not None:
        params["edgecolor"] = edgecolor
    if facecolors is not None:
        # lines are colored through edgecolor; faces through facecolors
        params["edgecolor" if is_line else "facecolors"] = facecolors

    # alpha sets face transparency: for a polygon with an explicit face color we apply it to the faces only (below) so the mesh edges stay opaque, otherwise matplotlib's collection-level alpha fades the edges too and the wireframe vanishes when alpha=0 (e.g. plot_mesh over an image). Lines and colormap-driven faces keep the collection-level alpha.
    apply_face_alpha = (not is_line) and (array is None) and (facecolors is not None)
    if not apply_face_alpha:
        params["alpha"] = alpha

    pc = coll(vertices, **params)  # type: ignore [arg-type]

    if apply_face_alpha and alpha != 1.0:
        pc.set_facecolor(colors.to_rgba_array(facecolors, alpha))  # type: ignore [arg-type]

    if array is not None:
        pc.set_array(array)
        if clim is not None:
            pc.set_clim(*clim)

    if is3d:
        ax.add_collection3d(pc, zs=0, zdir="z")  # type: ignore [union-attr]
    else:
        ax.add_collection(pc)

    return pc


def _node_to_element_values(
    mesh: Mesh, values: _types.FloatArray, dim_elem: int
) -> _types.FloatArray:
    """Averages nodal values over each element of dimension ``dim_elem`` (used for 3D surface display)."""
    element_values: list = []
    for group_elem in mesh.get_list_group_elem(dim_elem):
        element_values.extend(np.mean(values[group_elem.connect], axis=1))
    return np.asarray(element_values)


# matplotlib spellings of our options, refused in **kwargs
_KWARGS_ALIASES: dict[str, tuple[str, ...]] = {
    "color": ("c", "facecolor", "facecolors", "fc"),
    "edgecolor": ("edgecolors", "ec"),
    "linewidth": ("lw", "linewidths"),
    "num_colors": ("levels", "norm"),
    "clim": ("vmin", "vmax"),
}


@requires_matplotlib
def plot(
    obj: _Simu | Mesh | _GroupElem,
    result: str | _types.FloatArray | dict | None = None,
    deform_factor: _types.Number = 0.0,
    coef: _types.Number = 1.0,
    at_nodes: bool = True,
    *,
    cmap: str = "jet",
    num_colors: int = 256,
    clim: tuple[float, float] | None = None,
    colorbar_title: str | None = None,
    plot_colorbar: bool = True,
    vertical_colorbar: bool = True,
    color: str | None = None,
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
    ax: Axes | None = None,
    colorbar_is_close: bool = False,
    folder: str = "",
    filename: str = "",
    **kwargs,
) -> Axes:
    """Plots an object (simulation, mesh or group of elements) with matplotlib.

    This is the rendering core that ``plot_mesh`` and ``_plot_obj`` delegate to.
    It is the matplotlib counterpart of ``viz.pyvista.plot``: pass ``result`` to color the object by a
    scalar field, or ``color`` to draw it with a single solid color.

    Parameters
    ----------
    obj : _Simu | Mesh | _GroupElem
        object to plot
    result : str | _types.FloatArray | dict, optional
        Result used to color the object. Must be included in simu.get_results_available(), be a numpy array of size (nn,), (ne,) or (ne, nq), or a per-group parameter ``{_GroupElem: scalar | (num_elements_g,) | (num_elements_g, nq)}`` (quadrature points averaged). When None, the object is drawn with ``color``, by default None
    deform_factor : float, optional
        factor used to display the deformed solution (0 means no deformations), default 0.0
    coef : float, optional
        coef to apply to the solution, by default 1.0
    at_nodes : bool, optional
        displays result to nodes otherwise displays it to elements, by default True
    cmap : str, optional
        the color map used near the figure, by default "jet" \\n
        ["jet", "seismic", "binary", "viridis"] -> https://matplotlib.org/stable/tutorials/colors/colormaps.html
    num_colors : int, optional
        number of colors for colorbar, by default 256
    clim : sequence[float], optional
        Two item color bar range for scalars. Defaults to minimum and maximum of scalars array. Example: (-1, 2), by default None
    colorbar_title : str, optional
        colorbar title, by default None
    plot_colorbar : bool, optional
        displays the colorbar, by default True
    vertical_colorbar : bool, optional
        color bar is vertical, by default True
    color : str, optional
        solid color used when ``result`` is None, by default None
    edgecolor : str, optional
        Color used to plot the mesh, by default 'black'
    linewidth : float, optional
        line width, by default None (0.5, or 1.5 for colored lines)
    alpha : float, optional
        face transparency, by default 1.0
    plot_mesh : bool, optional
        displays mesh edges, by default False
    plot_nodes : bool, optional
        displays the nodes, by default False
    node_size : float, optional
        node marker size, by default None
    title : str, optional
        figure title, by default "" (the result's name)
    label : str, optional
        legend label, by default None
    show_grid : bool, optional
        shows the grid, by default False
    bounds : sequence[float], optional
        fixed view box (xmin, xmax, ymin, ymax, zmin, zmax), by default None (fits everything drawn)
    ax : axis, optional
        Axis to use, by default None
    colorbar_is_close : bool, optional
        color bar is displayed close to the figure, by default False
    folder : str, optional
        save folder, by default "".
    filename : str, optional
        filename, by default ""
    **kwargs:
        Everything matplotlib's collection (or ``tricontourf``) accepts, our options excepted

    Returns
    -------
    Axes

    Examples
    --------
    Von Mises stress in MPa (elastic simulation):

    >>> from easyfea import viz
    >>> viz.matplotlib.plot(simu, "Svm", coef=1e-6, colorbar_title="σ_vm [MPa]")
    >>> viz.matplotlib.plt.show()

    Mesh only (no scalar field):

    >>> viz.matplotlib.plot(mesh, color="cyan", plot_mesh=True)
    >>> viz.matplotlib.plt.show()
    """

    _check_kwargs(kwargs, _KWARGS_ALIASES)

    tic = Tic()

    simu, mesh, coord_def, in_dim = _init_obj(obj, deform_factor)  # type: ignore
    dim_elem = mesh.dim  # Dimension of displayed elements
    result = _average_quadrature_points(mesh, result)
    clim = (None, None) if clim is None else clim  # type: ignore [assignment]
    colorbar_title = "" if colorbar_title is None else colorbar_title

    has_result = result is not None

    if dim_elem == 1:
        # Don't know how to display nodal values on lines
        at_nodes = False  # do not modify
    elif dim_elem == 3:
        # When mesh use 3D elements, results are displayed only on 2D elements.
        # To display values on 2D elements, we first need to know the values at 3D nodes.
        at_nodes = True  # do not modify

    ax, in_dim = __get_axis(ax, in_dim)

    # surface dimension actually displayed (3D meshes show their 2D skin)
    surf_dim = 2 if (in_dim == 3 and dim_elem == 3) else dim_elem
    edge_width = 0.5 if linewidth is None else linewidth
    field_width = (1.5 if surf_dim == 1 else 0.5) if linewidth is None else linewidth

    if result is not None:
        # Get values and colorbar properties
        values = _get_values(simu, mesh, result, at_nodes) * coef
        ticks, levels, norm, vmin, vmax = __get_colorbar_properties(
            clim,
            result,
            values,
            num_colors,  # type: ignore [arg-type]
        )
    else:
        values = None  # type: ignore [assignment]
        norm = None

    vertices = __get_vertices(mesh, coord_def, in_dim, dim_elem)

    pc = None
    if in_dim == 3:
        if surf_dim == 1 and plot_mesh:
            ax.plot(*coord_def.T, c=edgecolor, lw=0.1, marker=".", ls="")

        if values is not None:
            # element values colored by the scalar field
            if at_nodes:
                element_values = _node_to_element_values(mesh, values, surf_dim)
            else:
                element_values = values
            edge = edgecolor if (plot_mesh and surf_dim == 2) else None
            pc = __add_collection(
                ax,
                vertices,
                in_dim,
                surf_dim,
                array=element_values,
                norm=norm,
                cmap=cmap,
                edgecolor=edge,
                linewidth=field_width,
                alpha=alpha,
                label=label,
                **kwargs,
            )
            pc.set_clim(
                np.min([element_values.min(), vmin]),
                np.max([element_values.max(), vmax]),
            )
        else:
            # solid color
            __add_collection(
                ax,
                vertices,
                in_dim,
                surf_dim,
                facecolors=color,
                edgecolor=edgecolor if plot_mesh else None,
                linewidth=edge_width,
                alpha=alpha,
                label=label,
                **kwargs,
            )

    else:
        # Plot the mesh edges (for a scalar field, edges are a dedicated collection drawn
        # underneath, matching the historical scalar-field behavior)
        if plot_mesh and mesh.dim == 1:
            # mesh for 1D elements are points
            ax.plot(*coord_def[:, :2].T, c=edgecolor, lw=0.1, marker=".", ls="")
        elif plot_mesh and has_result:
            # mesh for 2D elements are lines / segments (dim_elem=1 for LineCollection)
            __add_collection(
                ax,
                vertices,
                in_dim,
                1,
                edgecolor=edgecolor,
                linewidth=edge_width,
            )

        if has_result and at_nodes:
            # smooth nodal field: matplotlib has no collection equivalent -> tricontourf
            # triangulate every main-dimension element group (QUAD4 -> 2 tris, ...)
            triangulation = np.concatenate(
                [
                    np.reshape(group_elem.connect[:, group_elem.triangles], (-1, 3))
                    for group_elem in mesh.get_list_group_elem(mesh.dim)
                ]
            )
            pc = ax.tricontourf(  # type: ignore [call-overload]
                *coord_def[:, :2].T,
                triangulation,
                values,
                levels,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                alpha=alpha,
                **kwargs,
            )
        elif has_result:
            # element values
            pc = __add_collection(
                ax,
                vertices,
                in_dim,
                surf_dim,
                array=values,
                norm=norm,
                cmap=cmap,
                linewidth=field_width,
                alpha=alpha,
                clim=(vmin, vmax),
                label=label,
                **kwargs,
            )
        else:
            # solid color (edges live on the face collection, matching plot_mesh / _plot_obj)
            __add_collection(
                ax,
                vertices,
                in_dim,
                surf_dim,
                facecolors=color,
                edgecolor=edgecolor if plot_mesh else None,
                linewidth=edge_width,
                alpha=alpha,
                label=label,
                **kwargs,
            )

    if plot_nodes:
        ax.plot(
            *coord_def[:, :in_dim].T,
            c=edgecolor,
            marker=".",
            ms=node_size,
            ls="",
            zorder=2.5,
        )

    _fit_view(ax, coord_def, bounds)

    if has_result and plot_colorbar and pc is not None:
        orientation = "vertical" if vertical_colorbar else "horizontal"
        if colorbar_is_close and in_dim < 3:
            divider = make_axes_locatable(ax)
            side = "right" if vertical_colorbar else "bottom"
            cax = divider.append_axes(side, size="10%", pad=0.1)
        else:
            cax = None
        colorbar = plt.colorbar(
            pc,
            ax=ax,
            cax=cax,
            ticks=ticks,
            orientation=orientation,
        )
        colorbar.set_label(colorbar_title)

    # Title
    if title == "" and isinstance(result, str):
        ax.set_title(rf"${__get_latex_title(result, at_nodes)}$")
    elif title != "":
        ax.set_title(title)

    if show_grid:
        ax.grid(True)

    tic.tac("Matplotlib", "plot")

    # If the folder has been filled in, save the figure.
    if folder != "":
        if filename == "":
            filename = result if isinstance(result, str) else "mesh"
        save_fig(folder, filename, transparent=False)

    return ax


@requires_matplotlib
def __get_axis(ax: plt.Axes | Axes3D | None, in_dim: int):
    # init Axes
    if ax is None:
        ax = init_axes(3) if in_dim == 3 else init_axes(2)
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        if in_dim == 3:
            ax.set_zlabel(r"$z$")  # type: ignore
    else:
        _remove_colorbar(ax)
        # change the plot dimentsion if the given axes is in 3d
        in_dim = 3 if ax.name == "3d" else in_dim

    return ax, in_dim


@requires_matplotlib
def __get_colorbar_properties(
    clim: tuple[int, int],
    result: str | np.ndarray,
    values: np.ndarray,
    num_colors: int,
):
    """Returns ticks, levels, norm"""
    min, max = clim
    if min is None and max is None:
        if isinstance(result, str) and result == "damage":
            min = values.min() - 1e-12
            max = np.max([values.max() + 1e-12, 1])
            ticks = np.linspace(min, max, 11)
            # ticks = np.linspace(0,1,11) # ticks colorbar
        else:
            max = np.max(values) + 1e-12 if max is None else max
            min = np.min(values) - 1e-12 if min is None else min
            ticks = np.linspace(min, max, 11)
        levels = np.linspace(min, max, num_colors)
    else:
        ticks = np.linspace(min, max, 11)
        levels = np.linspace(min, max, num_colors)

    if num_colors != 256:
        norm = colors.BoundaryNorm(boundaries=levels, ncolors=256)
    else:
        norm = None

    return ticks, levels, norm, min, max


def __get_latex_title(result, at_nodes=True) -> str:
    option_tex = result
    if isinstance(result, str):
        if result == "damage":
            option_tex = r"\phi"
        elif result == "thermal":
            option_tex = "T"
        elif "S" in result and ("_norm" not in result):
            option_fin = result.split("S")[-1]
            option_tex = rf"\sigma_{{{option_fin}}}"
        elif "E" in result:
            option_fin = result.split("E")[-1]
            option_tex = rf"\epsilon_{{{option_fin}}}"

    # Specify whether values are on nodes or elements
    if at_nodes:
        # loc = "^{n}"
        loc = ""
    else:
        loc = "^{e}"
    title = option_tex + loc
    return title


@requires_matplotlib
def plot_mesh(
    obj: _Simu | Mesh,
    deform_factor: float = 0.0,
    *,
    color: str | None = "c",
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
    ax: Axes | None = None,
    folder: str = "",
) -> Axes:
    """Plots the mesh, over the undeformed one in red when deformed.

    Parameters
    ----------
    obj : _Simu | Mesh | _GroupElem
        object containing the mesh
    deform_factor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    color : str, optional
        face color, default 'c' (cyan)
    edgecolor : str, optional
        edgecolor, default 'black'
    linewidth : float, optional
        line width, default 0.5
    alpha : float, optional
        face transparency, default 1.0
    plot_mesh : bool, optional
        displays the edges, default True
    plot_nodes : bool, optional
        displays the nodes, default False
    node_size : float, optional
        node marker size, default None
    title : str, optional
        figure title, by default "" (the mesh's description)
    label : str, optional
        legend label, by default None
    show_grid : bool, optional
        shows the grid, by default False
    bounds : sequence[float], optional
        fixed view box (xmin, xmax, ymin, ymax, zmin, zmax), by default None (fits everything drawn)
    ax : Axes, optional
        Axis to use, default None
    folder : str, optional
        save folder, default "".

    Returns
    -------
    Axes

    Examples
    --------
    Undeformed mesh:

    >>> import matplotlib.pyplot as plt
    >>> viz.matplotlib.plot_mesh(simu)
    >>> plt.show()

    Deformed mesh, semi-transparent faces:

    >>> viz.matplotlib.plot_mesh(simu, deform_factor=50, color="white", alpha=0.5)
    >>> plt.show()
    """

    tic = Tic()

    simu, mesh, coord_def, in_dim = _init_obj(obj, deform_factor)
    coord = mesh.coord

    if ax is not None:
        in_dim = 3 if ax.name == "3d" else in_dim

    deform_factor = 0 if simu is None else np.abs(deform_factor)

    if title == "":
        title = str(mesh).replace("\n", ", ")

    if deform_factor == 0:
        # Undeformed mesh: the common case routes through the shared `plot` core.
        ax = plot(
            obj,
            color=color,
            plot_mesh=plot_mesh,
            edgecolor=edgecolor,
            linewidth=linewidth,
            alpha=alpha,
            plot_nodes=plot_nodes,
            node_size=node_size,
            title=title,
            label=label,
            show_grid=show_grid,
            bounds=bounds,
            ax=ax,
        )
        if mesh.dim == 1:
            # 1D meshes display their nodes
            mark_coord = coord if ax.name == "3d" else coord[:, :2]
            ax.plot(
                *mark_coord.T,
                c="black",
                lw=linewidth,
                marker=".",
                ls="",
            )
    else:
        # Deformed mesh: overlay the deformed (red) over the undeformed wireframe, both built
        # with the same `__get_vertices` / `__add_collection` helpers used by `plot`. The element
        # outlines are drawn as lines (dim_elem=1) so the overlay renders identically in 2D and
        # 3D without relying on transparent faces.
        ax, in_dim = __get_axis(ax, in_dim)
        ax.set_title(title)

        vertices_def = __get_vertices(mesh, coord_def, in_dim, mesh.dim)
        vertices = __get_vertices(mesh, coord, in_dim, mesh.dim)

        __add_collection(
            ax,
            vertices_def,
            in_dim,
            1,
            edgecolor="red",
            linewidth=linewidth,
            label=label,
        )
        __add_collection(
            ax,
            vertices,
            in_dim,
            1,
            edgecolor=edgecolor,
            linewidth=linewidth,
        )

        if mesh.dim == 1 or plot_nodes:
            # undeformed nodes in black, deformed in red
            mark_coord = coord if in_dim == 3 else coord[:, :2]
            mark_def = coord_def if in_dim == 3 else coord_def[:, :2]
            ax.plot(
                *mark_coord.T,
                c="black",
                ms=node_size,
                marker=".",
                ls="",
            )
            ax.plot(
                *mark_def.T,
                c="red",
                ms=node_size,
                marker=".",
                ls="",
            )

        _annotate(
            ax,
            np.concatenate((coord, coord_def)),
            "",
            show_grid,
            bounds,
        )

    tic.tac("Matplotlib", "plot_mesh")

    if folder != "":
        save_fig(folder, "mesh")

    return ax  # type: ignore


@requires_matplotlib
def _plot_obj(
    obj: _Simu | Mesh | _GroupElem,
    alpha: float = 1.0,
    color: str = "gray",
    ax: Axes | None = None,
) -> Axes:
    """Plots the mesh.

    Parameters
    ----------
    obj : _Simu | Mesh | _GroupElem
        object containing the mesh
    alpha : float, optional
        face transparency, default 1.0
    color: str, optional
        color, default 'gray'
    ax: Axes, optional
        Axis to use, default None

    Returns
    -------
    Axes
    """

    return plot(obj, color=color, alpha=alpha, ax=ax)


@requires_matplotlib
def plot_nodes(
    obj,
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
    ax: Axes | None = None,
    marker: str = ".",
) -> Axes:
    """Plots the mesh's nodes.

    Parameters
    ----------
    obj : _Simu | Mesh | _GroupElem
        object containing the mesh
    nodes : _types.IntArray, optional
        nodes to display, default None (all)
    show_id : bool, optional
        display numbers, default False
    deform_factor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    color : str, optional
        color, default 'red'
    alpha : float, optional
        transparency, default 1.0
    node_size : float, optional
        marker size, default None
    title : str, optional
        figure title, by default ""
    label : str, optional
        legend label, by default None
    show_grid : bool, optional
        shows the grid, by default False
    bounds : sequence[float], optional
        fixed view box (xmin, xmax, ymin, ymax, zmin, zmax), by default None (fits everything drawn)
    ax : Axes, optional
        Axis to use, default None
    marker : str, optional
        marker type (matplotlib.markers), default '.'

    Returns
    -------
    Axes
    """

    tic = Tic()

    _, mesh, coord, in_dim = _init_obj(obj, deform_factor)

    if ax is None:
        ax = init_axes(in_dim)
    else:
        in_dim = 3 if ax.name == "3d" else in_dim
    in_dim = max(in_dim, 2)

    if nodes is None:
        nodes = mesh.nodes
    else:
        nodes = np.asarray(list(set(np.ravel(nodes))))

    if nodes.size == 0:
        return ax

    ax.plot(
        *coord[nodes, :in_dim].T,
        ls="",
        marker=marker,
        c=color,
        ms=node_size,
        alpha=alpha,
        label=label,
        zorder=2.5,
    )
    if show_id:
        for node in nodes:
            ax.text(*coord[node, :in_dim].T, str(node), c=color)  # type: ignore [call-arg]

    _annotate(
        ax,
        coord[nodes],
        title,
        show_grid,
        bounds,
    )

    tic.tac("Matplotlib", "plot_nodes")

    return ax


@requires_matplotlib
def plot_elements(
    obj,
    nodes: _types.IntArray | None = None,
    dim_elem: int | None = None,
    show_id: bool = False,
    *,
    deform_factor: float = 0.0,
    color: str | None = "red",
    edgecolor: str = "black",
    linewidth: float | None = None,
    alpha: float = 1.0,
    plot_mesh: bool = True,
    plot_nodes: bool = False,
    node_size: float | None = None,
    title: str = "",
    label: str | None = None,
    show_grid: bool = False,
    bounds: _types.Numbers | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plots the mesh's elements corresponding to the given nodes.

    Parameters
    ----------
    obj : _Simu | Mesh | _GroupElem
        object containing the mesh
    nodes : _types.IntArray, optional
        node numbers, by default None (all elements)
    dim_elem : int, optional
        dimension of elements, by default None
    show_id : bool, optional
        display numbers, by default False
    deform_factor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    color : str, optional
        color used to display faces, by default 'red'
    edgecolor : str, optional
        color used to display segments, by default 'black'
    linewidth : float, optional
        line width, by default None (1 for lines, 0.5 for edges)
    alpha : float, optional
        transparency of faces, by default 1.0
    plot_mesh : bool, optional
        displays the edges, by default True
    plot_nodes : bool, optional
        displays the elements' nodes, by default False
    node_size : float, optional
        node marker size, by default None
    title : str, optional
        figure title, by default ""
    label : str, optional
        legend label, by default None
    show_grid : bool, optional
        shows the grid, by default False
    bounds : sequence[float], optional
        fixed view box (xmin, xmax, ymin, ymax, zmin, zmax), by default None (fits everything drawn)
    ax : Axes, optional
        Axis to use, default None

    Returns
    -------
    Axes
    """

    tic = Tic()

    _, mesh, coord, in_dim = _init_obj(obj, deform_factor)

    if dim_elem is None:
        dim_elem = 2 if in_dim == 3 else mesh.dim

    ax, in_dim = __get_axis(ax, in_dim)

    plot_dim = np.max([in_dim, 2])

    # list of element group associated with the dimension
    list_group_elem = mesh.get_list_group_elem(dim_elem)
    if len(list_group_elem) == 0:
        return None  # type: ignore

    drawn: list[_types.IntArray] = []
    # for each group elem
    for group_elem in list_group_elem:
        # get the elements associated with the nodes
        if nodes is not None and len(nodes) > 0:
            elements = group_elem.get_elements_nodes(nodes)
        else:
            elements = np.arange(group_elem.num_elements)

        if elements.size == 0:
            continue

        # get params
        if group_elem.dim == 1:
            # 1D elements
            idx = group_elem.segments.ravel().tolist()
            params: dict[str, Any] = {
                "edgecolor": color,
                "linewidth": 1 if linewidth is None else linewidth,
                "zorder": 2,
            }
        else:
            # 2D elements
            idx = group_elem.surfaces.ravel().tolist()
            params = {
                "facecolors": color,
                "edgecolor": edgecolor if plot_mesh else None,
                "linewidth": 0.5 if linewidth is None else linewidth,
                "alpha": alpha,
                "zorder": 2,
            }
        if len(drawn) == 0:
            params["label"] = label

        # Construct the vertices coordinates
        connect_e = group_elem.connect  # connect
        vertices_e = coord[connect_e[:, idx], :plot_dim]
        vertices = vertices_e[elements]
        drawn.append(connect_e[elements].ravel())

        # center coordinates for each elements
        center_e = np.mean(vertices_e, axis=1)

        __add_collection(ax, vertices, plot_dim, group_elem.dim, **params)

        if show_id:
            # plot elements id's
            [
                ax.text(  # type: ignore [call-arg]
                    *center_e[element], element, zorder=25, ha="center", va="center"
                )
                for element in elements
            ]

    tic.tac("Matplotlib", "plot_elements")

    if len(drawn) > 0:
        drawn_nodes = np.unique(np.concatenate(drawn))
        if plot_nodes:
            ax.plot(
                *coord[drawn_nodes, :plot_dim].T,
                c=edgecolor,
                marker=".",
                ms=node_size,
                ls="",
                zorder=2.5,
            )
        _annotate(
            ax,
            coord[drawn_nodes],
            title,
            show_grid,
            bounds,
        )

    return ax


@requires_matplotlib
def plot_boundary_conditions(
    simu,
    *,
    deform_factor: float = 0.0,
    alpha: float = 0.0,
    node_size: float | None = None,
    title: str = "Boundary conditions",
    show_grid: bool = False,
    plot_legend: bool = True,
    bounds: _types.Numbers | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plots simulation's boundary conditions: for a non-zero value, scaled by the largest, an arrow outside the material, starting on the node when it points out of it and ending there otherwise; a marker for a zero value.

    Parameters
    ----------
    simu : _Simu
        simulation
    deform_factor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    alpha : float, optional
        transparency of the mesh's faces drawn underneath, default 0.0 (edges only)
    node_size : float, optional
        marker size, default None
    title : str, optional
        figure title, by default "Boundary conditions"
    show_grid : bool, optional
        shows the grid, by default False
    plot_legend : bool, optional
        displays the legend, by default True
    bounds : sequence[float], optional
        fixed view box (xmin, xmax, ymin, ymax, zmin, zmax), by default None (fits everything drawn)
    ax : Axes, optional
        Axis to use, default None

    Returns
    -------
    Axes

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> viz.matplotlib.plot_boundary_conditions(simu)
    >>> plt.show()

    Combined with mesh overlay:

    >>> ax = viz.matplotlib.plot_mesh(simu)
    >>> viz.matplotlib.plot_boundary_conditions(simu, ax=ax)
    >>> plt.show()
    """

    tic = Tic()

    simu, _, coord, _ = _init_obj(simu, deform_factor)

    # get Dirichlet and Neumann boundary conditions
    dirchlets = simu.list_bc_dirichlet
    boundary_conditions = dirchlets
    neumanns = simu.list_bc_neumann
    boundary_conditions.extend(neumanns)
    displays = (
        simu.list_bc_display
    )  # boundary conditions for display used for lagrangian boundary conditions
    boundary_conditions.extend(displays)

    if ax is None:
        ax = plot_elements(simu, dim_elem=1, color="k", deform_factor=deform_factor)
        if alpha > 0:
            plot(
                simu,
                None,
                deform_factor,
                color="gray",
                alpha=alpha,
                ax=ax,
            )

    plot_dim = 3 if ax.name == "3d" else 2

    for bc in boundary_conditions:
        dofs_values = bc.dofs_values
        unknowns = bc.unknowns
        num_directions = len(unknowns)
        # every node, those a non-isoparametric space adds included
        nodes = np.asarray(list(set(bc.nodes)), dtype=int)
        bc_coord = _get_space_coord(simu, bc.problem_type, coord, deform_factor)
        num_all_nodes = simu._get_function_space(bc.problem_type).num_nodes
        description = bc.description

        marker = "."
        if not set(unknowns) <= {"x", "y", "z", "rx", "ry", "rz"}:
            marker = "o"
        else:
            # get values for each direction
            sum = np.sum(dofs_values.reshape(-1, num_directions), axis=0)
            values = np.round(sum, 2)
            # values will be use to choose the marker
            if len(unknowns) == 1:
                sign = np.sign(values[0])
                if unknowns[0] == "x":
                    if sign == -1:
                        marker = "<"
                    else:
                        marker = ">"
                elif unknowns[0] == "y":
                    if sign == -1:
                        marker = "v"
                    else:
                        marker = "^"
                elif unknowns[0] == "z":
                    marker = "d"
            elif len(unknowns) == 2:
                if "Connection" in description:
                    marker = "o"
                else:
                    marker = "X"
            elif len(unknowns) > 2:
                marker = "s"

        # Title
        unknowns_str = str(unknowns).replace("'", "")
        label = f"{description} {unknowns_str}"

        is_on_every_node = len(nodes) == num_all_nodes
        if is_on_every_node:
            points = bc_coord[:, :plot_dim].mean(0, keepdims=True)
        else:
            points = bc_coord[nodes, :plot_dim]

        vector = np.zeros_like(points)
        if marker != "o":
            vector = _get_bc_vectors(simu, bc, nodes)[0][:, :plot_dim]
        if not vector.any():
            ax.plot(
                *points.T,
                marker=marker,
                ms=node_size,
                label=label,
                zorder=2.5,
                ls="",
            )
            continue

        # one arrow for a condition on every node
        if is_on_every_node:
            factor = simu.mesh._get_realistic_vector_magnitude(0.5)
            arrows = vector.mean(0, keepdims=True) * factor
            tails = points - arrows
        else:
            factor = simu.mesh._get_realistic_vector_magnitude(0.1)
            arrows = vector * factor
            tails = _get_arrow_tails(
                simu,
                bc,
                nodes,
                points,
                arrows,
            )
        # no points: the legend's entry, whose color the arrows take
        (line,) = ax.plot(
            *np.empty((0, plot_dim)).T,
            marker=marker,
            ms=node_size,
            label=label,
            ls="",
        )
        kwargs: dict[str, Any] = {"arrow_length_ratio": 0.15}
        if plot_dim == 2:
            kwargs = {
                "angles": "xy",
                "scale_units": "xy",
                "scale": 1,
                "width": 0.004,
                "headwidth": 3.5,
                "headlength": 4,
                "headaxislength": 3.5,
            }
        ax.quiver(
            *tails.T,
            *arrows.T,
            color=line.get_color(),
            zorder=2.5,
            **kwargs,
        )

    _annotate(
        ax,
        coord,
        title,
        show_grid,
        bounds,
        plot_legend,
    )

    tic.tac("Matplotlib", "plot_boundary_conditions")

    return ax


@requires_matplotlib
def plot_geoms(
    *geoms: _Geom | list[_Geom],
    color: str | None = None,
    linewidth: _types.Number | None = None,
    alpha: float = 1.0,
    title: str = "",
    label: str | None = None,
    show_grid: bool = True,
    plot_legend: bool = True,
    bounds: _types.Numbers | None = None,
    ax: Axes | None = None,
    ls: str | None = None,
    plot_points: bool = True,
) -> Axes:
    """Plots geometric objects, or lists of them, on the same axis; `label` replaces each geom's name.

    Examples
    --------
    >>> from easyfea import viz
    >>> from easyfea.geoms import Domain, Circle
    >>> domain = Domain((0, 0), (1, 1))
    >>> circle = Circle((0.5, 0.5), 0.2)
    >>> ax = viz.matplotlib.plot_geoms(domain, circle)
    """

    from ..geoms import Point

    drawn: list[_types.FloatArray] = []
    for geom in _flatten_geoms(geoms):
        if isinstance(geom, Point):
            continue

        lines, points = geom.get_coord_for_plot()

        if ax is None:
            ax = init_axes(2 if np.abs(lines[:, 2].max()) == 0 else 3)

        in_dim = 3 if ax.name == "3d" else 2
        name = geom.name if label is None else label

        ax.plot(
            *lines[:, :in_dim].T,
            color=color,
            label=name,
            lw=linewidth,
            ls=ls,
            alpha=alpha,
        )
        if plot_points:
            ax.plot(
                *points[:, :in_dim].T,
                ls="",
                marker=".",
                c="black",
                alpha=alpha,
            )
        drawn.append(lines)

    if ax is None:
        ax = init_axes(2)
        drawn.append(np.zeros((1, 3)))

    _annotate(
        ax,
        np.concatenate(drawn),
        title,
        show_grid,
        bounds,
        plot_legend,
    )

    return ax


@requires_matplotlib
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
    ax: Axes | None = None,
    folder: str = "",
) -> Axes:
    """Plots the mesh's elements tags, from volumes to points; the tag under the mouse shows in the toolbar.

    Parameters
    ----------
    obj : _Simu | Mesh | _GroupElem
        object containing the mesh
    deform_factor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    alpha : float, optional
        opacity of the surfaces and volumes, times 0.3 in 3D or with use_color_cycler, by default 1.0
    linewidth : float, optional
        width of the tagged lines, by default None (1.5)
    title : str, optional
        figure title, by default ""
    show_id : bool, optional
        writes the tags, by default True
    show_grid : bool, optional
        shows the grid, by default False
    use_color_cycler : bool, optional
        the highest surfaces or volumes drawn and their names loop on a color cycler, by default False
    dim_elems : list[int], optional
        the dimensions to draw and name, the lines always being drawn, by default None (the mesh's two highest)
    bounds : sequence[float], optional
        fixed view box (xmin, xmax, ymin, ymax, zmin, zmax), by default None (fits everything drawn)
    ax : Axes, optional
        Axis to use, default None
    folder : str, optional
        saves folder, by default ""

    Returns
    -------
    Axes
    """

    tic = Tic()

    _, mesh, coord, in_dim = _init_obj(obj, deform_factor)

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

    ax, in_dim = __get_axis(ax, in_dim)
    in_dim = np.max([in_dim, 2])
    if in_dim == 3:
        # keeps the names above the surfaces, which 3D axes otherwise sort by depth
        ax.computed_zorder = False  # type: ignore [union-attr]

    plot(
        obj,
        None,
        deform_factor,
        color="gray",
        alpha=0.1,
        ax=ax,
    )

    # List of collections during creation
    collections = []
    for tag in _get_tags_to_draw(
        mesh,
        coord,
        alpha,
        use_color_cycler,
        dim_elems,
    ):
        group_elem, connect = tag.group_elem, tag.group_elem.connect[tag.elements]
        dim = group_elem.dim

        if dim == 0:
            # plot points
            points = ax.scatter(
                *coord[tag.nodes, :in_dim].T,
                color=tag.color,
                s=20,  # type: ignore [misc]
                zorder=3,
                label=tag.name,
                lw=1,
            )
            collections.append(points)
        elif dim == 1:
            # plot lines
            pc = __add_collection(
                ax,
                coord[connect[:, group_elem.segments[0]], :in_dim],
                in_dim,
                1,
                edgecolor=tag.color,
                linewidth=1.5 if linewidth is None else linewidth,
                alpha=1,
                label=tag.name,
            )
            collections.append(pc)
        else:
            # plot surfaces, and the outer faces of a volume
            faces = connect[:, group_elem.surfaces.ravel()]
            pc = __add_collection(
                ax,
                coord[
                    faces if dim == 2 else __get_outer_faces(group_elem, connect),
                    :in_dim,
                ],
                in_dim,
                2,
                facecolors=tag.color,
                linewidth=0,
                alpha=tag.opacity,
                label=tag.name,
            )
            collections.append(pc)

        if show_id and tag.name_position is not None:
            # a point's name stays beside its marker, the others sit on their tag
            ax.text(  # type: ignore [call-arg]
                *tag.name_position[:in_dim],
                tag.name,  # type: ignore [arg-type]
                zorder=25,
                color=tag.name_color,
                ha="left" if dim == 0 else "center",
                va="bottom" if dim == 0 else "center",
                clip_on=bounds is not None,
                path_effects=[withStroke(linewidth=3, foreground="white")],
            )

    _annotate(
        ax,
        coord,
        title,
        show_grid,
        bounds,
    )

    tic.tac("Matplotlib", "plot_tags")

    if folder != "":
        save_fig(folder, "geom")

    __handle_annotation_event(collections, ax.figure, ax)

    return ax


@requires_matplotlib
def __handle_annotation_event(
    collections: list, fig: plt.Figure | Any, ax: Axes
) -> None:
    """Creates an event to display the element tag currently active under the mouse at the bottom of the figure."""

    def set_message(collection, event):
        if isinstance(collection, list):
            return
        if collection.contains(event)[0]:
            toolbar = ax.figure.canvas.toolbar
            coord = ax.format_coord(event.xdata, event.ydata)
            toolbar.set_message(f"{collection.get_label()} : {coord}")
            # TODO get surface or length ?
            # change the title instead the toolbar message ?

    def hover(event):
        if event.inaxes == ax:
            # TODO is there a way to access the collection containing the event directly?
            [set_message(collection, event) for collection in collections]

    fig.canvas.mpl_connect("motion_notify_event", hover)


# ----------------------------------------------
# Plot 1D
# ----------------------------------------------
@mpi.rank0_only
@requires_matplotlib
def plot_energy(
    simu: _Simu,
    load: _types.FloatArray = np.empty(0),
    displacement: _types.FloatArray = np.empty(0),
    plot_sol_max: bool = True,
    num_samples: int = 200,
    folder: str = "",
) -> None:
    """Plots the energy for each iteration.

    Parameters
    ----------
    simu : _Simu
        simulation
    load : _types.FloatArray, optional
        array of values, by default np.array([])
    displacement : _types.FloatArray, optional
        array of values, by default np.array([])
    plot_sol_max : bool, optional
        displays the evolution of the maximul solution over iterations. (max damage for damage simulation), by default True
    N : int, optional
        number of iterations for which energy will be calculated, by default 200
    folder : str, optional
        save folder, by default ""
    """

    simu = _init_obj(simu)[0]  # type: ignore [assignment]

    _check_gathered(simu, "plot_energy")

    # First we check whether the simulation can calculate energies
    if len(simu.get_results_dict_energy()) == 0:
        print("This simulation don't calculate energies.")
        return

    # Check whether it is possible to plot the force-displacement curve
    plt_load = len(load) == len(displacement) and len(load) > 0

    # For each displacement increment we calculate the energy
    tic = Tic()

    # recover simulation results
    num_iterations = simu.num_iterations
    if len(load) > 0:
        ecart = np.abs(num_iterations - len(load))
        if ecart != 0:
            num_iterations -= ecart
    iterations = _get_sampled_iterations(num_iterations, num_samples)

    list_dict_energy: list[dict[str, float]] = []
    times = []
    if plot_sol_max:
        list_sol_max: list[float] = []

    with simu._iter_visit():
        for i, iteration in enumerate(iterations):
            # Update simulation at iteration i
            simu.set_iter(iteration)

            if plot_sol_max:
                list_sol_max.append(simu._get_u(simu.problem_type).max())  # type: ignore

            list_dict_energy.append(simu.get_results_dict_energy())

            time = tic.tac("PostProcessing", "Calc Energy", False)
            times.append(time)

            rm_time = Tic.get_remaining_time(i, iterations.size - 1, time)

            print(f"Calc Energy {i}/{iterations.size - 1} {rm_time}     ", end="\r")
    print("\n")

    # Figure construction
    nrows = 1
    if plot_sol_max:
        nrows += 1
    if plt_load:
        nrows += 1
    axs: list[Axes] = plt.subplots(nrows, 1, sharex=True, squeeze=False)[1][:, 0]

    iter_rows = iter(np.arange(nrows))
    row: int = next(iter_rows)

    # Retrieve the axis to be used for x-axes
    if len(displacement) > 0:
        list_x = displacement[iterations]
        xlabel = "displacement"
    else:
        list_x = iterations
        xlabel = "iter"

    # For each energy, we plot the values
    for energy_str in list_dict_energy[0].keys():
        values = [dict_energy[energy_str] for dict_energy in list_dict_energy]
        axs[row].plot(list_x, values, label=energy_str)
    axs[row].legend()
    axs[row].grid()

    if plot_sol_max:
        # plot max solution
        row = next(iter_rows)
        axs[row].plot(list_x, list_sol_max)
        axs[row].set_ylabel(r"$max(u_n)$")
        axs[row].grid()

    if plt_load:
        # plot the loading
        row = next(iter_rows)
        axs[row].plot(list_x, np.abs(load[iterations]) * 1e-3)
        axs[row].set_ylabel("load")
        axs[row].grid()

    axs[-1].set_xlabel(xlabel)

    if folder != "":
        save_fig(folder, "Energy")

    tic.tac("PostProcessing", "Calc Energy", False)


@mpi.rank0_only
@requires_matplotlib
def plot_iter_summary(simu, folder="", iter_min=None, iter_max=None) -> None:
    """Plots a summary of iterations between iter_min and iter_max.

    Parameters
    ----------
    simu : _Simu
        Simulation
    folder : str, optional
        backup folder, by default ""
    iter_min : int, optional
        lower bound, by default None
    iter_max : int, optional
        upper bound, by default None
    """

    simu = _init_obj(simu)[0]

    # Recover simulation results
    iterations, list_label_values = simu.get_results_iter_summary()

    if len(list_label_values) == 0:
        print("This simulation has no iteration summary.")
        return

    if iter_max is None:
        iter_max = np.max(iterations)

    if iter_min is None:
        iter_min = np.min(iterations)

    selection_index = list(
        filter(
            lambda iterations: iterations >= iter_min and iterations <= iter_max,
            iterations,
        )
    )
    iterations = np.asarray(iterations)[selection_index]

    num_graphs = len(list_label_values)

    axs: list[Axes] = plt.subplots(nrows=num_graphs, sharex=True, squeeze=False)[1][
        :, 0
    ]

    for ax, label_values in zip(axs, list_label_values):
        ax.grid()
        ax.plot(iterations, label_values[1][iterations], color="blue")
        ax.set_ylabel(label_values[0])

    ax.set_xlabel("iterations")

    if folder != "":
        save_fig(folder, "resumeConvergence")


@mpi.rank0_only
@requires_matplotlib
def plot_tic_history(folder="", details=False) -> None:
    """Plots the `Tic` history, per category and, with `details`, per subcategory."""

    history = Tic.get_history()
    if history == {}:
        return

    # Calculate total time per category
    categories = np.array(list(history.keys()))
    times_per_category = np.array(
        [sum(v[0] for v in history[c].values()) for c in categories]
    )

    # Sort categories by descending time
    sorted_indices = np.argsort(times_per_category)[::-1]
    categories = categories[sorted_indices]
    times_per_category = times_per_category[sorted_indices]

    total_time = []
    for i, c in enumerate(categories):
        # Extract aggregated data: { text: [total_time, count] }
        subcats = history[c]
        unique_subcats = np.array(list(subcats.keys()))
        time_by_subcat = np.array([subcats[s][0] for s in unique_subcats])
        rep_by_subcat = np.array([subcats[s][1] for s in unique_subcats], dtype=int)

        total_time.append(float(time_by_subcat.sum()))

        # Plot subcategories if needed
        if len(unique_subcats) > 1 and details and total_time[-1] > 0:
            # Sort subcategories by descending time
            sorted_subcat_indices = np.argsort(time_by_subcat)[::-1]
            ax = plt.subplots()[1]
            _plot_bar(
                ax,
                unique_subcats[sorted_subcat_indices],
                time_by_subcat[sorted_subcat_indices],
                rep_by_subcat[sorted_subcat_indices],
                c,
            )
            if folder != "":
                save_fig(folder, f"TicTac{i}_{c}")

    # Plot summary of categories
    ax = plt.subplots()[1]
    _plot_bar(ax, categories, times_per_category, [1] * len(categories), "Summary")
    if folder != "":
        save_fig(folder, "TicTac_Summary")


@requires_matplotlib
def _plot_bar(
    ax: plt.Axes,
    categories: Sequence[str] | _types.AnyArray,
    times: Sequence[float] | _types.AnyArray,
    reps: Sequence[int] | _types.AnyArray,
    title: str,
) -> None:
    ax.xaxis.set_tick_params(labelbottom=False, labeltop=True, length=0)
    ax.yaxis.set_visible(False)
    ax.set_axisbelow(True)

    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_linewidth(1.5)

    ax.grid(axis="x", lw=1.2)

    time_max = np.max(times)
    num_categories = len(categories)

    for i, (category, time, rep) in enumerate(zip(categories, times, reps)):
        y_pos = num_categories - 1 - i
        ax.barh(y_pos, time, align="center", label=category)

        space = " "

        unit_time, unit = Tic.get_time_unity(time / rep)

        if rep > 1:
            rep_temps = f" ({rep} x {np.round(unit_time, 2)} {unit})"
        else:
            rep_temps = f" ({np.round(unit_time, 2)} {unit})"

        category = space + category + rep_temps + space

        if time / time_max < 0.6:
            ax.text(
                time,
                y_pos,
                category,
                color="black",
                verticalalignment="center",
                horizontalalignment="left",
            )
        else:
            ax.text(
                time,
                y_pos,
                category,
                color="white",
                verticalalignment="center",
                horizontalalignment="right",
            )

    ax.set_title(title)


# ----------------------------------------------
# Animation
# ----------------------------------------------
@mpi.rank0_only
@requires_matplotlib
def create_movie_simu(
    simu,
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
    deform_factor : int, optional
        deformation factor, by default 0.0
    coef : float, optional
        Coef to apply to the solution, by default 1.0
    at_nodes : bool, optional
        Displays result to nodes otherwise displays it to elements, by default True
    fps : int, optional
        frames per second, by default 10 for a gif, 24 for a movie
    **kwargs:
        `plot` options, e.g. `plot_mesh`, `clim` or `bounds`
    """

    simu, _, _, in_dim = _init_obj(simu)

    if simu is None:
        terminal.print_error("Must give a simulation.")
        return

    _check_gathered(simu, "create_movie_simu")

    num_iterations = simu.num_iterations
    iterations = _get_sampled_iterations(num_iterations, num_samples)

    ax = init_axes(in_dim)
    fig = ax.figure

    def do_anim(fig: plt.Figure, i):  # type: ignore
        simu.set_iter(iterations[i])
        ax = fig.axes[0]
        _remove_colorbar(ax)
        ax.clear()
        plot(
            simu,
            result,
            deform_factor,
            coef,
            at_nodes,
            ax=ax,
            **kwargs,
        )
        ax.set_title(f"{result} {iterations[i]:d}/{num_iterations - 1:d}")

    with simu._iter_visit():
        create_movie_func(
            do_anim,
            iterations.size,
            folder,
            filename,
            fps=fps,
            fig=fig,
        )


@mpi.rank0_only
@requires_matplotlib
def create_movie_func(
    func: Callable[[plt.Figure], None] | Callable[[plt.Figure, int], None],
    num_frames: int,
    folder: str,
    filename: str = "video.gif",
    *,
    fps: int | None = None,
    fig: plt.Figure | Any | None = None,
    dpi: int = 200,
    show: bool = True,
) -> None:
    """Generates the movie for the specified function.\\n
    This function will peform a loop in range(N).

    Parameters
    ----------
    func : Callable[[plt.Figure, int], None]
        The function that will use in first argument the figure and in second argument the iter step such that.\\n
        def func(fig, i) -> None
    N : int
        number of iteration
    folder : str
        folder where you want to save the video
    filename : str, optional
        filename of the video with the extension (eg. .gif, .mp4), by default 'video.gif'
    fps : int, optional
        frames per second, by default 10 for a gif, 24 for a movie
    fig : Figure, optional
        Figure used to make the video, by default None (a new one)
    dpi: int, optional
        Dots per Inch, by default 200
    show: bool, optional
        shows the movie, by default True
    """

    if fig is None:
        fig = plt.figure()

    # Name of the video in the folder where the folder is communicated
    filename = paths.join(folder, filename, mkdir=True)

    fps = _get_movie_fps(filename, fps)
    writer = (
        animation.PillowWriter(fps)
        if filename.lower().endswith(".gif")
        else animation.FFMpegWriter(fps)
    )
    with writer.saving(fig, filename, dpi):  # type: ignore [arg-type]
        tic = Tic()
        for i in range(num_frames):
            func(fig, i)  # type: ignore [call-arg]

            if show:
                plt.pause(1e-12)

            writer.grab_frame()

            time = tic.tac("Matplotlib", "create_movie_func", False)

            iteration = i + 1
            rm_time = Tic.get_remaining_time(iteration, num_frames, time)

            iteration = str(iteration).zfill(len(str(num_frames)))  # type: ignore [assignment]
            terminal.print_color(
                f"Generate movie {iteration}/{num_frames} {rm_time}    ", end="\r"
            )


# ----------------------------------------------
# Functions
# ----------------------------------------------

# view state kept on the axes
_DRAWN_BOUNDS = "_easyfea_drawn_bounds"


@mpi.rank0_only
@requires_matplotlib
def save_fig(
    folder: str, filename: str, transparent=False, extension="pdf", dpi="figure"
) -> None:
    """Saves the current figure.

    Parameters
    ----------
    folder : str
        save folder
    filename : str
        filename
    transparent : bool, optional
        transparent background, by default False
    extension : str, optional
        extension, by default 'pdf', [pdf, png]
    dpi : str, optional
        dpi, by default 'figure'
    """

    if folder == "":
        return

    # Remove invalid characters for Windows/Mac/Linux
    filename = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", filename)

    # Remove leading/trailing spaces and dots
    filename = filename.strip(". ")

    path = paths.join(folder, filename + "." + extension)

    os.makedirs(folder, exist_ok=True)

    tic = Tic()

    plt.savefig(path, dpi=dpi, transparent=transparent, bbox_inches="tight")

    tic.tac("Matplotlib", "Save figure")


def _get_list_surfaces(mesh, dim_elem: int) -> list[list[int]]:
    """Returns a list of surfaces for each element group of dimension dim_elem.\n
    Surfaces are a list of index used to construct/plot a surface.\n
    You can go check their values for each group_elem in `src/easyfea/fem/elems/` folder"""

    mesh = _init_obj(mesh)[1]

    list_surfaces: list[list[int]] = []  # list of faces
    list_len: list[int] = []  # list that store the size for each faces

    # get faces and nodes per element for each element group
    for group_elem in mesh.get_list_group_elem(dim_elem):
        list_surfaces.append(group_elem.surfaces.ravel().tolist())
        list_len.append(group_elem.surfaces.size)

    # make sure that faces in list_faces are at the same length
    max_len = np.max(list_len)
    # this loop make sure that faces in list_faces get the same length
    for f, surfaces in enumerate(list_surfaces.copy()):
        repeat = max_len - len(surfaces)
        if repeat > 0:
            surfaces.extend([surfaces[0]] * repeat)
            list_surfaces[f] = surfaces

    return list_surfaces


@requires_matplotlib
def _remove_colorbar(ax: Axes) -> None:
    """Removes the current colorbar from the axis."""
    [
        collection.colorbar.remove()
        for collection in ax.collections
        if collection.colorbar is not None
    ]


@requires_matplotlib
def init_axes(dim: int = 2, elev=105, azim=-90) -> Axes:
    """Initialize 2d or 3d axes."""
    if dim == 1 or dim == 2:
        ax = plt.subplots()[1]
    elif dim == 3:
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")
        ax.view_init(elev=elev, azim=azim)  # type: ignore [attr-defined]
    else:
        raise ValueError("dim error")
    return ax


@requires_matplotlib
def _set_axis_equal_3d(ax: Axes3D, coord: _types.FloatArray) -> None:
    """Changes axis size for 3D display.\n
    Center the part and make the axes the right size.

    Parameters
    ----------
    ax : Axes
        Axes in which figure will be created
    coord : _types.FloatArray
        mesh coordinates
    """

    # Change axis size
    xmin = np.min(coord[:, 0])
    xmax = np.max(coord[:, 0])
    ymin = np.min(coord[:, 1])
    ymax = np.max(coord[:, 1])
    zmin = np.min(coord[:, 2])
    zmax = np.max(coord[:, 2])

    max_range = np.max(np.abs([xmin - xmax, ymin - ymax, zmin - zmax]))
    max_range = max_range * 0.55

    xmid = (xmax + xmin) / 2
    ymid = (ymax + ymin) / 2
    zmid = (zmax + zmin) / 2

    ax.set_xlim([xmid - max_range, xmid + max_range])
    ax.set_ylim([ymid - max_range, ymid + max_range])
    ax.set_zlim([zmid - max_range, zmid + max_range])
    ax.set_box_aspect([1, 1, 1])


@requires_matplotlib
def _fit_view(
    ax: Axes, coord: _types.FloatArray, bounds: _types.Numbers | None = None
) -> None:
    """Frames `ax` on everything drawn in it so far, `coord` included, or on the fixed `bounds`."""
    is3d = ax.name == "3d"
    if bounds is not None:
        lims = _get_view_box(bounds)
        ax.set_xlim(*lims[0])
        ax.set_ylim(*lims[1])
        if is3d:
            ax.set_zlim(*lims[2])  # type: ignore [union-attr]
            ax.set_box_aspect([1, 1, 1])  # type: ignore [arg-type]
        else:
            ax.set_aspect("equal", adjustable="box")
    elif is3d:
        # 3D axes do not autoscale on collections: keep the union on the axes
        drawn = _merge_bounds(getattr(ax, _DRAWN_BOUNDS, None), coord)
        setattr(ax, _DRAWN_BOUNDS, drawn)
        _set_axis_equal_3d(ax, drawn)  # type: ignore [arg-type]
    else:
        ax.autoscale()
        ax.axis("equal")


@requires_matplotlib
def _annotate(
    ax: Axes,
    coord: _types.FloatArray,
    title: str = "",
    show_grid: bool = False,
    bounds: _types.Numbers | None = None,
    plot_legend: bool = False,
) -> None:
    """Frames the view (see `_fit_view`), then adds the title, grid and legend."""
    _fit_view(ax, coord, bounds)
    if title != "":
        ax.set_title(title)
    if show_grid:
        ax.grid(True)
    if plot_legend:
        ax.legend()
