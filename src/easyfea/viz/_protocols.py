# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""What a viewer module can do, with each backend's defaults (`...`); mypy checks the claims at the bottom."""

from __future__ import annotations
from typing import TYPE_CHECKING, Any, Callable, Protocol

if TYPE_CHECKING:
    from typing import Unpack
    from ..utilities import _types
    from ._utils import PlotOptions


class Viewer(Protocol):
    def plot(
        self,
        obj: Any,
        result: str | _types.AnyArray | dict | None = ...,
        deform_factor: float = ...,
        coef: float = ...,
        at_nodes: bool = ...,
        *,
        cmap: str = ...,
        num_colors: int = ...,
        clim: tuple[float, float] | None = ...,
        colorbar_title: str | None = ...,
        plot_colorbar: bool = ...,
        vertical_colorbar: bool = ...,
        color: str | None = ...,
        edgecolor: str = ...,
        linewidth: float | None = ...,
        alpha: float = ...,
        plot_mesh: bool = ...,
        plot_nodes: bool = ...,
        node_size: float | None = ...,
        title: str = ...,
        label: str | None = ...,
        show_grid: bool = ...,
        bounds: _types.Numbers | None = ...,
        **kwargs: Any,
    ) -> Any:
        """Draws `obj`, colored by `result` when given; `kwargs` go to the backend's draw call."""
        ...

    def plot_mesh(
        self,
        obj: Any,
        deform_factor: float = ...,
        *,
        color: str | None = ...,
        edgecolor: str = ...,
        linewidth: float | None = ...,
        alpha: float = ...,
        plot_mesh: bool = ...,
        plot_nodes: bool = ...,
        node_size: float | None = ...,
        title: str = ...,
        label: str | None = ...,
        show_grid: bool = ...,
        bounds: _types.Numbers | None = ...,
    ) -> Any:
        """Draws the mesh."""
        ...

    def plot_nodes(
        self,
        obj: Any,
        nodes: _types.IntArray | None = ...,
        show_id: bool = ...,
        *,
        deform_factor: float = ...,
        color: str | None = ...,
        alpha: float = ...,
        node_size: float | None = ...,
        title: str = ...,
        label: str | None = ...,
        show_grid: bool = ...,
        bounds: _types.Numbers | None = ...,
    ) -> Any:
        """Draws the nodes, all of them by default."""
        ...

    def plot_elements(
        self,
        obj: Any,
        nodes: _types.IntArray | None = ...,
        dim_elem: int | None = ...,
        show_id: bool = ...,
        *,
        deform_factor: float = ...,
        color: str | None = ...,
        edgecolor: str = ...,
        linewidth: float | None = ...,
        alpha: float = ...,
        plot_mesh: bool = ...,
        plot_nodes: bool = ...,
        node_size: float | None = ...,
        title: str = ...,
        label: str | None = ...,
        show_grid: bool = ...,
        bounds: _types.Numbers | None = ...,
    ) -> Any:
        """Draws the elements using `nodes`, all of them by default."""
        ...

    def plot_boundary_conditions(
        self,
        simu: Any,
        *,
        deform_factor: float = ...,
        alpha: float = ...,
        node_size: float | None = ...,
        title: str = ...,
        show_grid: bool = ...,
        plot_legend: bool = ...,
        bounds: _types.Numbers | None = ...,
    ) -> Any:
        """Draws the boundary conditions over the mesh, `alpha` being the mesh's."""
        ...

    def plot_tags(
        self,
        obj: Any,
        *,
        deform_factor: float = ...,
        alpha: float = ...,
        linewidth: float | None = ...,
        title: str = ...,
        show_id: bool = ...,
        show_grid: bool = ...,
        use_color_cycler: bool = ...,
        dim_elems: list[int] | None = ...,
        bounds: _types.Numbers | None = ...,
    ) -> Any:
        """Draws the tagged elements of `dim_elems`, by default the mesh's two highest dimensions, and the lines, `show_id` writing the tags of `dim_elems`."""
        ...

    def plot_geoms(
        self,
        *geoms: Any,
        color: str | None = ...,
        linewidth: float | None = ...,
        alpha: float = ...,
        title: str = ...,
        label: str | None = ...,
        show_grid: bool = ...,
        plot_legend: bool = ...,
        bounds: _types.Numbers | None = ...,
    ) -> Any:
        """Draws geoms, or lists of them; `label` replaces each geom's name."""
        ...

    def create_movie_simu(
        self,
        simu: Any,
        result: str,
        folder: str,
        filename: str = ...,
        num_samples: int = ...,
        deform_factor: float = ...,
        coef: float = ...,
        at_nodes: bool = ...,
        *,
        fps: int | None = ...,
        **kwargs: Unpack[PlotOptions],
    ) -> None:
        """Movie of `result` over at most `N` saved iterations."""
        ...

    def create_movie_func(
        self,
        func: Callable[[Any, int], None],
        num_frames: int,
        folder: str,
        filename: str = ...,
        *,
        fps: int | None = ...,
    ) -> None:
        """Movie of `func(scene, i)` for `i` in `range(N)`."""
        ...


if TYPE_CHECKING:
    # here, outside the viz import cycle, where mypy knows the decorated functions
    from . import matplotlib, pyvista

    _matplotlib_viewer: Viewer = matplotlib
    _pyvista_viewer: Viewer = pyvista
