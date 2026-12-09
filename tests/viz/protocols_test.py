# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import inspect

import pytest

from easyfea import viz
from easyfea.viz import Viewer
from easyfea.viz._utils import PlotOptions

from tests._signatures import assert_spelled_as
from tests.simulations._simus import assert_same_state, live_state, moved_on

VIEWERS = (viz.matplotlib, viz.pyvista)


def test_viewer_is_implemented_by_both_viewers(subtests):
    members = [name for name in vars(Viewer) if not name.startswith("_")]
    for module in VIEWERS:
        with subtests.test(module=module.__name__):
            assert all(callable(getattr(module, name, None)) for name in members)


def test_movie_simu_options_are_the_options_of_plot(subtests):
    for module in VIEWERS:
        with subtests.test(module=module.__name__):
            assert set(PlotOptions.__annotations__) <= set(
                inspect.signature(module.plot).parameters
            )


def test_viewer_plot_is_spelled_alike_by_both_viewers(subtests):
    for module in VIEWERS:
        with subtests.test(module=module.__name__):
            assert_spelled_as(Viewer.plot, module.plot)


def test_viewer_plot_mesh_is_spelled_alike_by_both_viewers(subtests):
    for module in VIEWERS:
        with subtests.test(module=module.__name__):
            assert_spelled_as(Viewer.plot_mesh, module.plot_mesh)


def test_viewer_plot_nodes_is_spelled_alike_by_both_viewers(subtests):
    for module in VIEWERS:
        with subtests.test(module=module.__name__):
            assert_spelled_as(Viewer.plot_nodes, module.plot_nodes)


def test_viewer_plot_elements_is_spelled_alike_by_both_viewers(subtests):
    for module in VIEWERS:
        with subtests.test(module=module.__name__):
            assert_spelled_as(Viewer.plot_elements, module.plot_elements)


def test_viewer_plot_boundary_conditions_is_spelled_alike_by_both_viewers(subtests):
    for module in VIEWERS:
        with subtests.test(module=module.__name__):
            assert_spelled_as(
                Viewer.plot_boundary_conditions, module.plot_boundary_conditions
            )


def test_viewer_plot_tags_is_spelled_alike_by_both_viewers(subtests):
    for module in VIEWERS:
        with subtests.test(module=module.__name__):
            assert_spelled_as(Viewer.plot_tags, module.plot_tags)


def test_viewer_plot_geoms_is_spelled_alike_by_both_viewers(subtests):
    for module in VIEWERS:
        with subtests.test(module=module.__name__):
            assert_spelled_as(Viewer.plot_geoms, module.plot_geoms)


def test_viewer_movie_simu_is_spelled_alike_by_both_viewers(subtests):
    for module in VIEWERS:
        with subtests.test(module=module.__name__):
            assert_spelled_as(Viewer.create_movie_simu, module.create_movie_simu)


def test_viewer_movie_func_is_spelled_alike_by_both_viewers(subtests):
    for module in VIEWERS:
        with subtests.test(module=module.__name__):
            assert_spelled_as(Viewer.create_movie_func, module.create_movie_func)


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_viewer_movie_simu_leaves_the_simulation_where_it_is(
    bar_simu, tmp_path, subtests
):
    simu = moved_on(bar_simu)
    live = live_state(simu)
    for module in VIEWERS:
        with subtests.test(module=module.__name__):
            module.create_movie_simu(simu, "ux", str(tmp_path / module.__name__))

            assert_same_state(live_state(simu), live)
