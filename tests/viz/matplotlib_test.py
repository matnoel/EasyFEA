# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import inspect
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib import colors
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.quiver import Quiver
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image

from easyfea import ElemType, viz, Mesher, models, simulations, Tic
from easyfea.geoms import Circle, CircleArc, Domain, Line, Point
from tests._owned import owned_nodes

from tests.geoms._shapes import rounded_corners
from tests.simulations._simus import (
    LOADS,
    PRESSURE,
    assert_same_state,
    incompressible_square,
    live_state,
    moved_on,
)

from ._simus import L, H, element_tags, far_meshes, untagged


def _drawn(ax, kind) -> list:
    return [c for c in ax.collections if type(c) is kind]


def _n_drawn(collection) -> int:
    """Number of polygons or segments in `collection`, 3D ones included."""
    collection.axes.figure.canvas.draw()
    return len(collection.get_paths())


def _line_points(line) -> np.ndarray:
    return np.column_stack(line.get_data())


def _texts(ax) -> list[str]:
    return [text.get_text() for text in ax.texts]


# ----------------------------------------------
# _node_to_element_values
# ----------------------------------------------
def test_node_to_element_values_gives_the_centroid_value_of_an_affine_field(
    make_mesh_2d,
):
    mesh = make_mesh_2d(elem_type=ElemType.TRI3)
    x = mesh.coord[:, 0]

    values = viz.matplotlib._node_to_element_values(mesh, 2 * x + 1, 2)

    centroids = mesh.coord[mesh.connect].mean(1)
    assert np.allclose(values, 2 * centroids[:, 0] + 1)


# ----------------------------------------------
# Plot
# ----------------------------------------------
def test_plot_colors_each_element_by_the_result_times_coef(bar_simu):
    ax = viz.matplotlib.plot(bar_simu, "Svm", at_nodes=False, coef=2.0)

    (pc,) = _drawn(ax, PolyCollection)
    assert np.allclose(pc.get_array(), 2 * bar_simu.get_result("Svm", at_nodes=False))


def test_plot_contours_a_nodal_result_over_its_whole_range(bar_simu):
    ux = bar_simu.get_result("ux")

    ax = viz.matplotlib.plot(bar_simu, "ux", num_colors=11)

    levels = ax.collections[-1].levels
    assert levels.size == 11
    assert levels[0] <= ux.min() and levels[-1] >= ux.max()


def test_plot_contours_the_pressure_on_the_cells_of_a_compact_space():
    simu = incompressible_square(ElemType.TRI6)
    space = simu._get_function_space(PRESSURE)
    simu._set_dofs_values(PRESSURE, space.coord[owned_nodes(space), 0])

    ax = viz.matplotlib.plot(simu, "pressure", num_colors=11)

    levels = ax.collections[-1].levels
    assert levels[0] <= 0 and levels[-1] >= 1


def test_plot_num_colors_splits_the_colorbar_into_as_many_levels(bar_simu):
    ax = viz.matplotlib.plot(bar_simu, "Svm", at_nodes=False, num_colors=5)

    (pc,) = _drawn(ax, PolyCollection)
    assert isinstance(pc.norm, colors.BoundaryNorm)
    assert pc.norm.boundaries.size == 5


def test_plot_clim_fixes_the_color_range(bar_simu):
    ax = viz.matplotlib.plot(bar_simu, "Svm", at_nodes=False, clim=(0, 100))

    (pc,) = _drawn(ax, PolyCollection)
    assert pc.get_clim() == (0, 100)
    assert pc.colorbar.ax.get_ylim() == (0, 100)


def test_plot_averages_the_quadrature_points_of_an_element_array(bar_simu):
    ne = bar_simu.mesh.num_elements
    values = np.arange(ne)[:, None] + np.array([-1.0, 0.0, 0.0, 1.0])

    ax = viz.matplotlib.plot(bar_simu, values, at_nodes=False)

    (pc,) = _drawn(ax, PolyCollection)
    assert np.allclose(pc.get_array(), np.arange(ne))


def test_plot_spreads_a_per_group_value_over_its_elements(bar_simu):
    mesh = bar_simu.mesh

    ax = viz.matplotlib.plot(mesh, {mesh.group_elem: 3.0}, at_nodes=False)

    (pc,) = _drawn(ax, PolyCollection)
    assert np.allclose(pc.get_array(), 3.0)


def test_plot_colors_the_faces_of_a_3d_mesh_with_their_nodal_mean(bar_simu_3d):
    mesh = bar_simu_3d.mesh
    ux = bar_simu_3d.get_result("ux")

    ax = viz.matplotlib.plot(bar_simu_3d, "ux", plot_mesh=True)

    (pc,) = _drawn(ax, Poly3DCollection)
    assert pc.get_array().size == sum(
        group_elem.num_elements for group_elem in mesh.get_list_group_elem(2)
    )
    assert np.allclose(
        pc.get_array(), viz.matplotlib._node_to_element_values(mesh, ux, 2)
    )


def test_plot_colors_an_inclined_2d_mesh_with_element_values(make_mesh_2d):
    mesh = make_mesh_2d(elem_type=ElemType.QUAD4)
    mesh.rotate(30, direction=(1, 0, 0))

    ax = viz.matplotlib.plot(
        mesh, np.arange(mesh.num_elements, dtype=float), at_nodes=False
    )

    (pc,) = _drawn(ax, Poly3DCollection)
    assert np.allclose(pc.get_array(), np.arange(mesh.num_elements))


def test_plot_without_result_draws_solid_faces(bar_simu):
    ax = viz.matplotlib.plot(bar_simu.mesh, color="red", plot_mesh=True)

    (pc,) = _drawn(ax, PolyCollection)
    assert np.allclose(pc.get_facecolor(), colors.to_rgba("red"))
    assert pc.get_array() is None


def test_plot_alpha_fades_the_faces_but_not_the_edges(bar_simu):
    ax = viz.matplotlib.plot(bar_simu.mesh, color="red", alpha=0.3, plot_mesh=True)

    (pc,) = _drawn(ax, PolyCollection)
    assert np.allclose(pc.get_facecolor()[:, 3], 0.3)
    assert np.allclose(pc.get_edgecolor()[:, 3], 1.0)


def test_plot_without_result_draws_solid_faces_in_3d(bar_simu_3d):
    ax = viz.matplotlib.plot(bar_simu_3d.mesh, color="red")

    (pc,) = _drawn(ax, Poly3DCollection)
    assert pc.get_array() is None


def test_plot_plot_mesh_adds_the_element_edges_under_a_result(bar_simu):
    ax = viz.matplotlib.plot(bar_simu, "ux", plot_mesh=True)

    (edges,) = _drawn(ax, LineCollection)
    assert len(edges.get_segments()) == bar_simu.mesh.num_elements


def test_plot_plot_nodes_marks_every_node(bar_simu):
    mesh = bar_simu.mesh

    ax = viz.matplotlib.plot(mesh, plot_nodes=True)

    (line,) = ax.lines
    assert np.allclose(_line_points(line), mesh.coord[:, :2])


def test_plot_colors_each_segment_of_a_1d_mesh(subtests, mesh_of):
    for elem_type in ElemType.get_list_elem_type(1):
        with subtests.test(elem_type=elem_type):
            mesh = mesh_of(elem_type)

            ax = viz.matplotlib.plot(
                mesh, np.arange(mesh.num_elements, dtype=float), plot_mesh=True
            )

            (pc,) = _drawn(ax, LineCollection)
            assert np.allclose(pc.get_array(), np.arange(mesh.num_elements))
            assert len(ax.lines[0].get_xdata()) == mesh.num_nodes


def test_plot_marks_the_nodes_of_a_1d_mesh_lying_in_3d():
    line = Line((0, 0), (1, 1, 1), 0.25)
    mesh = line.create_mesh_1d(ElemType.SEG2)

    ax = viz.matplotlib.plot(mesh, plot_mesh=True)

    assert ax.name == "3d"
    assert len(ax.lines[0].get_xdata()) == mesh.num_nodes


def test_plot_titles_the_figure_after_the_result(subtests, bar_simu):
    cases = [
        ("Svm", True, r"$\sigma_{vm}$"),
        ("Exx", False, r"$\epsilon_{xx}^{e}$"),
        ("ux", True, "$ux$"),
    ]
    for result, at_nodes, title in cases:
        with subtests.test(result=result):
            ax = viz.matplotlib.plot(bar_simu, result, at_nodes=at_nodes)

            assert ax.get_title() == title


def test_plot_titles_a_damage_phi_with_a_colorbar_reaching_1(phasefield_simu):
    ax = viz.matplotlib.plot(phasefield_simu, "damage", at_nodes=False)

    (pc,) = _drawn(ax, PolyCollection)
    assert ax.get_title() == r"$\phi^{e}$"
    assert pc.colorbar.ax.get_ylim()[1] >= 1


def test_plot_title_replaces_the_result_name(bar_simu):
    ax = viz.matplotlib.plot(bar_simu, "Svm", title="stress")

    assert ax.get_title() == "stress"


def test_plot_horizontal_colorbar_close_to_the_axes(bar_simu):
    ax = viz.matplotlib.plot(
        bar_simu,
        "Svm",
        at_nodes=False,
        vertical_colorbar=False,
        colorbar_is_close=True,
    )

    (pc,) = _drawn(ax, PolyCollection)
    assert pc.colorbar.orientation == "horizontal"


def test_plot_plot_colorbar_false_draws_no_colorbar(bar_simu):
    ax = viz.matplotlib.plot(bar_simu, "Svm", at_nodes=False, plot_colorbar=False)

    (pc,) = _drawn(ax, PolyCollection)
    assert pc.colorbar is None


def test_plot_show_grid_shows_the_grid(bar_simu):
    ax = viz.matplotlib.plot(bar_simu.mesh, show_grid=True)

    assert all(line.get_visible() for line in ax.get_xgridlines())


def test_plot_on_3d_axes_draws_a_2d_mesh_in_3d(bar_simu):
    ax = viz.matplotlib.init_axes(3)

    viz.matplotlib.plot(bar_simu.mesh, ax=ax)

    assert len(_drawn(ax, Poly3DCollection)) == 1


def test_plot_folder_saves_the_figure_after_the_result(subtests, bar_simu, tmp_path):
    for result, filename in [("Svm", "Svm"), (None, "mesh")]:
        with subtests.test(filename=filename):
            viz.matplotlib.plot(bar_simu, result, folder=str(tmp_path))

            assert (tmp_path / f"{filename}.pdf").is_file()


def test_plot_refuses_lw(bar_simu):
    with pytest.raises(ValueError, match="linewidth"):
        viz.matplotlib.plot(bar_simu.mesh, lw=2)


def test_plot_refuses_every_matplotlib_spelling_of_its_options(subtests, bar_simu):
    options = inspect.signature(viz.matplotlib.plot).parameters
    for option, spellings in viz.matplotlib._KWARGS_ALIASES.items():
        assert option in options
        for spelling in spellings:
            with subtests.test(spelling=spelling):
                with pytest.raises(
                    ValueError, match=f"'{spelling}' is set through '{option}'"
                ):
                    viz.matplotlib.plot(bar_simu.mesh, **{spelling: 1})


def test_plot_refuses_the_options_spelled_as_before_the_rename(subtests, bar_simu):
    for name in ("plotMesh", "nColors", "showGrid", "deformFactor", "nodeValues"):
        with subtests.test(name=name):
            with pytest.raises((AttributeError, TypeError, ValueError)):
                viz.matplotlib.plot(bar_simu.mesh, **{name: 1})


def test_plot_forwards_other_kwargs_to_matplotlib(bar_simu):
    ax = viz.matplotlib.plot(bar_simu.mesh, color="c", hatch="/")

    assert ax.collections[0].get_hatch() == "/"


def test_plot_bounds_of_four_values_fix_a_2d_view(bar_simu):
    ax = viz.matplotlib.plot(bar_simu.mesh, bounds=(0, 1, 0, 0.5))

    assert ax.get_xlim() == (0, 1)
    assert ax.get_ylim() == (0, 0.5)


def test_plot_bounds_of_five_values_are_refused(bar_simu):
    with pytest.raises(ValueError, match="bounds"):
        viz.matplotlib.plot(bar_simu.mesh, bounds=(0, 1, 0, 1, 0))


# ----------------------------------------------
# plot_mesh
# ----------------------------------------------
def test_plot_mesh_draws_one_shape_per_element(subtests, mesh_of):
    for elem_type in (
        ElemType.get_list_elem_type(1)
        + ElemType.get_list_elem_type(2)
        + ElemType.get_list_elem_type(3)
    ):
        with subtests.test(elem_type=elem_type):
            mesh = mesh_of(elem_type)
            dim = 2 if mesh.dim == 3 else mesh.dim
            ne = sum(
                group_elem.num_elements for group_elem in mesh.get_list_group_elem(dim)
            )

            ax = viz.matplotlib.plot_mesh(mesh)

            assert _n_drawn(ax.collections[0]) == ne


def test_plot_mesh_titles_the_figure_with_the_mesh(bar_simu):
    mesh = bar_simu.mesh

    ax = viz.matplotlib.plot_mesh(mesh)

    assert ax.get_title() == str(mesh).replace("\n", ", ")


def test_plot_mesh_marks_the_nodes_of_a_1d_mesh():
    line = Line((0, 0), (1, 0), 0.25)
    mesh = line.create_mesh_1d(ElemType.SEG2)

    ax = viz.matplotlib.plot_mesh(mesh)

    assert np.allclose(_line_points(ax.lines[0]), mesh.coord[:, :2])


def test_plot_mesh_draws_the_deformed_mesh_in_red_over_the_undeformed(bar_simu):
    ux = bar_simu.get_result("ux")

    ax = viz.matplotlib.plot_mesh(bar_simu, deform_factor=10, plot_nodes=True)

    deformed, undeformed = _drawn(ax, LineCollection)
    assert np.allclose(deformed.get_color(), colors.to_rgba("red"))
    x_def = np.concatenate(deformed.get_segments())[:, 0]
    x = np.concatenate(undeformed.get_segments())[:, 0]
    assert np.isclose(x.max(), L)
    assert np.isclose(x_def.max(), L + 10 * ux.max())
    nodes, nodes_def = ax.lines
    assert np.isclose(nodes_def.get_xdata().max(), L + 10 * ux.max())


def test_plot_mesh_draws_a_deformed_3d_mesh_in_3d(bar_simu_3d):
    ax = viz.matplotlib.plot_mesh(bar_simu_3d, deform_factor=10)

    assert ax.name == "3d"
    assert len(ax.collections) == 2


def test_plot_mesh_folder_saves_mesh_pdf(bar_simu, tmp_path):
    viz.matplotlib.plot_mesh(bar_simu.mesh, folder=str(tmp_path))

    assert (tmp_path / "mesh.pdf").is_file()


def _assert_view_covers_both(draw: Callable) -> None:
    """`draw` on the axes of a far mesh widens the view to both."""
    mesh_big, mesh_small = far_meshes()

    ax = viz.matplotlib.plot_mesh(mesh_big)
    draw(mesh_small, ax=ax)

    xmin, xmax = ax.get_xlim()
    assert xmin <= 0 and xmax >= 21


def test_plot_mesh_3d_view_covers_every_mesh_drawn():
    _assert_view_covers_both(viz.matplotlib.plot_mesh)


def test_plot_mesh_bounds_fix_the_3d_view():
    mesh_big, _ = far_meshes()

    ax = viz.matplotlib.plot_mesh(mesh_big, bounds=(0, 5, 0, 5, 0, 5))

    assert ax.get_xlim() == (0, 5)
    assert ax.get_zlim() == (0, 5)


# ----------------------------------------------
# _plot_obj
# ----------------------------------------------
def test_plot_obj_draws_transparent_gray_faces(bar_simu):
    ax = viz.matplotlib._plot_obj(bar_simu, alpha=0.5)

    (pc,) = _drawn(ax, PolyCollection)
    assert np.allclose(pc.get_facecolor(), colors.to_rgba("gray", 0.5))


# ----------------------------------------------
# plot_nodes
# ----------------------------------------------
def test_plot_nodes_marks_each_given_node_once(bar_simu):
    mesh = bar_simu.mesh
    nodes = mesh.get_nodes_where(lambda x, y, z: x == 0)

    ax = viz.matplotlib.plot_nodes(mesh, np.concatenate([nodes, nodes]))

    points = _line_points(ax.lines[0])
    assert len(points) == len(nodes)
    assert np.allclose(points[:, 0], 0)


def test_plot_nodes_marks_every_node_by_default(bar_simu):
    mesh = bar_simu.mesh

    ax = viz.matplotlib.plot_nodes(mesh)

    assert np.allclose(_line_points(ax.lines[0]), mesh.coord[:, :2])


def test_plot_nodes_show_id_writes_each_node_number(bar_simu):
    nodes = np.array([0, 3, 5])

    ax = viz.matplotlib.plot_nodes(bar_simu.mesh, nodes, show_id=True)

    assert sorted(_texts(ax)) == ["0", "3", "5"]


def test_plot_nodes_marks_the_displaced_nodes(bar_simu):
    ux = bar_simu.get_result("ux")

    ax = viz.matplotlib.plot_nodes(bar_simu, deform_factor=10)

    assert np.isclose(ax.lines[0].get_xdata().max(), L + 10 * ux.max())


def test_plot_nodes_draws_nothing_for_no_node(bar_simu):
    ax = viz.matplotlib.plot_nodes(bar_simu.mesh, [])

    assert len(ax.lines) == 0


def test_plot_nodes_on_3d_axes_marks_the_nodes_in_3d(bar_simu):
    ax = viz.matplotlib.init_axes(3)

    viz.matplotlib.plot_nodes(bar_simu.mesh, ax=ax)

    assert np.allclose(np.column_stack(ax.lines[0].get_data_3d()), bar_simu.mesh.coord)


def test_plot_nodes_3d_view_covers_every_mesh_drawn():
    _assert_view_covers_both(viz.matplotlib.plot_nodes)


# ----------------------------------------------
# plot_elements
# ----------------------------------------------
def test_plot_elements_draws_the_elements_made_of_the_nodes(bar_simu):
    mesh = bar_simu.mesh
    nodes = mesh.get_nodes_where(lambda x, y, z: x < L / 4)

    ax = viz.matplotlib.plot_elements(mesh, nodes, show_id=True, plot_nodes=True)

    (pc,) = _drawn(ax, PolyCollection)
    # one column of the 6 × 3 grid
    assert len(pc.get_paths()) == 3
    assert len(ax.texts) == 3
    assert np.allclose(ax.lines[0].get_xdata().max(), L / 6)


def test_plot_elements_dim_elem_1_draws_the_edges(bar_simu):
    mesh = bar_simu.mesh

    ax = viz.matplotlib.plot_elements(mesh, dim_elem=1)

    (lines,) = _drawn(ax, LineCollection)
    assert len(lines.get_segments()) == mesh.get_list_group_elem(1)[0].num_elements


def test_plot_elements_returns_none_without_elements_of_that_dimension(bar_simu):
    assert viz.matplotlib.plot_elements(bar_simu.mesh, dim_elem=3) is None


def test_plot_elements_draws_nothing_when_no_element_is_made_of_the_nodes(bar_simu):
    mesh = bar_simu.mesh
    nodes_right = mesh.get_nodes_where(lambda x, y, z: x == L)

    ax = viz.matplotlib.plot_elements(mesh, nodes_right)

    assert len(ax.collections) == 0


def test_plot_elements_3d_view_covers_every_mesh_drawn():
    _assert_view_covers_both(viz.matplotlib.plot_elements)


# ----------------------------------------------
# plot_boundary_conditions
# ----------------------------------------------
def _markers(ax) -> dict[str, str]:
    return {line.get_label(): line.get_marker() for line in ax.lines}


def _arrow_ends(ax) -> list[np.ndarray]:
    """Where the arrows of each `ax.quiver` end, one array per call."""
    return [
        np.column_stack([quiver.X + quiver.U, quiver.Y + quiver.V])
        for quiver in _drawn(ax, Quiver)
    ]


def test_plot_boundary_conditions_draws_the_nodes_a_space_adds():
    U = simulations.Elastic.U
    domain = Domain((0, 0), (1, 1), 1.0)
    mesh = domain.create_mesh_2d(
        [], ElemType.QUAD4, is_organised=True
    )._with_function_space(U, 2)
    simu = simulations.Elastic(mesh, models.elastic.Isotropic(2))
    nodes_left = mesh.get_nodes_where(lambda x, y, z: x == 0, problem_type=U)
    nodes_right = mesh.get_nodes_where(lambda x, y, z: x == 1, problem_type=U)
    simu.add_dirichlet(nodes_left, [0.1, 0], ["x", "y"])
    simu.add_dirichlet(nodes_right, [0, 0], ["x", "y"])
    space = mesh._get_function_space(U)
    u_n = np.zeros((space.num_nodes, 2))
    u_n[:, 0] = 0.1 * (1 - space.coord[:, 0])
    simu._set_dofs_values(U, u_n.ravel())

    ax = viz.matplotlib.plot_boundary_conditions(simu)
    (ends,) = _arrow_ends(ax)
    assert np.allclose(ends[:, 0], 0)
    assert sorted(ends[:, 1].tolist()) == [0, 0.5, 1]

    # each moves by its own displacement, the mid node too
    ax = viz.matplotlib.plot_boundary_conditions(simu, deform_factor=2.0)
    (ends,) = _arrow_ends(ax)
    assert np.allclose(ends[:, 0], 0.2)
    assert sorted(ends[:, 1].tolist()) == [0, 0.5, 1]


def test_plot_boundary_conditions_marks_each_condition_by_its_direction(bar_simu):
    mesh = bar_simu.mesh
    nodes_left = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_right = mesh.get_nodes_where(lambda x, y, z: x == L)
    nodes_top = mesh.get_nodes_where(lambda x, y, z: y == H)
    nodes_bottom = mesh.get_nodes_where(lambda x, y, z: y == 0)
    bar_simu.reset_bc()
    bar_simu.add_dirichlet(nodes_left, [0, 0], ["x", "y"], description="clamp")
    bar_simu.add_neumann(nodes_right, [-1], ["x"], description="left")
    bar_simu.add_neumann(nodes_right, [1], ["x"], description="right")
    bar_simu.add_neumann(nodes_top, [-1], ["y"], description="down")
    bar_simu.add_neumann(nodes_bottom, [1], ["y"], description="up")

    ax = viz.matplotlib.plot_boundary_conditions(bar_simu)

    assert _markers(ax) == {
        "Dirichlet clamp [x, y]": "X",
        "Neumann left [x]": "<",
        "Neumann right [x]": ">",
        "Neumann down [y]": "v",
        "Neumann up [y]": "^",
    }
    assert [t.get_text() for t in ax.get_legend().get_texts()] == list(_markers(ax))


def test_plot_boundary_conditions_marks_z_and_3d_conditions(bar_simu_3d):
    mesh = bar_simu_3d.mesh
    nodes_left = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_right = mesh.get_nodes_where(lambda x, y, z: x == L)
    bar_simu_3d.reset_bc()
    bar_simu_3d.add_dirichlet(nodes_left, [0, 0, 0], ["x", "y", "z"], description="a")
    bar_simu_3d.add_neumann(nodes_right, [1], ["z"], description="b")

    ax = viz.matplotlib.plot_boundary_conditions(bar_simu_3d)

    assert _markers(ax) == {"Dirichlet a [x, y, z]": "s", "Neumann b [z]": "d"}


def test_plot_boundary_conditions_draws_one_arrow_for_a_load_on_every_node(
    bar_simu,
):
    mesh = bar_simu.mesh
    bar_simu.reset_bc()
    bar_simu.add_volume_load(mesh.nodes, [1], ["y"])

    ax = viz.matplotlib.plot_boundary_conditions(bar_simu, alpha=0.5)

    (ends,) = _arrow_ends(ax)
    assert np.allclose(ends, [[L / 2, H / 2]])
    assert len(_drawn(ax, PolyCollection)) == 1


def test_plot_boundary_conditions_marks_a_temperature_with_a_dot(bar_simu):
    mesh = bar_simu.mesh
    simu = simulations.Thermal(mesh, models.Thermal(1.0))
    nodes_left = mesh.get_nodes_where(lambda x, y, z: x == 0)
    simu.add_dirichlet(nodes_left, [1.0], ["t"], description="hot")

    ax = viz.matplotlib.plot_boundary_conditions(simu)

    assert _markers(ax) == {"Dirichlet hot [t]": "o"}


def test_plot_boundary_conditions_marks_a_beam_connection_with_a_dot(frame_simu):
    ax = viz.matplotlib.plot_boundary_conditions(frame_simu)

    markers = _markers(ax)
    assert markers["Connection Hinged [x, y]"] == "o"


def test_plot_boundary_conditions_draws_the_z_load_of_a_3d_beam_in_a_plane():
    # planar geometry, 3D axes
    domain = Domain((-0.1, -0.1), (0.1, 0.1))
    section = domain.create_mesh_2d([], ElemType.TRI3)
    beam = models.beam.Isotropic(3, Line((0, 0), (0, L), L), section, 210e3, 0.3)
    list_beam = [beam]
    mesh = Mesher().create_mesh_beams(list_beam)
    simu = simulations.Beam(mesh, list_beam)
    simu.add_neumann(mesh.get_nodes_point((0, L)), [-1.0, 1.0], ["y", "z"])

    ax = viz.matplotlib.plot_boundary_conditions(simu)

    assert ax.name == "3d"
    arrows = np.asarray(ax.collections[-1]._segments3d)
    assert np.ptp(arrows[..., 2]) > 0


# ----------------------------------------------
# plot_geoms
# ----------------------------------------------
def test_plot_geoms_draws_on_the_given_axes(subtests):
    line = Line((0, 0), (5, 1))
    domain = Domain((0, 0), (1, 1, 1))
    circle = Circle((0, 0), 5, n=(1, 1, 1))
    arc = CircleArc((3, 1, 3), (-3, 1, 3), center=(0, 1))
    corners = rounded_corners()
    contour = corners.get_contour()
    for geom in (line, domain, circle, arc, corners, contour):
        with subtests.test(geom=type(geom).__name__):
            ax = viz.matplotlib.plot_geoms(geom)
            num_lines = len(ax.lines)

            moved = geom.translate(10, copy=True)
            assert viz.matplotlib.plot_geoms(moved, ax=ax) is ax
            assert len(ax.lines) > num_lines


def test_plot_geoms_label_replaces_each_name():
    line = Line((0, 0), (1, 0))
    circle = Circle((0, 0), 1)

    ax = viz.matplotlib.plot_geoms([line, circle], label="geom", plot_points=False)

    assert [line.get_label() for line in ax.lines] == ["geom", "geom"]


def test_plot_geoms_skips_points():
    point = Point(1, 1)

    ax = viz.matplotlib.plot_geoms(point, plot_legend=False)

    assert ax.name == "rectilinear"
    assert len(ax.lines) == 0


def test_plot_geoms_out_of_plane_opens_3d_axes():
    line = Line((0, 0), (1, 1, 1))

    ax = viz.matplotlib.plot_geoms(line)

    assert ax.name == "3d"


# ----------------------------------------------
# plot_tags
# ----------------------------------------------
def test_plot_tags_writes_each_tag(subtests, mesh_of):
    for elem_type in (ElemType.QUAD4, ElemType.HEXA8):
        with subtests.test(elem_type=elem_type):
            mesh = mesh_of(elem_type)

            ax = viz.matplotlib.plot_tags(mesh, dim_elems=list(range(mesh.dim + 1)))

            assert sorted(_texts(ax)) == sorted(element_tags(mesh))


def test_plot_tags_use_color_cycler_colors_the_surfaces_from_tab10(make_mesh_2d):
    mesh = make_mesh_2d(elem_type=ElemType.QUAD4)

    ax = viz.matplotlib.plot_tags(mesh, use_color_cycler=True, show_id=False)

    surfaces = [pc for pc in _drawn(ax, PolyCollection) if pc.get_label() == "S0"]
    tab10 = [colors.to_rgb(c) for c in plt.get_cmap("tab10").colors]
    assert tuple(surfaces[0].get_facecolor()[0][:3]) in tab10
    assert len(ax.texts) == 0


def test_plot_tags_returns_none_withoutelement_tags(bar_simu):
    assert viz.matplotlib.plot_tags(untagged(bar_simu.mesh)) is None


def test_plot_tags_folder_saves_geom_pdf(bar_simu, tmp_path):
    viz.matplotlib.plot_tags(bar_simu.mesh, folder=str(tmp_path))

    assert (tmp_path / "geom.pdf").is_file()


# ----------------------------------------------
# plot_energy
# ----------------------------------------------
def _energies(simu) -> list[float]:
    values = []
    for i in range(simu.num_iterations):
        simu.set_iter(i)
        values.extend(simu.get_results_dict_energy().values())
    simu.set_iter(-1)
    return values


def test_plot_energy_draws_the_energy_of_each_saved_iteration(bar_simu):
    energies = _energies(bar_simu)

    viz.matplotlib.plot_energy(bar_simu, plot_sol_max=False)

    (ax,) = plt.gcf().axes
    assert np.allclose(ax.lines[0].get_ydata(), energies)
    assert ax.get_xlabel() == "iter"


def test_plot_energy_n_caps_the_iterations_drawn(bar_simu):
    viz.matplotlib.plot_energy(bar_simu, plot_sol_max=False, num_samples=2)

    (ax,) = plt.gcf().axes
    assert list(ax.lines[0].get_xdata()) == [0, 2]


def test_plot_energy_adds_the_max_solution_and_the_load(bar_simu, tmp_path):
    load = np.array(LOADS)
    displacement = np.array([0.1, 0.2, 0.3])

    viz.matplotlib.plot_energy(bar_simu, load, displacement, folder=str(tmp_path))

    ax_energy, ax_sol_max, ax_load = plt.gcf().axes
    assert np.allclose(ax_energy.lines[0].get_xdata(), displacement)
    assert np.allclose(ax_load.lines[0].get_ydata(), load * 1e-3)
    assert (tmp_path / "Energy.pdf").is_file()


def test_plot_energy_leaves_the_simulation_where_it_is(bar_simu):
    simu = moved_on(bar_simu)
    live = live_state(simu)

    viz.matplotlib.plot_energy(simu)

    assert_same_state(live_state(simu), live)


def test_plot_energy_draws_nothing_for_a_simulation_without_energy(bar_simu):
    simu = simulations.Thermal(bar_simu.mesh, models.Thermal(1.0))

    viz.matplotlib.plot_energy(simu)

    assert plt.get_fignums() == []


# ----------------------------------------------
# plot_iter_summary
# ----------------------------------------------
def test_plot_iter_summary_draws_one_graph_per_summary_value(phasefield_simu, tmp_path):
    iterations, list_label_values = phasefield_simu.get_results_iter_summary()

    viz.matplotlib.plot_iter_summary(phasefield_simu, folder=str(tmp_path))

    axs = plt.gcf().axes
    assert [ax.get_ylabel() for ax in axs] == [lv[0] for lv in list_label_values]
    for ax, (_, values) in zip(axs, list_label_values):
        assert np.allclose(ax.lines[0].get_ydata(), values)
    assert (tmp_path / "resumeConvergence.pdf").is_file()


def test_plot_iter_summary_keeps_the_iterations_between_iter_min_and_iter_max(
    phasefield_simu,
):
    viz.matplotlib.plot_iter_summary(phasefield_simu, iter_min=1, iter_max=1)

    assert list(plt.gcf().axes[0].lines[0].get_xdata()) == [1]


def test_plot_iter_summary_draws_nothing_without_a_summary(bar_simu):
    viz.matplotlib.plot_iter_summary(bar_simu)

    assert plt.get_fignums() == []


# ----------------------------------------------
# plot_tic_history
# ----------------------------------------------
@pytest.fixture
def tic_history():
    Tic.clear()
    tic = Tic()
    tic.tac("Assembly", "K")
    tic.tac("Assembly", "F")
    tic.tac("Solve", "x")
    yield
    Tic.clear()


def test_plot_tic_history_draws_one_bar_per_category(tic_history, tmp_path):
    viz.matplotlib.plot_tic_history(str(tmp_path))

    (ax,) = plt.gcf().axes
    assert sorted(c.get_label() for c in ax.containers) == ["Assembly", "Solve"]
    assert (tmp_path / "TicTac_Summary.pdf").is_file()


def test_plot_tic_history_details_adds_a_figure_per_category_with_subcategories(
    tic_history, tmp_path
):
    viz.matplotlib.plot_tic_history(str(tmp_path), details=True)

    assert len(plt.get_fignums()) == 2
    assert len(list(tmp_path.glob("TicTac*_Assembly.pdf"))) == 1


def test_plot_tic_history_draws_nothing_without_history():
    Tic.clear()

    viz.matplotlib.plot_tic_history()

    assert plt.get_fignums() == []


# ----------------------------------------------
# _plot_bar
# ----------------------------------------------
def test_plot_bar_writes_each_time_in_or_beside_its_bar():
    ax = plt.subplots()[1]

    viz.matplotlib._plot_bar(ax, ["long", "short"], [1.0, 0.1], [2, 1], "times")

    assert [p.get_width() for p in ax.patches] == [1.0, 0.1]
    long, short = ax.texts
    assert "(2 x " in long.get_text() and long.get_color() == "white"
    assert "(2 x " not in short.get_text() and short.get_color() == "black"
    assert ax.get_title() == "times"


# ----------------------------------------------
# create_movie_simu / create_movie_func
# ----------------------------------------------
@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_movie_simu_writes_one_frame_per_iteration_up_to_n(bar_simu, tmp_path):
    viz.matplotlib.create_movie_simu(
        bar_simu, "ux", str(tmp_path), "ux.gif", num_samples=2, plot_mesh=True
    )

    with Image.open(tmp_path / "ux.gif") as gif:
        assert gif.n_frames == 2
        assert gif.info["duration"] == 100  # 10 fps


def test_movie_simu_needs_a_simulation(bar_simu, tmp_path):
    viz.matplotlib.create_movie_simu(bar_simu.mesh, "ux", str(tmp_path))

    assert list(tmp_path.iterdir()) == []


def test_movie_simu_needs_the_gathered_simulation(bar_simu, monkeypatch, tmp_path):
    """Rank 0 alone reading a partitioned simulation's results would hang on their collectives."""
    monkeypatch.setattr(type(bar_simu), "is_gathered", property(lambda self: False))

    with pytest.raises(ValueError, match="_gather"):
        viz.matplotlib.create_movie_simu(bar_simu, "Svm", str(tmp_path))


def test_movie_func_calls_func_once_per_frame(tmp_path):
    calls = []

    def func(fig, i):
        calls.append(i)
        fig.gca().plot([0, i])

    viz.matplotlib.create_movie_func(func, 3, str(tmp_path), "f.gif", fps=5, show=False)

    assert calls == [0, 1, 2]
    with Image.open(tmp_path / "f.gif") as gif:
        assert gif.n_frames == 3
        assert gif.info["duration"] == 200


# ----------------------------------------------
# save_fig
# ----------------------------------------------
def test_save_fig_strips_the_characters_a_filename_cannot_hold(tmp_path):
    plt.plot([0, 1])

    viz.matplotlib.save_fig(str(tmp_path), ' a:b?"c. ', extension="png")

    assert [p.name for p in tmp_path.iterdir()] == ["abc.png"]


def test_save_fig_without_folder_saves_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plt.plot([0, 1])

    viz.matplotlib.save_fig("", "figure")

    assert list(tmp_path.iterdir()) == []


# ----------------------------------------------
# _get_list_surfaces
# ----------------------------------------------
def test_get_list_surfaces_pads_every_group_to_the_same_length(make_mesh_3d):
    mesh = make_mesh_3d(elem_type=ElemType.PRISM6)

    list_surfaces = viz.matplotlib._get_list_surfaces(mesh, 2)

    tri, quad = list_surfaces
    assert len(tri) == len(quad) == 5
    assert tri[-1] == tri[0]


# ----------------------------------------------
# _remove_colorbar
# ----------------------------------------------
def test_remove_colorbar_removes_the_colorbar_of_the_axes(bar_simu):
    ax = viz.matplotlib.plot(bar_simu, "Svm", at_nodes=False)
    assert len(ax.figure.axes) == 2

    viz.matplotlib._remove_colorbar(ax)

    assert len(ax.figure.axes) == 1


# ----------------------------------------------
# init_axes
# ----------------------------------------------
def test_init_axes_opens_axes_of_the_dimension():
    names = [viz.matplotlib.init_axes(dim).name for dim in (1, 2, 3)]

    assert names == ["rectilinear", "rectilinear", "3d"]


def test_init_axes_orients_3d_axes():
    ax = viz.matplotlib.init_axes(3, elev=30, azim=45)

    assert (ax.elev, ax.azim) == (30, 45)


def test_init_axes_refuses_a_fourth_dimension():
    with pytest.raises(ValueError):
        viz.matplotlib.init_axes(4)


# ----------------------------------------------
# _set_axis_equal_3d
# ----------------------------------------------
def test_axis_equal_3d_centers_equal_ranges_on_the_points():
    ax = viz.matplotlib.init_axes(3)
    coord = np.array([[0, 0, 0], [2, 1, 4]], dtype=float)

    viz.matplotlib._set_axis_equal_3d(ax, coord)

    half = 0.55 * 4
    assert np.allclose(ax.get_xlim(), (1 - half, 1 + half))
    assert np.allclose(ax.get_ylim(), (0.5 - half, 0.5 + half))
    assert np.allclose(ax.get_zlim(), (2 - half, 2 + half))


# ----------------------------------------------
# _fit_view
# ----------------------------------------------
def test_fit_view_keeps_every_3d_point_drawn_in_view():
    ax = viz.matplotlib.init_axes(3)

    viz.matplotlib._fit_view(ax, np.array([[0.0, 0, 0], [1, 1, 1]]))
    viz.matplotlib._fit_view(ax, np.array([[9.0, 9, 9], [10, 10, 10]]))

    xmin, xmax = ax.get_xlim()
    assert xmin <= 0 and xmax >= 10


def test_fit_view_bounds_fix_the_view():
    ax = viz.matplotlib.init_axes(2)

    viz.matplotlib._fit_view(ax, np.zeros((1, 3)), bounds=(-1, 1, -2, 2))

    assert ax.get_xlim() == (-1, 1) and ax.get_ylim() == (-2, 2)


def test_fit_view_frames_2d_axes_on_what_they_hold():
    ax = viz.matplotlib.init_axes(2)
    ax.plot([0, 4], [0, 1])

    viz.matplotlib._fit_view(ax, np.zeros((1, 3)))

    xmin, xmax = ax.get_xlim()
    assert xmin <= 0 and xmax >= 4


# ----------------------------------------------
# _annotate
# ----------------------------------------------
def test_annotate_adds_the_title_grid_and_legend():
    ax = viz.matplotlib.init_axes(2)
    ax.plot([0, 1], label="line")

    viz.matplotlib._annotate(ax, np.zeros((1, 3)), "title", True, None, True)

    assert ax.get_title() == "title"
    assert all(line.get_visible() for line in ax.get_xgridlines())
    assert ax.get_legend() is not None
