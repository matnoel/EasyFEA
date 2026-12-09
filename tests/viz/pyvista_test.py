# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import inspect

import numpy as np
import pytest
import pyvista as pv
from PIL import Image

from easyfea import ElemType, Mesh, models, viz, simulations
from easyfea.fem import GroupElemFactory
from easyfea.geoms import Circle, CircleArc, Domain, Line, Point, Points

from ._simus import L, H, element_tags, far_meshes, untagged


def _meshes(plotter: pv.Plotter, kind=pv.DataSet) -> list:
    return [mesh for mesh in plotter.meshes if isinstance(mesh, kind)]


def _actor(plotter: pv.Plotter, dataset):
    """The actor drawing `dataset`."""
    for actor in plotter.renderer.actors.values():
        if isinstance(actor, pv.Actor) and actor.mapper.dataset is dataset:
            return actor
    raise KeyError("dataset not drawn")


def _n_legend(plotter: pv.Plotter) -> int:
    return plotter.legend.GetNumberOfEntries() if plotter.legend else 0


def _legend_labels(plotter: pv.Plotter) -> set[str]:
    legend = plotter.legend
    return {legend.GetEntryString(i) for i in range(_n_legend(plotter))}


def _has_title(plotter: pv.Plotter) -> bool:
    return "title" in plotter.renderer.actors


# ----------------------------------------------
# Plot
# ----------------------------------------------
def test_plot_colors_the_nodes_by_the_result_times_coef(bar_simu):
    plotter = viz.pyvista.plot(bar_simu, "ux", coef=2.0)

    (grid,) = _meshes(plotter)
    assert np.allclose(grid.point_data["ux"], 2 * bar_simu.get_result("ux"))
    assert list(plotter.scalar_bars.keys()) == ["ux"]


def test_plot_colors_the_elements_by_the_result(bar_simu):
    plotter = viz.pyvista.plot(bar_simu, "Svm", at_nodes=False)

    (grid,) = _meshes(plotter)
    assert np.allclose(
        grid.cell_data["Svm"], bar_simu.get_result("Svm", at_nodes=False)
    )


def test_plot_averages_the_quadrature_points_of_an_element_array(bar_simu):
    ne = bar_simu.mesh.num_elements
    values = np.arange(ne)[:, None] + np.array([-1.0, 0.0, 0.0, 1.0])

    plotter = viz.pyvista.plot(bar_simu, values, at_nodes=False)

    (grid,) = _meshes(plotter)
    assert np.allclose(grid.cell_data["array"], np.arange(ne))


def test_plot_spreads_a_per_group_value_over_its_elements(bar_simu):
    mesh = bar_simu.mesh

    plotter = viz.pyvista.plot(mesh, {mesh.group_elem: 3.0}, at_nodes=False)

    (grid,) = _meshes(plotter)
    assert np.allclose(grid.cell_data["array"], 3.0)


def test_plot_colorbar_title_and_scalar_bar_kwargs_name_the_colorbar(bar_simu):
    plotter = viz.pyvista.plot(
        bar_simu,
        "ux",
        colorbar_title="u",
        vertical_colorbar=False,
        scalar_bar_kwargs={"title": "u_x"},
    )

    (bar,) = plotter.scalar_bars.values()
    assert list(plotter.scalar_bars.keys()) == ["u_x"]
    assert bar.GetOrientation() == 0  # horizontal


def test_plot_plot_colorbar_false_draws_no_colorbar(bar_simu):
    plotter = viz.pyvista.plot(bar_simu, "ux", plot_colorbar=False)

    assert len(plotter.scalar_bars) == 0


def test_plot_without_result_draws_solid_edged_faces(bar_simu):
    plotter = viz.pyvista.plot(
        bar_simu.mesh,
        color="red",
        plot_mesh=True,
        alpha=0.5,
        linewidth=3,
        title="mesh",
    )

    (grid,) = _meshes(plotter, pv.UnstructuredGrid)
    (edges,) = _meshes(plotter, pv.PolyData)
    prop = _actor(plotter, grid).prop
    assert grid.n_cells == bar_simu.mesh.num_elements
    assert prop.color == pv.Color("red")
    assert prop.opacity == 0.5
    assert _actor(plotter, edges).prop.line_width == 3
    assert _has_title(plotter)
    assert len(plotter.scalar_bars) == 0


def test_plot_plot_mesh_draws_each_element_outline_not_the_vtk_edges(subtests, mesh_of):
    # loops per element: 1 in 2D; in 3D, only the boundary faces
    for elem_type in (ElemType.TRI6, ElemType.QUAD8, ElemType.TETRA10, ElemType.HEXA8):
        with subtests.test(elem_type=elem_type):
            mesh = mesh_of(elem_type)
            group_elem = mesh.group_elem

            plotter = viz.pyvista.plot(mesh, plot_mesh=True)

            (grid,) = _meshes(plotter, pv.UnstructuredGrid)
            (edges,) = _meshes(plotter, pv.PolyData)
            assert not _actor(plotter, grid).prop.show_edges
            # every loop goes through all the nodes of its face, mid-side nodes included
            num_poly = group_elem.surfaces.shape[1]
            assert (
                edges.lines.reshape(-1, num_poly + 2)[:, 0].tolist()
                == [num_poly + 1] * edges.n_lines
            )
            if mesh.dim == 2:
                assert edges.n_lines == mesh.num_elements
            else:
                assert (
                    edges.n_lines
                    == grid.extract_surface(
                        nonlinear_subdivision=0, algorithm="dataset_surface"
                    ).n_cells
                )


def _tetra_on_prism() -> Mesh:
    """A prism (nodes 0-5) and a tetra (3, 4, 5, 6) on its top triangle."""
    coord = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [0, 0, 2]],
        dtype=float,
    )
    prism = GroupElemFactory.create(
        ElemType.PRISM6, np.array([[0, 1, 2, 3, 4, 5]]), coord
    )
    tetra = GroupElemFactory.create(ElemType.TETRA4, np.array([[3, 4, 5, 6]]), coord)
    return Mesh({ElemType.PRISM6: prism, ElemType.TETRA4: tetra})


def test_plot_plot_mesh_hides_the_face_between_a_tetra_and_a_prism():
    plotter = viz.pyvista.plot(_tetra_on_prism(), plot_mesh=True)

    (edges,) = _meshes(plotter, pv.PolyData)
    assert edges.n_lines == 5 + 4 - 2


def test_plot_plot_mesh_keeps_the_vtk_edges_of_a_pyvista_dataset():
    plotter = viz.pyvista.plot(pv.Sphere(), plot_mesh=True)

    (sphere,) = _meshes(plotter)
    assert _actor(plotter, sphere).prop.show_edges


def test_plot_colors_a_pyvista_dataset_by_its_named_array():
    sphere = pv.Sphere()
    sphere["z"] = sphere.points[:, 2]

    plotter = viz.pyvista.plot(sphere, "z")

    assert list(plotter.scalar_bars.keys()) == ["z"]


def test_plot_draws_a_pyvista_dataset_solid_for_an_unknown_array():
    sphere = pv.Sphere()

    plotter = viz.pyvista.plot(sphere, "z")

    assert len(plotter.scalar_bars) == 0


def test_plot_draws_on_the_given_plotter(bar_simu):
    plotter = viz.pyvista.plot(bar_simu.mesh)

    assert viz.pyvista.plot(bar_simu, "ux", plotter=plotter) is plotter
    assert len(_meshes(plotter)) == 2


def test_plot_show_grid_adds_the_axes_grid(bar_simu):
    plotter = viz.pyvista.plot(bar_simu.mesh, show_grid=True)

    assert plotter.renderer.cube_axes_actor is not None


def test_plot_refuses_line_width(bar_simu):
    with pytest.raises(ValueError, match="linewidth"):
        viz.pyvista.plot(bar_simu.mesh, line_width=2)


def test_plot_refuses_every_pyvista_spelling_of_its_options(subtests, bar_simu):
    options = inspect.signature(viz.pyvista.plot).parameters
    for option, spellings in viz.pyvista._KWARGS_ALIASES.items():
        assert option in options
        for spelling in spellings:
            with subtests.test(spelling=spelling):
                with pytest.raises(
                    ValueError, match=f"'{spelling}' is set through '{option}'"
                ):
                    viz.pyvista.plot(bar_simu.mesh, **{spelling: 1})


def test_plot_refuses_the_options_spelled_as_before_the_rename(subtests, bar_simu):
    for name in ("plotMesh", "nColors", "showGrid", "deformFactor", "nodeValues"):
        with subtests.test(name=name):
            with pytest.raises((AttributeError, TypeError, ValueError)):
                viz.pyvista.plot(bar_simu.mesh, **{name: 1})


def test_plot_forwards_other_kwargs_to_add_mesh(bar_simu):
    plotter = viz.pyvista.plot(bar_simu.mesh, ambient=0.25)

    (grid,) = _meshes(plotter)
    assert _actor(plotter, grid).prop.ambient == 0.25


def test_plot_bounds_of_four_values_fix_a_parallel_2d_view(bar_simu):
    plotter = viz.pyvista.plot(bar_simu.mesh, bounds=(0, 1, 0, 0.5))

    assert plotter.camera.parallel_projection
    assert np.allclose(plotter.camera.focal_point, (0.5, 0.25, 0))


# ----------------------------------------------
# plot_mesh
# ----------------------------------------------
def test_plot_mesh_draws_one_cell_per_element(subtests, mesh_of):
    for elem_type in (ElemType.TRI3, ElemType.HEXA8):
        with subtests.test(elem_type=elem_type):
            mesh = mesh_of(elem_type)

            plotter = viz.pyvista.plot_mesh(mesh)

            (grid,) = _meshes(plotter, pv.UnstructuredGrid)
            assert grid.n_cells == mesh.num_elements
            assert _actor(plotter, grid).prop.color == pv.Color("cyan")


def test_plot_mesh_draws_the_deformed_mesh(bar_simu):
    ux = bar_simu.get_result("ux")

    plotter = viz.pyvista.plot_mesh(bar_simu, deform_factor=10)

    (grid,) = _meshes(plotter, pv.UnstructuredGrid)
    (edges,) = _meshes(plotter, pv.PolyData)
    assert np.isclose(grid.bounds[1], L + 10 * ux.max())
    assert np.isclose(edges.bounds[1], grid.bounds[1])


def test_plot_mesh_view_covers_every_mesh_drawn():
    mesh_big, mesh_small = far_meshes()

    plotter = viz.pyvista.plot_mesh(mesh_big)
    viz.pyvista.plot_mesh(mesh_small, plotter=plotter)

    focal = np.asarray(plotter.camera.focal_point)
    assert np.allclose(focal[:2], 10.5, atol=0.5)


# ----------------------------------------------
# plot_nodes
# ----------------------------------------------
def test_plot_nodes_marks_the_given_nodes(bar_simu):
    mesh = bar_simu.mesh
    nodes = mesh.get_nodes_where(lambda x, y, z: x == 0)

    plotter = viz.pyvista.plot_nodes(mesh, nodes, color="blue")

    points = _meshes(plotter, pv.PolyData)[-1]
    assert np.allclose(points.points, mesh.coord[nodes])
    assert _actor(plotter, points).prop.color == pv.Color("blue")


def test_plot_nodes_marks_every_node_by_default(bar_simu):
    mesh = bar_simu.mesh

    plotter = viz.pyvista.plot_nodes(mesh, title="nodes")

    points = _meshes(plotter, pv.PolyData)[-1]
    assert np.allclose(points.points, mesh.coord)
    assert _has_title(plotter)


def test_plot_nodes_marks_points_given_by_their_coordinates(bar_simu):
    points = np.array([[0.5, 0.5, 0.0], [1.0, 0.25, 0.0]])

    plotter = viz.pyvista.plot_nodes(bar_simu.mesh, points)

    assert np.allclose(_meshes(plotter, pv.PolyData)[-1].points, points)


def test_plot_nodes_show_id_labels_each_node(bar_simu):
    nodes = np.array([0, 3, 5])

    plotter = viz.pyvista.plot_nodes(bar_simu.mesh, nodes, show_id=True)

    labelled = [m for m in plotter.meshes if "myLabels" in m.array_names]
    assert list(labelled[0]["myLabels"]) == ["0", "3", "5"]


def test_plot_nodes_returns_none_for_unusable_nodes(subtests, bar_simu):
    unusable = {
        "empty": [],
        "too many": np.arange(1000),
        "not 3D points": np.zeros((2, 2)),
    }
    for case, nodes in unusable.items():
        with subtests.test(case=case):
            assert viz.pyvista.plot_nodes(bar_simu.mesh, nodes) is None


# ----------------------------------------------
# plot_elements
# ----------------------------------------------
def test_plot_elements_draws_the_elements_made_of_the_nodes(bar_simu):
    mesh = bar_simu.mesh
    nodes = mesh.get_nodes_where(lambda x, y, z: x < L / 4)

    plotter = viz.pyvista.plot_elements(mesh, nodes, show_id=True, title="first column")

    (grid,) = _meshes(plotter, pv.UnstructuredGrid)
    # one column of the 6 × 3 grid
    assert grid.n_cells == 3
    labelled = [m for m in plotter.meshes if "myLabels" in m.array_names]
    assert len(labelled[0]["myLabels"]) == 3


def test_plot_elements_dim_elem_1_draws_the_edges(bar_simu):
    mesh = bar_simu.mesh

    plotter = viz.pyvista.plot_elements(mesh, dim_elem=1)

    (grid,) = _meshes(plotter, pv.UnstructuredGrid)
    assert grid.n_cells == mesh.get_list_group_elem(1)[0].num_elements


def test_plot_elements_draws_nothing_when_no_element_is_made_of_the_nodes(bar_simu):
    mesh = bar_simu.mesh
    nodes_right = mesh.get_nodes_where(lambda x, y, z: x == L)

    plotter = viz.pyvista.plot_elements(mesh, nodes_right)

    assert _meshes(plotter) == []


# ----------------------------------------------
# plot_arrows
# ----------------------------------------------
def test_plot_arrows_draws_each_vector_from_its_node(bar_simu):
    mesh = bar_simu.mesh
    nodes_right = mesh.get_nodes_where(lambda x, y, z: x == L)
    vectors = np.tile([1.0, 0, 0], (nodes_right.size, 1))

    plotter = viz.pyvista.plot_arrows(mesh, nodes_right, vectors, magnitude_coef=0.2)

    (arrows,) = _meshes(plotter)
    magnitude = mesh._get_realistic_vector_magnitude(0.2)
    assert np.isclose(arrows.bounds[0], L)
    assert np.isclose(arrows.bounds[1], L + magnitude)


def test_plot_arrows_needs_one_vector_per_node(bar_simu):
    with pytest.raises(AssertionError):
        viz.pyvista.plot_arrows(bar_simu.mesh, [0, 1], np.ones((3, 3)))


# ----------------------------------------------
# plot_boundary_conditions
# ----------------------------------------------
def test_plot_boundary_conditions_starts_an_outward_load_arrow_on_its_nodes(bar_simu):
    plotter = viz.pyvista.plot_boundary_conditions(bar_simu, title="bar")

    *_, clamp, load = _meshes(plotter, pv.PolyData)
    nodes_left = bar_simu.mesh.get_nodes_where(lambda x, y, z: x == 0)
    assert np.allclose(
        np.sort(clamp.points[:, 1]), np.sort(bar_simu.mesh.coord[nodes_left, 1])
    )
    assert np.isclose(load.bounds[0], L)
    assert load.bounds[1] > L
    assert _n_legend(plotter) == 2


def test_plot_boundary_conditions_draws_one_arrow_for_a_load_on_every_node(bar_simu):
    mesh = bar_simu.mesh
    bar_simu.reset_bc()
    bar_simu.add_volume_load(mesh.nodes, [1], ["y"])

    plotter = viz.pyvista.plot_boundary_conditions(bar_simu, plot_legend=False)

    arrow = _meshes(plotter, pv.PolyData)[-1]
    assert np.isclose(arrow.bounds[3], H / 2)
    assert np.isclose(arrow.center[0], L / 2)
    assert _n_legend(plotter) == 0


def test_plot_boundary_conditions_marks_a_temperature_with_points(bar_simu):
    mesh = bar_simu.mesh
    simu = simulations.Thermal(mesh, models.Thermal(1.0))
    nodes_left = mesh.get_nodes_where(lambda x, y, z: x == 0)
    simu.add_dirichlet(nodes_left, [1.0], ["t"])

    plotter = viz.pyvista.plot_boundary_conditions(simu)

    points = _meshes(plotter, pv.PolyData)[-1]
    assert np.allclose(points.points[:, 0], 0)
    assert points.n_points == nodes_left.size


def test_plot_boundary_conditions_draws_a_moment_as_a_rotation_arrow(frame_simu):
    plotter = viz.pyvista.plot_boundary_conditions(frame_simu)

    # rz → along z, starting at the tip (L, L)
    (moment,) = [m for m in _meshes(plotter, pv.PolyData) if m.bounds[5] > 0]
    assert np.isclose(moment.bounds[4], 0, atol=1e-9)
    assert np.allclose(moment.center[:2], (L, L), atol=0.1)
    assert _legend_labels(plotter) == {
        "Dirichlet  [x, y, rz]",
        "Neumann  [rz]",
        "Connection Hinged [x, y]",
    }


def test_plot_boundary_conditions_needs_a_simulation(bar_simu):
    assert viz.pyvista.plot_boundary_conditions(bar_simu.mesh) is None


# ----------------------------------------------
# plot_tags
# ----------------------------------------------
def test_plot_tags_draws_and_labels_each_tag(subtests, mesh_of):
    for elem_type in (ElemType.QUAD4, ElemType.HEXA8):
        with subtests.test(elem_type=elem_type):
            mesh = mesh_of(elem_type)

            plotter = viz.pyvista.plot_tags(
                mesh, title="tags", show_grid=True, dim_elems=list(range(mesh.dim + 1))
            )

            assert len(_meshes(plotter, pv.UnstructuredGrid)) == 1 + len(
                element_tags(mesh)
            )


def test_plot_tags_use_color_cycler_colors_each_tag_from_tab10(make_mesh_2d):
    mesh = make_mesh_2d(elem_type=ElemType.QUAD4)

    plotter = viz.pyvista.plot_tags(mesh, use_color_cycler=True, show_id=False)

    tagged = _meshes(plotter, pv.UnstructuredGrid)[1:]
    colors = {_actor(plotter, grid).prop.color.hex_rgb for grid in tagged}
    assert colors - {"#000000"} <= set(viz.pyvista.tab10_colors)
    assert _n_legend(plotter) == 0


def test_plot_tags_returns_none_withoutelement_tags(bar_simu):
    assert viz.pyvista.plot_tags(untagged(bar_simu.mesh)) is None


# ----------------------------------------------
# plot_geoms
# ----------------------------------------------
def test_plot_geoms_draws_each_geom_with_its_own_color_and_name():
    line = Line((0, 0), (1, 0))
    circle = Circle((0, 0), 1)
    domain = Domain((0, 0), (1, 1, 1))

    plotter = viz.pyvista.plot_geoms([line, circle], domain, title="geoms")

    meshes = _meshes(plotter)
    assert len(meshes) == 4  # the circle is two arcs
    colors = {_actor(plotter, m).prop.color.hex_rgb for m in meshes}
    assert len(colors) == 3
    assert _n_legend(plotter) == 3


def test_plot_geoms_color_and_label_apply_to_every_geom():
    arc = CircleArc((1, 0), (-1, 0), center=(0, 0))
    corners = Points([(0, 0), (1, 0), Point(1, 1, r=0.2)])

    plotter = viz.pyvista.plot_geoms(
        arc, corners, color="red", label="geom", plot_legend=False
    )

    colors = {_actor(plotter, m).prop.color for m in _meshes(plotter)}
    assert colors == {pv.Color("red")}


def test_plot_geoms_draws_a_point_and_a_contour():
    point = Point(1, 1)
    contour = Points([(0, 0), (1, 0), (0, 1)]).get_contour()

    plotter = viz.pyvista.plot_geoms(point, contour)

    assert len(_meshes(plotter)) == 1 + 3


# ----------------------------------------------
# create_movie_simu / create_movie_func
# ----------------------------------------------
def test_movie_simu_writes_one_frame_per_iteration_up_to_n(bar_simu, tmp_path):
    viz.pyvista.create_movie_simu(
        bar_simu, "ux", str(tmp_path), "ux.gif", num_samples=2, plot_mesh=True
    )

    with Image.open(tmp_path / "ux.gif") as gif:
        assert gif.n_frames == 2


def test_movie_simu_needs_a_simulation(bar_simu, tmp_path):
    viz.pyvista.create_movie_simu(bar_simu.mesh, "ux", str(tmp_path))

    assert list(tmp_path.iterdir()) == []


def test_movie_simu_needs_the_gathered_simulation(bar_simu, monkeypatch, tmp_path):
    """Rank 0 alone reading a partitioned simulation's results would hang on their collectives."""
    monkeypatch.setattr(type(bar_simu), "is_gathered", property(lambda self: False))

    with pytest.raises(ValueError, match="_gather"):
        viz.pyvista.create_movie_simu(bar_simu, "Svm", str(tmp_path))


def test_movie_func_calls_func_once_per_frame(tmp_path):
    calls = []

    def func(plotter, i):
        calls.append(i)
        plotter.add_mesh(pv.Sphere(center=(i, 0, 0)))

    viz.pyvista.create_movie_func(func, 3, str(tmp_path), "f.gif", fps=5)

    assert calls == [0, 1, 2]
    with Image.open(tmp_path / "f.gif") as gif:
        assert gif.n_frames == 3


def test_movie_func_keeps_the_view_of_the_first_frame(tmp_path):
    positions = []

    def func(plotter, i):
        sphere = pv.Sphere(center=(10 * i, 0, 0))
        viz.pyvista.plot(sphere, plotter=plotter)
        positions.append(plotter.camera_position)

    viz.pyvista.create_movie_func(func, 3, str(tmp_path), "f.gif")

    assert positions[1] == positions[0] and positions[2] == positions[0]


def test_movie_func_writes_an_mp4(tmp_path):
    imageio = pytest.importorskip("imageio", reason="needs imageio-ffmpeg")
    pytest.importorskip("imageio_ffmpeg")

    viz.pyvista.create_movie_func(
        lambda plotter, i: plotter.add_mesh(pv.Sphere()), 2, str(tmp_path), "f.mp4"
    )

    with imageio.get_reader(tmp_path / "f.mp4") as video:
        assert video.count_frames() == 2


# ----------------------------------------------
# _get_plotter
# ----------------------------------------------
def test_plotter_honours_off_screen(monkeypatch):
    monkeypatch.setattr(pv, "OFF_SCREEN", False)

    plotter = viz.pyvista._get_plotter(off_screen=True)

    assert plotter.off_screen
    plotter.close()


def test_plotter_opens_the_given_subplots():
    plotter = viz.pyvista._get_plotter(shape=(1, 2), add_axes=False, link_views=False)

    assert len(plotter.renderers) == 2
    plotter.close()


# ----------------------------------------------
# _annotate
# ----------------------------------------------
def test_annotate_adds_the_title_and_grid(bar_simu):
    plotter = viz.pyvista.plot(bar_simu.mesh)

    viz.pyvista._annotate(plotter, 2, "title", True)

    assert _has_title(plotter)
    assert plotter.renderer.cube_axes_actor is not None


# ----------------------------------------------
# _set_camera_position
# ----------------------------------------------
def test_set_camera_position_looks_at_a_2d_scene_from_z(bar_simu):
    plotter = viz.pyvista.plot(bar_simu.mesh)

    viz.pyvista._set_camera_position(plotter, 2)

    position, focal, _ = plotter.camera_position
    assert np.allclose(np.subtract(position, focal)[:2], 0)


def test_set_camera_position_tilts_a_3d_scene(bar_simu_3d):
    plotter = viz.pyvista.plot(bar_simu_3d.mesh)

    viz.pyvista._set_camera_position(plotter, 3, elevation=30, azimuth=0)

    assert plotter.camera.elevation == 30


def test_set_camera_position_bounds_frame_the_camera(bar_simu):
    plotter = viz.pyvista.plot(bar_simu.mesh)

    viz.pyvista._set_camera_position(plotter, 2, bounds=(0, 1, 0, 1, 0, 0))

    assert plotter.camera.parallel_projection
    assert np.allclose(plotter.camera.focal_point, (0.5, 0.5, 0))


# ----------------------------------------------
# _create_pv_mesh
# ----------------------------------------------
def test_pv_mesh_holds_the_result_on_nodes_or_elements(bar_simu):
    nodal = viz.pyvista._create_pv_mesh(bar_simu, "ux")
    per_element = viz.pyvista._create_pv_mesh(bar_simu, "Svm", at_nodes=False)

    assert np.allclose(nodal.point_data["ux"], bar_simu.get_result("ux"))
    assert np.allclose(
        per_element.cell_data["Svm"], bar_simu.get_result("Svm", at_nodes=False)
    )


def test_pv_mesh_names_an_array_result_array(bar_simu):
    values = np.arange(bar_simu.mesh.num_nodes, dtype=float)

    grid = viz.pyvista._create_pv_mesh(bar_simu.mesh, values)

    assert grid.active_scalars_name == "array"
    assert np.allclose(grid["array"], values)


def test_pv_mesh_clip_axis_keeps_the_half_behind_the_center(bar_simu):
    grid = viz.pyvista._create_pv_mesh(bar_simu.mesh, clip_axis="x")

    assert np.isclose(grid.bounds[1], L / 2)


# ----------------------------------------------
# _create_pv_edges
# ----------------------------------------------
def test_pv_edges_outlines_each_element_through_its_mid_side_nodes():
    domain = Domain((0, 0), (2, 1), 1)
    mesh = domain.create_mesh_2d([], ElemType.QUAD9, is_organised=True)

    edges = viz.pyvista._create_pv_edges(mesh, mesh.coord)

    # closed loops: [count, nodes..., first node]
    loops = edges.lines.reshape(mesh.num_elements, -1)
    assert np.all(loops[:, 0] == loops.shape[1] - 1)
    assert np.array_equal(loops[:, 1], loops[:, -1])
    for loop, connect in zip(loops, mesh.connect):
        assert set(loop[1:]) == set(connect[:8])


def test_pv_edges_keeps_the_boundary_faces_of_a_volume(subtests):
    domain = Domain((0, 0), (2, 1), 1)
    hexas = domain.create_mesh_extrusion(
        [], (0, 0, 1), [1], ElemType.HEXA8, is_organised=True
    )
    for name, mesh, num_faces in (
        ("HEXA8", hexas, 2 * 6 - 2),
        ("PRISM6+TETRA4, padded differently", _tetra_on_prism(), 5 + 4 - 2),
    ):
        with subtests.test(name):
            assert viz.pyvista._create_pv_edges(mesh, mesh.coord).n_lines == num_faces


def test_pv_edges_of_a_line_mesh_is_none(mesh_of):
    mesh = mesh_of(ElemType.SEG2)

    assert viz.pyvista._create_pv_edges(mesh, mesh.coord) is None


# ----------------------------------------------
# _create_pv_geom
# ----------------------------------------------
def test_pv_geom_turns_each_geom_into_pyvista_data(subtests):
    line = Line((0, 0), (1, 0))
    arc = CircleArc((1, 0), (-1, 0), center=(0, 0))
    point = Point(1, 1)
    domain = Domain((0, 0), (1, 1, 1))
    circle = Circle((0, 0), 1)
    corners = Points([(0, 0), (1, 0), (0, 1)])
    contour = corners.get_contour()
    cases = [
        (line, 1),
        (arc, 1),
        (point, 1),
        (domain, 1),
        (circle, 2),
        (corners, 2),  # open, as in Matplotlib
        (contour, 3),
    ]
    for geom, num_data in cases:
        with subtests.test(geom=type(geom).__name__):
            data = viz.pyvista._create_pv_geom(geom)

            data = data if isinstance(data, list) else [data]
            assert len(data) == num_data
            assert all(isinstance(d, pv.DataSet) for d in data)


def test_pv_geom_returns_none_for_an_unknown_object():
    assert viz.pyvista._create_pv_geom("circle") is None
