# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Helpers shared by the viewers."""

import numpy as np
import pytest

from types import SimpleNamespace

from easyfea import models, simulations
from easyfea.fem import ElemType
from easyfea.fem._group_elem import GroupElemFactory
from easyfea.geoms import Point
from easyfea.viz import _utils

from tests._builders import grid_mesh


def test_movie_fps_defaults_to_10_for_a_gif_and_24_otherwise(subtests):
    for filename, fps in [("a.gif", 10), ("a.mp4", 24)]:
        with subtests.test(filename=filename):
            assert _utils._get_movie_fps(filename, None) == fps
    assert _utils._get_movie_fps("a.gif", 5) == 5


def test_flatten_geoms_unpacks_lists():
    a, b, c = Point(0, 0), Point(1, 0), Point(2, 0)
    assert _utils._flatten_geoms((a, [b, c])) == [a, b, c]


def test_check_kwargs_rejects_a_backend_spelling():
    _utils._check_kwargs({"x": 1}, {"color": ("c",)})
    with pytest.raises(ValueError, match="'c' is set through 'color'"):
        _utils._check_kwargs({"c": 1}, {"color": ("c",)})


def test_union_bounds_holds_both_boxes():
    coord = np.array([[0.0, 0, 0], [1, 2, 3]])
    box = _utils._merge_bounds(None, coord)
    assert box.tolist() == [[0, 0, 0], [1, 2, 3]]
    assert _utils._merge_bounds(box, np.array([[-1.0, 1, 1]])).tolist() == [
        [-1, 0, 0],
        [1, 2, 3],
    ]


def test_view_box_pads_a_2d_box_with_z_zero():
    assert _utils._get_view_box((0, 1, 2, 3)).tolist() == [[0, 1], [2, 3], [0, 0]]
    assert _utils._get_view_box((0, 1, 2, 3, 4, 5)).shape == (3, 2)
    with pytest.raises(ValueError):
        _utils._get_view_box((0, 1, 2))


def test_quadrature_points_averaged_means_an_ne_nq_array():
    mesh = grid_mesh(ElemType.QUAD4)
    result = np.arange(mesh.num_elements * 4.0).reshape(-1, 4)
    assert np.allclose(_utils._average_quadrature_points(mesh, result), result.mean(1))


def test_quadrature_points_averaged_keeps_other_results():
    mesh = grid_mesh(ElemType.QUAD4)
    assert _utils._average_quadrature_points(mesh, "ux") == "ux"
    assert _utils._average_quadrature_points(mesh, None) is None


def test_quadrature_points_averaged_flattens_a_dict_by_group():
    mesh = grid_mesh(ElemType.QUAD4)
    group_elem = mesh.group_elem
    out = _utils._average_quadrature_points(mesh, {group_elem: 2.0})
    assert out.shape == (mesh.num_elements,) and np.all(out == 2.0)
    with pytest.raises(KeyError):
        _utils._average_quadrature_points(mesh, {})


@pytest.fixture(scope="module")
def grid():
    """`grid_mesh`, once per module: mutate only a `grid.copy()`."""
    return grid_mesh()


@pytest.fixture
def grid_simu(grid):
    """The 4 × 3 grid, its right side held at (0.2, 0.1) and pulled by a surface load along x."""
    simu = simulations.Elastic(grid.copy(), models.elastic.Isotropic(2))
    right = simu.mesh.get_nodes_where(lambda x, y, z: x == 4)
    simu.add_dirichlet(right, [0.2, 0.1], ["x", "y"])
    simu.add_surface_load(right, [3.0], ["x"])
    return simu, right


def test_get_bc_vectors_scales_the_translation_by_its_largest_norm(grid_simu):
    simu, right = grid_simu

    vector, rotation = _utils._get_bc_vectors(simu, simu.list_bc_dirichlet[0], right)

    assert vector.shape == rotation.shape == (right.size, 3)
    assert np.allclose(
        vector, np.tile([0.2, 0.1, 0.0], (right.size, 1)) / np.hypot(0.2, 0.1)
    )
    assert np.linalg.norm(vector, axis=1).max() == pytest.approx(1.0)
    assert not rotation.any()


def test_get_bc_vectors_sums_a_distributed_load_per_dof(grid_simu):
    """A surface load spreads as nodal forces, the corner nodes holding half: the arrows follow."""
    simu, right = grid_simu
    nodes_y = simu.mesh.coord[right, 1]

    vector, _ = _utils._get_bc_vectors(simu, simu.list_bc_neumann[0], right)

    corner = (nodes_y == 0) | (nodes_y == 3)
    assert np.allclose(vector[corner, 0], 0.5) and np.allclose(vector[~corner, 0], 1.0)
    assert not vector[:, 1:].any()


def test_get_bc_vectors_leaves_a_null_condition_null(grid):
    simu = simulations.Elastic(grid.copy(), models.elastic.Isotropic(2))
    right = simu.mesh.get_nodes_where(lambda x, y, z: x == 4)
    simu.add_dirichlet(right, [0.0], ["y"])

    vector, rotation = _utils._get_bc_vectors(simu, simu.list_bc_dirichlet[0], right)

    assert not vector.any() and not rotation.any()


def test_get_outward_face_normals_point_away_from_the_element_holding_them(grid):
    mesh = grid
    sides = mesh.dict_group_elem[ElemType.SEG2]

    normals = _utils._get_outward_face_normals(sides, [mesh.group_elem], mesh.coord)

    assert normals.shape == (sides.num_elements, 3)
    center = mesh.coord[sides.connect].mean(1)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)
    for tag, expected in (
        ("L0", (0, -1)),
        ("L1", (1, 0)),
        ("L2", (0, 1)),
        ("L3", (-1, 0)),
    ):
        elements = sides.get_elements_tag(tag)
        assert np.allclose(normals[elements][:, :2], expected), tag
    assert np.all(np.sum(normals * (center - mesh.coord.mean(0)), axis=1) > -1.5)


def test_get_outward_face_normals_are_zero_on_a_face_two_elements_hold(grid):
    nodes = grid.get_nodes_where(lambda x, y, z: x == 2)
    nodes = nodes[np.argsort(grid.coord[nodes, 1])]
    inner = np.array([nodes[1:3]])
    faces = GroupElemFactory.create(ElemType.SEG2, inner, grid.coord)

    normals = _utils._get_outward_face_normals(faces, [grid.group_elem], grid.coord)

    assert normals.shape == (1, 3) and not normals.any()


def test_get_tag_name_positions_of_a_surface_is_the_element_furthest_from_the_sides(
    grid,
):
    positions = _utils._get_tag_name_positions(grid, grid.group_elem, grid.coord)

    assert list(positions) == ["S0"]
    centers = grid.coord[grid.group_elem.connect].mean(1)
    assert any(np.allclose(positions["S0"], c) for c in centers)
    boundary = grid.coord[
        grid.get_nodes_where(lambda x, y, z: (x == 0) | (x == 4) | (y == 0) | (y == 3))
    ]
    distance = lambda point: np.linalg.norm(boundary - point, axis=1).min()
    assert distance(positions["S0"]) == pytest.approx(max(distance(c) for c in centers))


def test_get_tag_name_positions_of_a_line_is_the_spot_nearest_its_mean(grid):
    lines = grid.dict_group_elem[ElemType.SEG2]

    positions = _utils._get_tag_name_positions(grid, lines, grid.coord)

    assert list(positions) == ["L0", "L1", "L2", "L3"]
    assert np.allclose(positions["L0"], (2, 0, 0))
    assert np.allclose(positions["L1"], (4, 1.5, 0))
    assert np.allclose(positions["L2"], (2, 3, 0))
    assert np.allclose(positions["L3"], (0, 1.5, 0))


def test_get_tags_to_draw_takes_the_two_highest_dimensions_by_default(grid):
    tags = _utils._get_tags_to_draw(grid, grid.coord, 0.8, False, None)

    assert [tag.name for tag in tags] == ["L0", "L1", "L2", "L3", "S0"]
    lines, surface = tags[:4], tags[4]
    assert all(tag.color == tag.name_color == "black" for tag in lines)
    assert all(tag.name_position is not None for tag in tags)
    assert surface.color == "#d9d9d3" and surface.opacity == 0.8
    assert surface.elements.size == grid.num_elements
    assert np.array_equal(surface.nodes, np.unique(grid.group_elem.connect))


def test_get_tags_to_draw_keeps_lines_without_their_names_when_not_asked_for(grid):
    tags = _utils._get_tags_to_draw(grid, grid.coord, 1.0, False, [2])

    names = {tag.name: tag.name_position for tag in tags}
    assert set(names) == {"L0", "L1", "L2", "L3", "S0"}  # no point: dimension 0
    assert all(names[line] is None for line in ("L0", "L1", "L2", "L3"))
    assert names["S0"] is not None


def test_get_tags_to_draw_cycles_colors_and_fades_the_surfaces(grid):
    tags = _utils._get_tags_to_draw(grid, grid.coord, 1.0, True, [2])

    surface = tags[-1]
    assert surface.color == surface.name_color == "#1f77b4"
    assert surface.opacity == pytest.approx(0.3)


def test_get_arrow_tails_end_an_inward_arrow_on_the_point_and_start_an_outward_one_there(
    grid_simu,
):
    simu, right = grid_simu
    points = simu.mesh.coord[right, :2]
    pulling_out = np.tile([1.0, 0.0], (right.size, 1))

    out = _utils._get_arrow_tails(
        simu, simu.list_bc_neumann[0], right, points, pulling_out
    )
    into = _utils._get_arrow_tails(
        simu, simu.list_bc_neumann[0], right, points, -pulling_out
    )

    assert np.allclose(out, points)  # on the surface, pointing out
    assert np.allclose(into, points + pulling_out)  # ends on the surface


def test_get_arrow_tails_of_a_line_mesh_always_end_on_the_points():
    simu = SimpleNamespace(mesh=SimpleNamespace(dim=1))
    points = np.array([[1.0, 0, 0], [2, 0, 0]])
    arrows = np.array([[1.0, 0, 0], [-1, 0, 0]])

    tails = _utils._get_arrow_tails(simu, None, np.array([0, 1]), points, arrows)

    assert np.allclose(tails, points - arrows)
