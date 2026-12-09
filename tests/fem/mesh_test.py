# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pickle

import pytest
import numpy as np
from scipy.spatial import cKDTree

from easyfea import paths, Mesher, models, simulations
from easyfea.fem import (
    ElemType,
    MatrixType,
    Mesh,
    GroupElemFactory,
    load_mesh,
    assemble_projector,
    optimize_mesh,
)
from easyfea.geoms import Points, Circle, Domain, Line, rotate
from easyfea.utilities import _IObserver, Observable
from easyfea.utilities import mpi
from tests._owned import owned_elements, owned_nodes, held_nodes

from tests._builders import grid_mesh, quads_beside_tris, slab_mesh
from tests._numerics import rel_error
from tests.simulations import _ranks

L = 2
H = 1


@pytest.fixture
def boxes(make_mesh_2d, make_mesh_3d) -> list[Mesh]:
    """An organised L × H rectangle of TRI3 and L × H × 1 box of TETRA4."""
    return [
        make_mesh_2d(elem_type=ElemType.TRI3, is_organised=True),
        make_mesh_3d(elem_type=ElemType.TETRA4, is_organised=True),
    ]


@pytest.fixture(scope="module")
def mixed(unit_square) -> Mesh:
    """A QUAD4 unit square beside a TRI3 one: two groups of dimension 2."""
    left = unit_square(1 / 2)
    right = unit_square(1 / 2, ElemType.TRI3, x0=1)
    return Mesh.merge([left, right])


# ----------------------------------------------------------------------------
# construction and properties
# ----------------------------------------------------------------------------


def test_mesh_needs_groups_sharing_their_coordinates(grid: Mesh):
    other = GroupElemFactory.create(ElemType.SEG2, np.array([[0, 1]]), np.zeros((2, 3)))

    with pytest.raises(AssertionError):
        Mesh({})
    with pytest.raises(AssertionError):
        Mesh({ElemType.QUAD4: grid.group_elem, ElemType.SEG2: other})


def test_mesh__reset_matrix_drops_every_cached_matrix(grid: Mesh):
    mesh = grid.copy()
    jacobian = mesh.group_elem.get_jacobian(MatrixType.RIGI)

    mesh._reset_matrix()

    assert mesh.group_elem.get_jacobian(MatrixType.RIGI) is not jacobian


def test_mesh_get_list_group_elem_filters_by_dimension(grid: Mesh):
    assert [group_elem.elem_type for group_elem in grid.get_list_group_elem()] == [
        ElemType.QUAD4
    ]
    assert [group_elem.elem_type for group_elem in grid.get_list_group_elem(1)] == [
        ElemType.SEG2
    ]
    assert [group_elem.elem_type for group_elem in grid.get_list_group_elem(0)] == [
        ElemType.POINT
    ]
    assert grid.get_list_group_elem(3) == []


def test_mesh_dict_group_elem_holds_every_dimension(grid: Mesh):
    assert set(grid.dict_group_elem) == {ElemType.POINT, ElemType.SEG2, ElemType.QUAD4}


def test_mesh_group_elem_is_the_main_group_or_ambiguous(grid: Mesh, mixed: Mesh):
    assert grid.group_elem.elem_type is ElemType.QUAD4
    with pytest.raises(Exception, match="several groups|ragged"):
        mixed.group_elem


def test_mesh_elem_type_is_the_main_type(grid: Mesh):
    assert grid.elem_type is ElemType.QUAD4


def test_mesh_ne_counts_every_main_group(grid: Mesh, mixed: Mesh):
    assert grid.num_elements == 12
    assert (
        mixed.num_elements
        == sum(group_elem.num_elements for group_elem in mixed.get_list_group_elem())
        == 4 + 8
    )


def test_mesh_nn_counts_the_coordinates(grid: Mesh):
    assert grid.num_nodes == 20


def test_mesh_dim_is_the_largest_element_dimension(grid: Mesh):
    assert grid.dim == 2 and slab_mesh().dim == 3


def test_mesh_in_dim_follows_the_embedding(grid: Mesh):
    tilted = grid.copy()
    tilted.rotate(30, direction=(1, 0, 0))

    assert grid.in_dim == 2
    assert tilted.in_dim == 3


def test_mesh__get_realistic_vector_magnitude_scales_the_mesh_radius(grid: Mesh):
    radius = np.linalg.norm([2, 1.5])

    assert rel_error(grid._get_realistic_vector_magnitude(0.1), 0.1 * radius) < 1e-12


def test_mesh_copy_is_independent(grid: Mesh):
    copied = grid.copy()

    copied.translate(1)

    assert copied.coord[:, 0].min() == 1 and grid.coord[:, 0].min() == 0


def _same_measures(mesh: Mesh, other: Mesh) -> None:
    assert (mesh.dim, mesh.num_nodes, mesh.num_elements) == (
        other.dim,
        other.num_nodes,
        other.num_elements,
    )
    for name in ["length", "area", "volume"]:
        value = getattr(mesh, name)
        if value is None:
            assert getattr(other, name) is None
        else:
            assert rel_error(getattr(other, name), value) < 1e-12


def test_mesh_translate_moves_the_center_and_keeps_the_measures(
    boxes: list[Mesh], subtests
):
    shift = np.array([0.3, -1.2, 2.5])
    for mesh in boxes:
        with subtests.test(elem_type=str(mesh.elem_type)):
            moved = mesh.copy()

            moved.translate(*shift)

            assert rel_error(moved.center, mesh.center + shift) < 1e-12
            _same_measures(mesh, moved)


def test_mesh_rotate_turns_the_center_and_keeps_the_measures(
    boxes: list[Mesh], subtests
):
    pivot = (0.5, -1, 2)
    for mesh in boxes:
        for name, axis in [("z", (0, 0, 1)), ("oblique", (1, 3, -1))]:
            with subtests.test(elem_type=str(mesh.elem_type), axis=name):
                moved = mesh.copy()

                moved.rotate(37, pivot, axis)

                expected = rotate(mesh.center, 37, pivot, axis)[0]
                assert rel_error(moved.center, expected) < 1e-12
                _same_measures(mesh, moved)


def test_mesh_symmetry_mirrors_the_center_and_keeps_the_measures(
    boxes: list[Mesh], subtests
):
    for mesh in boxes:
        with subtests.test(elem_type=str(mesh.elem_type)):
            mirrored = mesh.copy()

            mirrored.mirror((1, 0, 0), (1, 0, 0))

            expected = mesh.center * [-1, 1, 1] + [2, 0, 0]
            assert rel_error(mirrored.center, expected) < 1e-12
            _same_measures(mesh, mirrored)


def test_mesh_nodes_are_those_of_the_main_groups(grid: Mesh, mixed: Mesh):
    assert np.array_equal(grid.nodes, np.arange(grid.num_nodes))
    assert np.array_equal(mixed.nodes, np.arange(mixed.num_nodes))


def test_mesh__get_mpi_owned_nodes_in_serial_are_all_the_nodes(grid: Mesh, mixed: Mesh):
    assert np.array_equal(owned_nodes(grid._get_function_space()), grid.nodes)
    assert np.array_equal(owned_nodes(mixed._get_function_space()), mixed.nodes)


class _Recorder(_IObserver):
    def __init__(self):
        self.events: list[str] = []

    def _update(self, observable: Observable, event: str) -> None:
        self.events.append(event)


def test_mesh_coord_setter_moves_every_group_and_notifies(grid: Mesh):
    mesh = grid.copy()
    recorder = _Recorder()
    mesh._add_observer(recorder)
    coord = mesh.coord
    coord[:, 0] *= 2

    mesh.coord = coord

    assert np.array_equal(mesh.coord, coord)
    assert rel_error(mesh.area, 2 * grid.area) < 1e-12
    assert np.array_equal(mesh.get_list_group_elem(0)[0].coord[:, 0].max(), 8)
    assert recorder.events == ["The mesh has been modified"]


def test_mesh_connect_is_the_main_connectivity(grid: Mesh):
    assert np.array_equal(grid.connect, grid.group_elem.connect)


def test_mesh__gather_in_serial_is_the_mesh(grid: Mesh):
    assert grid._gather() is grid


def test_mesh_verbosity_prints_the_mesh(capsys, grid: Mesh):
    mesh = Mesh(grid.dict_group_elem, verbosity=True)

    assert mesh.verbosity and not grid.verbosity
    assert "elem_type: QUAD4" in capsys.readouterr().out


def test_mesh_get_connectivity_stacks_the_main_groups(grid: Mesh, mixed: Mesh):
    assert grid.get_connectivity_matrix().shape == (grid.num_nodes, grid.num_elements)
    connect_n_e = mixed.get_connectivity_matrix()
    assert connect_n_e.shape == (mixed.num_nodes, mixed.num_elements)
    npe = np.concatenate(
        [
            [group_elem.num_nodes_per_element] * group_elem.num_elements
            for group_elem in mixed.get_list_group_elem()
        ]
    )
    assert np.array_equal(np.ravel(connect_n_e.sum(0)), npe)


def test_mesh_get_assembly_is_the_main_one(grid: Mesh):
    assert np.array_equal(grid.get_assembly(2), grid.group_elem.get_assembly(2))


def test_mesh_length_sums_the_lines(grid: Mesh):
    assert rel_error(grid.length, 2 * (4 + 3)) < 1e-12
    point = GroupElemFactory.create(ElemType.POINT, np.array([[0]]), np.zeros((1, 3)))
    assert Mesh({ElemType.POINT: point}).length is None


def _moved(mesh: Mesh) -> Mesh:
    moved = mesh.copy()
    moved.rotate(45, direction=(1, 0, 0))
    moved.rotate(45, direction=(0, 1, 0))
    moved.translate(-1, 2, 3)
    return moved


def test_mesh_area_of_a_moved_rectangle_or_box_surface(boxes: list[Mesh], subtests):
    """2 × 1 rectangle, or the 2 × 1 × 1 box whose surface is 10."""
    for mesh in boxes:
        with subtests.test(elem_type=str(mesh.elem_type)):
            expected = L * H if mesh.dim == 2 else 2 * (L * H + L + H)

            assert rel_error(_moved(mesh).area, expected) < 1e-10
    edges = Mesh({ElemType.SEG2: grid_mesh().get_list_group_elem(1)[0]})
    assert edges.area is None


def test_mesh_volume_of_a_moved_box(boxes: list[Mesh], subtests):
    for mesh in boxes:
        with subtests.test(elem_type=str(mesh.elem_type)):
            if mesh.dim == 2:
                assert mesh.volume is None
            else:
                assert rel_error(_moved(mesh).volume, L * H) < 1e-12


def test_mesh_center_weighs_the_main_groups(grid: Mesh, mixed: Mesh):
    assert rel_error(grid.center, [2, 1.5, 0]) < 1e-12
    assert rel_error(mixed.center, [1, 0.5, 0]) < 1e-12


def test_mesh_get_normals_point_out_of_the_boundary(grid: Mesh):
    nodes = grid.get_nodes_where(lambda x, y, z: (x == 4) & (y > 0) & (y < 3))

    normals, used = grid.get_normals(nodes)

    assert np.array_equal(np.sort(used), np.sort(nodes))
    assert (
        rel_error(np.abs(normals), np.tile([1, 0, 0], (nodes.size, 1)), scale=1.0)
        < 1e-12
    )


def test_mesh_get_normals_rejects_an_out_of_range_node(grid: Mesh):
    with pytest.raises(AssertionError):
        grid.get_normals(np.array([grid.num_nodes]))


# ----------------------------------------------------------------------------
# node and element selection
# ----------------------------------------------------------------------------


def test_mesh_nodes_conditions_selects_by_coordinates(grid: Mesh, mixed: Mesh):
    assert grid.get_nodes_where(lambda x, y, z: x == 0).size == 4
    nodes = mixed.get_nodes_where(lambda x, y, z: y == 0)
    assert np.array_equal(np.sort(mixed.coord[nodes, 0]), np.linspace(0, 2, 5))


def test_mesh_nodes_point_takes_points_or_lists_of_points(grid: Mesh):
    nodes = grid.get_nodes_point((0, 0), [(4, 3), (4, 0)])

    assert {tuple(c) for c in grid.coord[nodes, :2]} == {(0, 0), (4, 3), (4, 0)}


def test_mesh_nodes_line_selects_the_nodes_on_the_segments(grid: Mesh):
    nodes = grid.get_nodes_line(Line((0, 0), (4, 0)), [Line((0, 0), (0, 3))])

    assert nodes.size == 5 + 4 - 1


def test_mesh_nodes_domain_selects_the_nodes_in_the_box():
    contour = Domain((0, 0), (4, 3), mesh_size=1.0)
    mesh = contour.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    corner = Domain((0, 0), (1, 1))
    nodes = mesh.get_nodes_domain(corner)

    assert nodes.size == 4
    assert np.all(mesh.coord[nodes][:, :2] <= 1 + 1e-12)


def test_mesh_nodes_circle_selects_on_or_in_the_circles(grid: Mesh, subtests):
    circles = [Circle((1, 1), 2), [Circle((3, 2), 2)]]
    for only_on_edge, count in [(True, 4), (False, 5)]:
        with subtests.test(onlyOnEdge=only_on_edge):
            nodes = grid.get_nodes_circle(*circles, only_on_edge=only_on_edge)

            assert nodes.size == 2 * count


def test_mesh_nodes_cylinder_selects_through_the_thickness():
    slab = slab_mesh()

    nodes = slab.get_nodes_cylinder(Circle((2, 1), 2), [Circle((0, 0), 0.1)])

    assert nodes.size == 5 * 3 + 3
    distances = np.linalg.norm(slab.coord[nodes, :2] - [2, 1], axis=1)
    assert np.sum(distances <= 1 + 1e-12) == 5 * 3


def test_mesh_elements_nodes_grows_by_neighbor_layers(grid: Mesh, mixed: Mesh, capsys):
    corner = grid.get_nodes_point((0, 0))

    touching = grid.get_elements_nodes(corner, exclusively=False)
    second = grid.get_elements_nodes(corner, exclusively=False, neighbor_layer=2)
    everything = grid.get_elements_nodes(corner, exclusively=False, neighbor_layer=10)

    assert touching.size == 1 and second.size == 4
    assert everything.size == grid.num_elements
    assert "All the neighbors" in capsys.readouterr().out
    # global numbering follows get_list_group_elem: the TRI3 square is at its offset
    groups = mixed.get_list_group_elem()
    offset = sum(
        group_elem.num_elements
        for group_elem in groups[
            : [group_elem.elem_type for group_elem in groups].index(ElemType.TRI3)
        ]
    )
    right = mixed.get_elements_nodes(mixed.get_nodes_where(lambda x, y, z: x >= 1))
    assert np.array_equal(np.sort(right), offset + np.arange(8))


def test_mesh_nodes_tags_unites_the_tagged_nodes(grid: Mesh):
    nodes = grid.get_nodes_tags("L0", ["L1"])

    assert nodes.size == 5 + 4 - 1
    assert np.all((grid.coord[nodes, 1] == 0) | (grid.coord[nodes, 0] == 4))


def test_mesh_nodes_tags_of_an_untagged_mesh_is_empty(capsys):
    group_elem = GroupElemFactory.create(
        ElemType.SEG2, np.array([[0, 1]]), np.zeros((2, 3))
    )

    nodes = Mesh({ElemType.SEG2: group_elem}).get_nodes_tags("L0")

    assert nodes.size == 0 and "no tags" in capsys.readouterr().out


def test_mesh_elements_tags_gives_the_tagged_main_elements(grid: Mesh, capsys):
    assert np.array_equal(
        np.sort(grid.get_elements_tags("S0")), np.arange(grid.num_elements)
    )
    group_elem = GroupElemFactory.create(
        ElemType.SEG2, np.array([[0, 1]]), np.zeros((2, 3))
    )
    assert Mesh({ElemType.SEG2: group_elem}).get_elements_tags("L0").size == 0
    assert "no tags" in capsys.readouterr().out


def test_mesh_set_tag_tags_every_group_but_the_points(grid: Mesh):
    mesh = grid.copy()
    nodes = mesh.get_nodes_where(lambda x, y, z: x <= 1)

    mesh.set_tag(nodes, "left")

    assert "left" not in mesh.get_list_group_elem(0)[0].node_tags
    assert "left" in mesh.get_list_group_elem(1)[0].node_tags
    assert mesh.get_elements_tags("left").size == 3


def test_mesh_locates_sol_e_reads_the_main_group(grid: Mesh):
    sol = np.arange(grid.num_nodes * 2, dtype=float)

    assert np.array_equal(grid.locate_sol(sol), sol[grid.get_assembly(2)])


def test_mesh_get_node_values_averages_the_element_values(grid: Mesh):
    """Constant element values stay constant, a scalar stays a vector."""
    scalar = grid.get_node_values(np.full(grid.num_elements, 3.0))
    vector = grid.get_node_values(np.tile([1.0, -2.0], (grid.num_elements, 1)))

    assert scalar.shape == (grid.num_nodes,) and np.allclose(scalar, 3)
    assert vector.shape == (grid.num_nodes, 2) and np.allclose(vector, [1, -2])
    with pytest.raises(AssertionError):
        grid.get_node_values(np.ones(grid.num_elements + 1))


def test_mesh_evaluate_dofs_values_at_coordinates_is_exact_at_the_nodes(
    mesh_of, subtests
):
    for elem_type in ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(3):
        with subtests.test(elem_type=str(elem_type)):
            mesh = mesh_of(elem_type)
            dofs_values = np.arange(mesh.num_nodes * 2) + 1.0

            values = mesh.evaluate_dofs_values_at_coordinates(mesh.coord, dofs_values)

            # Newton inverse mapping in get_mapping converges to ~1e-12, amplified by max(dofs_values)
            expected = dofs_values.reshape(-1, 2)
            np.testing.assert_allclose(values, expected, rtol=1e-9, atol=1e-12)


def test_mesh_evaluate_dofs_values_at_coordinates_on_a_mixed_mesh_is_exact_on_affine_fields(
    mixed: Mesh,
):
    points = np.array([[0.3, 0.6, 0], [1.7, 0.2, 0], [1.0, 0.5, 0]])
    f = mixed.coord @ [2.0, -1.0, 0] + 1

    values = mixed.evaluate_dofs_values_at_coordinates(points, f)

    assert rel_error(values[:, 0], points @ [2.0, -1.0, 0] + 1) < 1e-12


def test_mesh_get_paired_nodes_pairs_opposite_edges(grid: Mesh):
    corners = grid.get_nodes_point((0, 0), (4, 0), (4, 3), (0, 3))
    corners = grid.coord[corners][
        np.lexsort((grid.coord[corners, 0], grid.coord[corners, 1]))
    ]
    corners = corners[[0, 1, 3, 2]]  # counterclockwise from the origin

    paired = grid.get_paired_nodes(corners)

    assert paired.shape == (3 + 2, 2)
    offsets = grid.coord[paired[:, 1]] - grid.coord[paired[:, 0]]
    assert {tuple(o) for o in offsets} == {(0, 3, 0), (-4, 0, 0)}


def test_mesh_get_paired_nodes_from_corner_nodes(grid: Mesh):
    corners = [grid.get_nodes_point(p)[0] for p in [(0, 0), (4, 0), (4, 3), (0, 3)]]

    assert grid.get_paired_nodes(np.array(corners)).shape == (5, 2)


def test_mesh_get_mesh_size_is_the_cell_size(grid: Mesh, mixed: Mesh):
    assert np.allclose(grid.get_mesh_size(), 1)
    assert np.allclose(
        grid.get_mesh_size(do_mean=False), np.ones((grid.num_elements, 4))
    )
    assert np.allclose(grid_mesh(ElemType.QUAD9).get_mesh_size(), 1)
    assert mixed.get_mesh_size().size == mixed.num_elements
    with pytest.raises(Exception, match="several groups|ragged"):
        mixed.get_mesh_size(do_mean=False)


def test_mesh_get_quality_of_squares_is_perfect(grid: Mesh, subtests):
    for criteria in ["aspect", "angular", "jacobian"]:
        with subtests.test(criteria=criteria):
            assert rel_error(grid.get_quality(criteria), 1.0) < 1e-12
            quality_n = grid.get_quality(criteria, at_nodes=True)
            assert rel_error(quality_n, 1.0) < 1e-12


def test_mesh_get_quality_gamma_of_right_isosceles_triangles():
    """2 r_inscribed / r_circumscribed = 2(√2 - 1)."""
    mesh = grid_mesh(ElemType.TRI3)

    assert rel_error(mesh.get_quality("gamma"), 2 * (np.sqrt(2) - 1)) < 1e-12


def test_mesh_get_quality_of_an_unavailable_criterion_is_none(capsys, subtests):
    for name, make, criteria in [
        ("gamma on quads", grid_mesh, "gamma"),
        ("angular in 3D", slab_mesh, "angular"),
        ("unknown", grid_mesh, "unknown"),
    ]:
        with subtests.test(name):
            capsys.readouterr()

            assert make().get_quality(criteria) is None
            assert capsys.readouterr().out


def test_mesh_get_new_mesh_size_shrinks_where_the_error_peaks(grid: Mesh):
    error_e = np.ones(grid.num_elements)

    mesh_size_n = grid.get_new_mesh_size(error_e, 1 / 4)

    assert np.allclose(mesh_size_n, 1 / 4)
    with pytest.raises(AssertionError):
        grid.get_new_mesh_size(np.ones(grid.num_elements + 1))


def test_mesh_assemble_regulation_projector_averages_the_neighbours(grid: Mesh):
    projector = grid.assemble_regulation_projector(1.0)

    assert rel_error(np.ravel(projector.sum(1)), 1.0) < 1e-12
    inner = grid.get_nodes_point((1, 1))[0]
    assert projector[inner].nnz == 5
    assert np.allclose(
        grid.assemble_regulation_projector(0.5).toarray(), np.eye(grid.num_nodes)
    )


def test_mesh_save_and_load_mesh_round_trip(tmp_path, grid: Mesh, subtests):
    path = grid.save(str(tmp_path), "grid")

    loaded = load_mesh(path)

    assert np.array_equal(loaded.coord, grid.coord)
    for elem_type in [ElemType.POINT, ElemType.SEG2, ElemType.QUAD4]:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = grid.dict_group_elem[elem_type]
            loaded_group = loaded.dict_group_elem[elem_type]
            assert np.array_equal(loaded_group.connect, group_elem.connect)
            assert loaded_group.node_tags == group_elem.node_tags


def test_load_mesh_rejects_a_missing_file(tmp_path):
    with pytest.raises(AssertionError):
        load_mesh(str(tmp_path / "missing.pickle"))


def test_assemble_projector_carries_affine_fields_exactly(subtests):
    finer = Domain((0, 0), (4, 3), 0.4)
    new = finer.create_mesh_2d([], ElemType.TRI3)
    a = np.array([1.0, -2.0, 0])
    for elem_type in [ElemType.TRI3, ElemType.QUAD4, ElemType.TRI6]:
        with subtests.test(elem_type=str(elem_type)):
            old = grid_mesh(elem_type)

            projector = assemble_projector(old, new)

            assert projector.shape == (new.num_nodes, old.num_nodes)
            projected = projector @ (old.coord @ a + 3)
            assert rel_error(projected, new.coord @ a + 3) < 1e-10


def test_assemble_projector_needs_meshes_of_one_dimension(grid: Mesh):
    with pytest.raises(AssertionError):
        assemble_projector(grid, slab_mesh())


def test_assemble_projector_carries_affine_fields_through_distorted_elements(
    grid: Mesh,
):
    distorted = grid.copy()
    coord = distorted.coord
    coord[distorted.get_nodes_point((1, 1)), :2] = [1.2, 0.9]
    distorted.coord = coord
    a = np.array([1.0, -2.0, 0])

    projected = assemble_projector(distorted, grid) @ (distorted.coord @ a + 3)

    assert rel_error(projected, grid.coord @ a + 3) < 1e-8


def _long_box(elem_type: ElemType, mesh_size: float) -> Mesh:
    """120 × 13 × 13: gmsh leaves prisms in its HEXA8 extrusion."""
    domain = Domain((0, 0), (120.0, 13.0), mesh_size)
    return domain.create_mesh_extrusion([], [0, 0, 13.0], [3], elem_type)


def _affine_3d(coord: np.ndarray) -> np.ndarray:
    return coord @ np.array([1.0, -2.0, 3.0]) + 0.5


def test_assemble_projector_of_a_mesh_on_itself_is_the_identity():
    mesh = _long_box(ElemType.TETRA4, 13.0 / 2)
    projector = assemble_projector(mesh, mesh)
    np.testing.assert_allclose(projector.toarray(), np.eye(mesh.num_nodes), atol=1e-12)


def test_assemble_projector_carries_an_affine_field_between_unrelated_volumes():
    old = _long_box(ElemType.TETRA4, 13.0 / 2)
    new = _long_box(ElemType.TETRA4, 13.0 / 3)
    projector = assemble_projector(old, new)
    np.testing.assert_allclose(projector @ _affine_3d(old.coord), _affine_3d(new.coord))


def test_assemble_projector_carries_an_affine_field_from_a_mixed_mesh():
    old = _long_box(ElemType.HEXA8, 13.0 / 2)
    assert len(old.get_list_group_elem()) == 2  # HEXA8 + PRISM6
    new = _long_box(ElemType.TETRA4, 13.0 / 3)
    projector = assemble_projector(old, new)
    np.testing.assert_allclose(projector @ _affine_3d(old.coord), _affine_3d(new.coord))


def test_assemble_projector_extrapolates_nodes_outside_the_old_mesh_on_request():
    old = _long_box(ElemType.TETRA4, 13.0 / 2)
    new = _long_box(ElemType.TETRA4, 13.0 / 3)
    new.translate(dx=0.1)  # nodes at x = 120 leave the old mesh
    outside = np.isclose(new.coord[:, 0], 120.1)

    projector = assemble_projector(old, new, extrapolate=False)
    assert projector[outside].nnz == 0

    projector = assemble_projector(old, new)
    np.testing.assert_allclose(projector @ _affine_3d(old.coord), _affine_3d(new.coord))


def test_assemble_projector_raises_when_extrapolation_finds_no_xi():
    """Around a coarse curved QUAD9 disk, Newton finds no ξ for some outside nodes."""
    old_disk = Circle((0, 0), 2.0, 2.0)
    old = old_disk.create_mesh_2d([], ElemType.QUAD9)
    new_disk = Circle((0, 0), 2.2, 0.5)
    new = new_disk.create_mesh_2d([], ElemType.TRI3)

    with pytest.raises(ValueError, match="Newton did not converge"):
        assemble_projector(old, new)


def _do_mesh(refine: str | None) -> Mesh:
    contour = Domain((0, 0), (1, 1), 0.3)
    return contour.create_mesh_2d(
        [], ElemType.TRI3, refine_geoms=[refine] if refine else []
    )


def _quality(quality: float):
    def criterion(mesh: Mesh) -> tuple[bool, np.ndarray]:
        qual_e = mesh.get_quality("aspect", False)
        return bool(np.all(qual_e >= quality)), np.abs(qual_e - quality) / quality

    return criterion


def test_mesh_optim_returns_at_once_when_every_element_meets_the_quality():
    mesh = optimize_mesh(_do_mesh, _quality(0.1))

    assert np.all(mesh.get_quality("aspect") >= 0.1)


def test_mesh_optim_refines_and_cleans_its_pos_files():
    refines: list[str | None] = []

    def do_mesh(refine: str | None) -> Mesh:
        refines.append(refine)
        return _do_mesh(refine)

    optimize_mesh(do_mesh, _quality(0.99), iter_max=1)

    assert refines[0] is None and len(refines) == 2
    assert refines[1] is not None and not paths.exists(refines[1])


# ----------------------------------------------------------------------------
# Merge
# ----------------------------------------------------------------------------


def _no_duplicate_coords(mesh: Mesh, atol: float = 1e-12) -> bool:
    """Returns True when no two nodes share the same position."""
    return len(cKDTree(mesh.coord).query_pairs(atol)) == 0


def test_mesh_merge_adjacent_2d_area_and_nodes(unit_square, subtests):
    """Two adjacent unit squares: area = 2, shared edge nodes merged, no duplicates."""
    for elem_type in ElemType.get_list_elem_type(2):
        with subtests.test(elem_type=str(elem_type)):
            left_mesh = unit_square(elem_type=elem_type)
            right_mesh = unit_square(elem_type=elem_type, x0=1)

            merged = Mesh.merge([left_mesh, right_mesh])

            assert abs(merged.area - 2.0) / 2.0 < 1e-10
            assert merged.num_nodes < left_mesh.num_nodes + right_mesh.num_nodes
            assert _no_duplicate_coords(merged)


def test_mesh_merge_adjacent_3d_volume_and_nodes(subtests):
    """Two adjacent unit cubes: volume = 2, shared face nodes merged, no duplicates."""
    h = 0.5
    for elem_type in ElemType.get_list_elem_type(3):
        with subtests.test(elem_type=str(elem_type)):
            left_contour = Points([(0, 0), (1, 0), (1, 1), (0, 1)], h)
            left = left_contour.create_mesh_extrusion(
                [], [0, 0, 1], [2], elem_type, is_organised=True
            )
            right_contour = Points([(1, 0), (2, 0), (2, 1), (1, 1)], h)
            right = right_contour.create_mesh_extrusion(
                [], [0, 0, 1], [2], elem_type, is_organised=True
            )

            merged = Mesh.merge([left, right])

            assert abs(merged.volume - 2.0) / 2.0 < 1e-10
            assert merged.num_nodes < left.num_nodes + right.num_nodes
            assert _no_duplicate_coords(merged)


def test_mesh_merge_of_a_single_mesh_returns_it(unit_square):
    mesh = unit_square(0.4)

    result, mapping = Mesh.merge([mesh], return_mapping=True)

    assert Mesh.merge([mesh]) is mesh and result is mesh
    assert len(mapping) == 1
    np.testing.assert_array_equal(mapping[0], np.arange(mesh.num_nodes))


def test_mesh_merge_construct_unique_elements_removes_duplicates(unit_square):
    mesh = unit_square(0.4)

    merged = Mesh.merge([mesh, mesh], construct_unique_elements=True)
    kept = Mesh.merge([mesh, mesh], construct_unique_elements=False)

    assert (
        merged.num_elements == mesh.num_elements and merged.num_nodes == mesh.num_nodes
    )
    assert kept.num_elements == 2 * mesh.num_elements


def test_mesh_merge_tolerance_merges_near_coincident_nodes(unit_square):
    """Nodes offset by < merge_points_tol are merged; nodes beyond it are not."""
    mesh = unit_square(0.4)

    def perturbed(d):
        m = mesh.copy()
        m.coord = mesh.coord + d
        return m

    assert Mesh.merge([mesh, perturbed(1e-13)]).num_nodes == mesh.num_nodes
    assert Mesh.merge([mesh, perturbed(1e-11)]).num_nodes == 2 * mesh.num_nodes


def test_mesh_merge_without_merging_points_concatenates_them(unit_square):
    left = unit_square()
    right = unit_square(x0=1)

    merged = Mesh.merge([left, right], merge_points=False)

    assert merged.num_nodes == left.num_nodes + right.num_nodes
    assert abs(merged.area - 2.0) / 2.0 < 1e-10


def test_mesh_merge_mapping_sends_each_node_to_its_merged_position(unit_square):
    left = unit_square()
    right = unit_square(x0=1)

    merged, mapping = Mesh.merge([left, right], return_mapping=True)

    assert len(mapping) == 2
    np.testing.assert_allclose(merged.coord[mapping[0]], left.coord, atol=1e-12)
    np.testing.assert_allclose(merged.coord[mapping[1]], right.coord, atol=1e-12)
    shared_left = mapping[0][left.coord[:, 0] == 1.0]
    shared_right = mapping[1][right.coord[:, 0] == 1.0]
    assert set(shared_left) == set(shared_right)


def test_mesh_merge_tags_survive_a_mixed_merge(unit_square, subtests):
    """A QUAD4 square beside a TRI3 square: each group keeps its element and node tags."""
    left = unit_square()
    right = unit_square(elem_type=ElemType.TRI3, is_organised=False, x0=1)

    merged, mapping = Mesh.merge([left, right], return_mapping=True)

    for mesh, nodes in zip([left, right], mapping):
        group_elem = mesh.group_elem
        with subtests.test(elem_type=str(group_elem.elem_type)):
            merged_group = merged.dict_group_elem[group_elem.elem_type]
            assert merged_group.element_tags == ["S0"]
            np.testing.assert_array_equal(
                merged_group.get_elements_tag("S0"), np.arange(group_elem.num_elements)
            )
            np.testing.assert_array_equal(
                np.sort(merged_group.get_nodes_tag("S0")),
                np.unique(nodes[group_elem.get_nodes_tag("S0")]),
            )


def _tagged_elements(group_elem) -> dict[str, set[tuple]]:
    """Each element tag's elements, as sets of sorted node tuples."""
    return {
        tag: {
            tuple(sorted(e))
            for e in group_elem.connect[group_elem.get_elements_tag(tag)]
        }
        for tag in group_elem.element_tags
    }


def test_mesh_merge_tags_follow_the_kept_duplicates(unit_square, subtests):
    """Merging a mesh with itself: each tag points at the copy that survived."""
    mesh = unit_square(0.4)

    merged = Mesh.merge([mesh, mesh])

    for elem_type in [ElemType.POINT, ElemType.SEG2, ElemType.QUAD4]:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = mesh.dict_group_elem[elem_type]
            merged_group = merged.dict_group_elem[elem_type]
            assert merged_group.element_tags == group_elem.element_tags
            assert _tagged_elements(merged_group) == _tagged_elements(group_elem)


# ----------------------------------------------------------------------------
# function spaces
# ----------------------------------------------------------------------------

ELASTIC = simulations.Elastic.problem_type


def _tets_under_prisms(unit_box, tetra: ElemType, prism: ElemType) -> Mesh:
    return Mesh.merge([unit_box(tetra), unit_box(prism, 1.0)])


def _elastic(mesh: Mesh) -> simulations.Elastic:
    return simulations.Elastic(mesh, models.elastic.Isotropic(3))


def _assert_same_numbering(mesh: Mesh, other: Mesh) -> None:
    space = mesh._get_function_space(ELASTIC)
    other_space = other._get_function_space(ELASTIC)
    assert space.num_nodes == other_space.num_nodes
    for elem_type, group_elem in mesh.dict_group_elem.items():
        other_group = other.dict_group_elem[elem_type]
        assert np.array_equal(
            space.get_connect(group_elem), other_space.get_connect(other_group)
        )


def test_mesh__get_lists_group_elem_holds_the_mesh_then_each_space(
    grid: Mesh, mixed: Mesh
):
    assert grid._get_lists_group_elem(2) == [grid.get_list_group_elem(2)]

    mesh = mixed._with_function_space(ELASTIC, 2)
    lists = mesh._get_lists_group_elem(2)

    assert lists == [
        mesh.get_list_group_elem(2),
        mesh._get_function_space(ELASTIC).get_list_group_elem(2),
    ]
    assert [[group.elem_type for group in groups] for groups in lists] == [
        [ElemType.TRI3, ElemType.QUAD4],
        [ElemType.TRI6, ElemType.QUAD9],
    ]


def test_mesh__with_function_space_returns_a_new_mesh_leaving_the_original(unit_box):
    mesh = unit_box(ElemType.TETRA4)
    simu = _elastic(mesh)
    space = mesh._get_function_space(ELASTIC)
    K = simu.assemble()[0]

    mesh_p2 = mesh._with_function_space(ELASTIC, 2)
    mesh_p2.translate(1.0)

    assert mesh_p2 is not mesh and mesh_p2.observers == []
    assert (
        mesh._get_function_space(ELASTIC) is space and space.num_nodes == mesh.num_nodes
    )
    assert np.array_equal(mesh.coord, unit_box(ElemType.TETRA4).coord)
    simu.request_update()
    assert simu.mesh is mesh and (simu.assemble()[0] != K).nnz == 0


def test_mesh__with_function_space_is_the_complete_partner_of_each_group(
    unit_box,
    subtests,
):
    """Its points are those of the mesh of that order, one at each place in every element: one per node, interface edge and face included."""
    cases = {
        "TETRA4+PRISM6": (
            _tets_under_prisms(unit_box, ElemType.TETRA4, ElemType.PRISM6),
            _tets_under_prisms(unit_box, ElemType.TETRA10, ElemType.PRISM18),
            2,
        ),
        "HEXA8": (unit_box(ElemType.HEXA8), unit_box(ElemType.HEXA27), 2),
        "QUAD4+TRI3": (
            quads_beside_tris(ElemType.QUAD4, ElemType.TRI3),
            quads_beside_tris(ElemType.QUAD9, ElemType.TRI6),
            2,
        ),
        "QUAD9+TRI3": (
            quads_beside_tris(ElemType.QUAD9, ElemType.TRI3),
            quads_beside_tris(ElemType.QUAD9, ElemType.TRI6),
            2,
        ),
        "QUAD8": (grid_mesh(ElemType.QUAD8), grid_mesh(ElemType.QUAD9), 2),
        "TRI3 order 3": (grid_mesh(ElemType.TRI3), grid_mesh(ElemType.TRI10), 3),
        "TRI3 order 4": (grid_mesh(ElemType.TRI3), grid_mesh(ElemType.TRI15), 4),
    }
    for name, (mesh, raised, order) in cases.items():
        with subtests.test(mesh=name):
            mesh_pk = mesh._with_function_space(ELASTIC, order)
            space = mesh_pk._get_function_space(ELASTIC)
            partners = {
                group_elem.elem_type.topology: group_elem
                for group_elem in raised.dict_group_elem.values()
            }

            points, places = [], []
            for group_elem in mesh_pk.get_list_group_elem():
                if group_elem.dim == 0:
                    continue
                partner = partners[group_elem.elem_type.topology]
                connect = space.get_connect(group_elem)
                assert connect.shape == partner.connect.shape
                # where each point sits: the geometry's map at the partner's reference nodes
                xi = partner.get_local_coords()
                N = group_elem._eval_functions(group_elem._shape_functions(), xi)[:, 0]
                points.append(connect.ravel())
                places.append((N @ mesh_pk.coord[group_elem.connect]).reshape(-1, 3))
            distance, nodes = cKDTree(raised.coord).query(np.vstack(places))
            pairs = np.unique(np.column_stack([np.concatenate(points), nodes]), axis=0)

            assert distance.max() < 1e-12
            assert space.num_nodes == raised.num_nodes == pairs.shape[0]
            assert (
                np.unique(pairs[:, 0]).size
                == np.unique(pairs[:, 1]).size
                == raised.num_nodes
            )


def test_mesh__with_function_space_keeps_the_geometry_nodes_it_holds(
    unit_box, subtests
):
    """A partner node at a geometry node's place is that node: QUAD8, 2 appends the centres only; TETRA10, 1 keeps the vertices only."""
    quad8 = grid_mesh(ElemType.QUAD8)
    cases = {
        "QUAD8, 2": (quad8, 2, quad8.num_nodes + quad8.num_elements),
        "TETRA10, 1": (
            unit_box(ElemType.TETRA10),
            1,
            unit_box(ElemType.TETRA4).num_nodes,
        ),
    }
    for name, (mesh, order, nn) in cases.items():
        with subtests.test(mesh=name):
            mesh_pk = mesh._with_function_space(ELASTIC, order)
            space = mesh_pk._get_function_space(ELASTIC)

            assert space.num_nodes == nn
            for group_elem in mesh_pk.dict_group_elem.values():
                connect = space.get_connect(group_elem)
                n = min(connect.shape[1], group_elem.num_nodes_per_element)
                assert np.array_equal(connect[:, :n], group_elem.connect[:, :n])


def test_mesh__with_function_space_raises_on_an_order_it_cannot_build(unit_box):
    tetra = unit_box(ElemType.TETRA4)

    with pytest.raises(ValueError, match="order 3"):
        tetra._with_function_space(ELASTIC, 3)
    with pytest.raises(ValueError, match="order 0"):
        tetra._with_function_space(ELASTIC, 0)


def test_mesh__with_function_space_p2_on_tetra4_numbers_as_a_straight_tetra10(unit_box):
    """Same DOFs per element once each point is relabelled to the TETRA10 node at its place; the nodes first, then the appended points nn + k."""
    mesh = unit_box(ElemType.TETRA4)
    tetra10 = unit_box(ElemType.TETRA10)
    mesh_p2 = mesh._with_function_space(ELASTIC, 2)
    space = mesh_p2._get_function_space(ELASTIC)
    group_elem = mesh_p2.group_elem
    connect = space.get_connect(group_elem)

    # points of a straight element: the linear map at the TETRA10 reference nodes
    xi = tetra10.group_elem.get_local_coords()
    N = np.column_stack([1 - xi.sum(1), xi])
    coord = np.empty((space.num_nodes, 3))
    coord[connect] = N @ mesh_p2.coord[group_elem.connect]
    distance, relabel = cKDTree(tetra10.coord).query(coord)
    centers = cKDTree(tetra10.coord[tetra10.connect].mean(1))
    _, elements = centers.query(mesh.coord[mesh.connect].mean(1))
    dofs = (relabel[:, None] * 3 + np.arange(3)).ravel()

    assert distance.max() < 1e-12 and np.unique(relabel).size == tetra10.num_nodes
    assert _elastic(mesh_p2).displacement.size == _elastic(tetra10).displacement.size
    assert np.array_equal(
        dofs[space.get_assembly(group_elem, 3)],
        tetra10.group_elem.get_assembly(3)[elements],
    )
    assert np.array_equal(connect[:, :4], group_elem.connect)
    assert np.array_equal(
        np.unique(connect[:, 4:]), np.arange(mesh.num_nodes, space.num_nodes)
    )
    assert np.array_equal(
        space.get_dofs(np.arange(mesh.num_nodes), 3), np.arange(mesh.num_nodes * 3)
    )


def test_mesh__with_function_space_choice_survives_save_load_mesh_and_a_mesh_swap(
    unit_box, tmp_path, subtests
):
    mesh_p2 = _tets_under_prisms(
        unit_box, ElemType.TETRA4, ElemType.PRISM6
    )._with_function_space(ELASTIC, 2)

    with subtests.test("Load_Mesh"):
        loaded = load_mesh(mesh_p2.save(str(tmp_path), "meshP2"))

        _assert_same_numbering(loaded, mesh_p2)

    with subtests.test("simu.mesh"):
        simu = _elastic(mesh_p2)
        simu.folder = str(tmp_path / "run")
        simu.save_iter()
        simu.mesh = unit_box(ElemType.TETRA4)
        simu.save_iter()
        simu.save(simu.folder)

        reloaded = simulations.load_simu(simu.folder)
        reloaded.set_iter(0)

        _assert_same_numbering(reloaded.mesh, mesh_p2)
        assert (
            reloaded.displacement.size == simu._get_dict_results(0)["displacement"].size
        )


def test_mesh_coordinate_changes_leave_the_numbering(unit_box, subtests):
    changes = {
        "Translate": lambda mesh: mesh.translate(1.0, 2.0),
        "Rotate": lambda mesh: mesh.rotate(30.0),
        "Symmetry": lambda mesh: mesh.mirror(),
        "coord": lambda mesh: setattr(mesh, "coord", mesh.coord * 2),
    }
    for name, change in changes.items():
        with subtests.test(change=name):
            mesh_p2 = unit_box(ElemType.TETRA4)._with_function_space(ELASTIC, 2)
            space = mesh_p2._get_function_space(ELASTIC)
            before = mesh_p2.copy()

            change(mesh_p2)

            assert mesh_p2._get_function_space(ELASTIC) is space
            _assert_same_numbering(mesh_p2, before)


def test_mesh__get_function_space_rule_samples_the_geometry_where_the_field_integrates(
    unit_box,
    subtests,
):
    """P2 on TETRA4 + PRISM6 integrates rigi on TETRA10 + PRISM18: data sampled on the geometry at the space's rule lands on those points."""
    mesh = _tets_under_prisms(unit_box, ElemType.TETRA4, ElemType.PRISM6)
    for order in (1, 2):
        mesh_pk = mesh._with_function_space(ELASTIC, order)
        space = mesh_pk._get_function_space(ELASTIC)
        for group_elem, partner in zip(
            mesh_pk.get_list_group_elem(3), space.get_list_group_elem(3)
        ):
            for matrix_type in (MatrixType.RIGI, MatrixType.MASS):
                with subtests.test(
                    order=order, elem_type=group_elem.elem_type, matrix_type=matrix_type
                ):
                    rule = space.get_rule(partner, matrix_type)

                    sampled = group_elem.get_quadrature_coordinates(rule)
                    integrated = partner.get_quadrature_coordinates(matrix_type)

                    assert sampled.shape == integrated.shape
                    assert rel_error(sampled, integrated) < 1e-14

    mesh_p2 = mesh._with_function_space(ELASTIC, 2)
    tetra = mesh_p2.dict_group_elem[ElemType.TETRA4]
    partners = mesh_p2._get_function_space(ELASTIC).get_list_group_elem(3)
    partner = next(
        group_elem
        for group_elem in partners
        if group_elem.elem_type == ElemType.TETRA10
    )
    rule = mesh_p2._get_function_space(ELASTIC).get_rule(partner, MatrixType.RIGI)
    assert tetra.get_quadrature(rule).num_quadrature_points == 4


def test_mesh__get_function_space_get_dof_nodes_skips_the_nodes_without_a_dof(subtests):
    """P1 on a QUAD9 numbers its vertices first, so no row table holds the mid nodes."""
    contour = Domain((0, 0), (1, 1), 1.0)
    mesh = contour.create_mesh_2d([], ElemType.QUAD9, is_organised=True)
    mesh_p1 = mesh._with_function_space(ELASTIC, 1)
    space = mesh_p1._get_function_space(ELASTIC)
    vertices = mesh.group_elem.connect[:, : mesh.group_elem.num_vertices].ravel()
    for name, ids, expected in (
        ("every node", mesh.nodes, np.sort(vertices)),
        ("mid nodes only", np.setdiff1d(mesh.nodes, vertices), []),
    ):
        with subtests.test(name):
            assert np.array_equal(space.get_dof_nodes(ids), expected)
    simu = simulations.Elastic(mesh_p1, models.elastic.Isotropic(2))
    nodes_left = mesh_p1.get_nodes_where(lambda x, y, z: x == 0)
    simu.add_dirichlet(nodes_left, [0, 0], ["x", "y"])
    assert simu.bc_dofs_dirichlet(ELASTIC).size == 4


def test_mesh_simulations_on_one_mesh_share_its_space(unit_box):
    mesh_p2 = unit_box(ElemType.TETRA4)._with_function_space(ELASTIC, 2)

    first, second = _elastic(mesh_p2), _elastic(mesh_p2)

    assert first._get_function_space() is second._get_function_space()
    assert first._get_function_space() is mesh_p2._get_function_space(ELASTIC)


# ----------------------------------------------
# Selection on a function space
# ----------------------------------------------


def _space_square(elem_type: ElemType, order: int) -> Mesh:
    domain = Domain((0, 0), (1, 1), 0.25)
    return domain.create_mesh_2d([], elem_type)._with_function_space(ELASTIC, order)


def _space_ring() -> tuple[Mesh, Circle, Circle]:
    """P2 on TRI3, one element through the wall."""
    outer = Circle((0, 0), 2.0, 0.25)
    inner = Circle((0, 0), 1.5, 0.25)
    return (
        outer.create_mesh_2d([inner], ElemType.TRI3)._with_function_space(ELASTIC, 2),
        outer,
        inner,
    )


def _space_cylinder() -> tuple[Mesh, Circle]:
    base = Circle((0, 0), 1.0, 0.2)
    mesh = base.create_mesh_extrusion([], (0, 0, 1), [4], ElemType.TETRA4)
    return mesh._with_function_space(ELASTIC, 2), base


def _on_radius(radius: float):
    return lambda x, y, z: np.isclose(np.hypot(x, y), radius, atol=1e-8)


def _nodes_of_elements_on(mesh: Mesh, condition) -> set[int]:
    """Every node of the elements one dimension below the mesh whose vertices all meet ``condition``."""
    space = mesh._get_function_space(ELASTIC)
    nodes: set[int] = set()
    for partner in space.get_list_group_elem(mesh.dim - 1):
        vertices = space.coord[partner.connect[:, : partner.num_vertices]]
        is_on = condition(*vertices.transpose(2, 0, 1)).all(axis=1)
        nodes.update(partner.connect[is_on].ravel().tolist())
    return nodes


def test_mesh_nodes_conditions_problem_type_selects_a_region_with_its_mid_nodes():
    mesh = _space_square(ElemType.TRI3, 2)
    coord = mesh._get_function_space(ELASTIC).coord

    nodes = mesh.get_nodes_where(lambda x, y, z: x <= 0.5, problem_type=ELASTIC)
    vertices = mesh.get_nodes_where(lambda x, y, z: x <= 0.5)

    assert set(nodes.tolist()) == set(np.flatnonzero(coord[:, 0] <= 0.5).tolist())
    assert vertices.max() < mesh.num_nodes < nodes.max()


def test_mesh_nodes_conditions_circle_and_cylinder_problem_type_close_a_curved_boundary_over_its_elements(
    subtests,
):
    ring, outer, inner = _space_ring()
    on_ring = lambda x, y, z: _on_radius(1.0)(x, y, z) | _on_radius(0.75)(x, y, z)
    cylinder, base = _space_cylinder()
    lateral = _on_radius(0.5)
    for name, mesh, nodes, condition in (
        (
            "Conditions, bore and rim in one call",
            ring,
            ring.get_nodes_where(on_ring, problem_type=ELASTIC),
            on_ring,
        ),
        (
            "Circle",
            ring,
            ring.get_nodes_circle(outer, inner, problem_type=ELASTIC),
            on_ring,
        ),
        (
            "Conditions, cylinder",
            cylinder,
            cylinder.get_nodes_where(lateral, problem_type=ELASTIC),
            lateral,
        ),
        (
            "Cylinder",
            cylinder,
            cylinder.get_nodes_cylinder(base, only_on_edge=True, problem_type=ELASTIC),
            lateral,
        ),
    ):
        with subtests.test(name):
            # exactly these: no mid node inside the wall
            assert set(nodes.tolist()) == _nodes_of_elements_on(mesh, condition)


def test_mesh_nodes_conditions_problem_type_takes_a_side_a_call_spans_two_faces_over():
    domain = Domain((0, 0), (3, 1), 1.0)
    mesh = domain.create_mesh_2d([], ElemType.TRI3)._with_function_space(ELASTIC, 2)
    coord = mesh._get_function_space(ELASTIC).coord
    on_both = mesh.get_nodes_where(
        lambda x, y, z: (y == 0) | (y == 1), problem_type=ELASTIC
    )
    on_bottom = mesh.get_nodes_where(lambda x, y, z: y == 0, problem_type=ELASTIC)
    on_top = mesh.get_nodes_where(lambda x, y, z: y == 1, problem_type=ELASTIC)

    assert np.count_nonzero(coord[on_both, 1] == 0.5) == 2
    assert np.count_nonzero(coord[on_bottom, 1] == 0.5) == 0
    assert np.count_nonzero(coord[on_top, 1] == 0.5) == 0


def test_mesh_nodes_conditions_problem_type_does_not_close_a_space_adding_no_node(
    subtests,
):
    domain = Domain((0, 0), (3, 1), 1.0)
    iso = domain.create_mesh_2d([], ElemType.TRI6)
    for name, mesh in (
        ("iso", iso),
        ("P1 on TRI6", iso._with_function_space(ELASTIC, 1)),
    ):
        with subtests.test(name):
            nodes = mesh.get_nodes_where(
                lambda x, y, z: (y == 0) | (y == 1), problem_type=ELASTIC
            )
            coord = mesh._get_function_space(ELASTIC).coord
            assert np.all(np.isin(coord[nodes, 1], (0, 1)))


def test_mesh_nodes_conditions_and_tags_warn_once_on_the_geometry_of_a_space_adding_nodes(
    capsys, subtests
):
    def is_left(x, y, z):
        return x == 0

    def warned() -> bool:
        return "problem_type=" in capsys.readouterr().out

    with subtests.test("get_nodes_where, once"):
        mesh = _space_square(ElemType.TRI3, 2)
        mesh.get_nodes_where(is_left)
        assert warned()
        mesh.get_nodes_where(is_left)
        assert not warned()
    with subtests.test("Nodes_Tags"):
        mesh = _space_square(ElemType.TRI3, 2)
        mesh.get_nodes_tags("L0")
        assert warned()
    with subtests.test("with problem_type, none"):
        mesh = _space_square(ElemType.TRI3, 2)
        mesh.get_nodes_where(is_left, problem_type=ELASTIC)
        mesh.get_nodes_tags("L0", problem_type=ELASTIC)
        assert not warned()
    with subtests.test("a space adding no node, none"):
        _space_square(ElemType.TRI6, 1).get_nodes_where(is_left)
        assert not warned()


def test_mesh_nodes_tags_problem_type_holds_every_node_of_the_tagged_elements(subtests):
    mesh, _, _ = _space_ring()
    group = mesh.get_list_group_elem(1)[0]
    partner = mesh._get_function_space(ELASTIC).get_list_group_elem(1)[0]
    for tag in group.element_tags:
        with subtests.test(tag):
            nodes = mesh.get_nodes_tags(tag, problem_type=ELASTIC)
            expected = partner.connect[group.get_elements_tag(tag)]
            assert set(nodes.tolist()) == set(expected.ravel().tolist())
    with subtests.test("all, no mid node inside the wall"):
        nodes = mesh.get_nodes_tags(*group.element_tags, problem_type=ELASTIC)
        assert set(nodes.tolist()) == set(partner.connect.ravel().tolist())


def test_mesh_set_tag_on_a_space_reaches_its_mid_nodes():
    mesh = _space_square(ElemType.TRI3, 2)
    coord = mesh._get_function_space(ELASTIC).coord
    nodes_left = mesh.get_nodes_where(lambda x, y, z: x == 0)

    mesh.set_tag(nodes_left, "left")

    nodes = mesh.get_nodes_tags("left", problem_type=ELASTIC)
    assert set(nodes.tolist()) == set(np.flatnonzero(coord[:, 0] == 0).tolist())


# ----------------------------------------------
# Selection on a function space, MPI
# ----------------------------------------------


def _held(space, nodes: np.ndarray) -> set[tuple]:
    """Coordinates of the ``nodes`` this rank holds."""
    held = nodes[np.isin(nodes, held_nodes(space))]
    return {tuple(row) for row in np.round(space.coord[held], 9).tolist()}


def _assert_all_ranks_hold(
    mesh: Mesh, space, nodes: np.ndarray, expected: np.ndarray
) -> None:
    """Every rank holds the ``expected`` coordinates; agreed across ranks first, so that one rank failing does not leave the others waiting."""
    gap = _held(space, nodes) ^ {tuple(row) for row in np.round(expected, 9).tolist()}
    assert max(mpi.allgather(len(gap), mesh.comm)) == 0


@pytest.mark.mpi
def test_mesh_nodes_tags_problem_type_under_mpi_holds_the_nodes_of_this_rank():
    """A rank can hold a mid node through a cell without the tagged face it sits on."""
    domain = Domain((0, 0), (1, 1), 0.25)
    mesh = domain.create_mesh_extrusion([], (0, 0, 1), [4], ElemType.TETRA4)
    mesh = mesh._with_function_space(ELASTIC, 2)
    space = mesh._get_function_space(ELASTIC)
    local = space.coord[held_nodes(space)]
    for tag in ("S0", "S1", "S2", "S3", "S4", "S5"):
        nodes = mesh.get_nodes_tags(tag, problem_type=ELASTIC)
        # the plane the tag lies in, from every rank's nodes it holds
        held = nodes[np.isin(nodes, held_nodes(space))]
        coord = np.concatenate(mpi.allgather(space.coord[held], mesh.comm))
        axis = int(np.argmin(np.ptp(coord, axis=0)))
        expected = local[local[:, axis] == coord[0, axis]]
        _assert_all_ranks_hold(mesh, space, nodes, expected)


@pytest.mark.mpi
def test_mesh_nodes_conditions_problem_type_under_mpi_closes_the_nodes_of_this_rank():
    mesh, _ = _space_cylinder()
    space = mesh._get_function_space(ELASTIC)
    local = space.coord[held_nodes(space)]

    nodes = mesh.get_nodes_where(_on_radius(0.5), problem_type=ELASTIC)

    # on the circle or its chords, whose sagitta is below this
    expected = local[np.hypot(local[:, 0], local[:, 1]) > 0.5 - 0.02]
    _assert_all_ranks_hold(mesh, space, nodes, expected)


# ----------------------------------------------
# Partition, MPI
# ----------------------------------------------


def _square() -> Mesh:
    domain = Domain((0, 0), (1, 1), 0.1)
    return domain.create_mesh_2d([], ElemType.TRI3)


def _all_ranks(array: np.ndarray, mesh: Mesh) -> np.ndarray:
    return np.concatenate(mpi.allgather(array, mesh.comm))


@pytest.mark.mpi
def test_mesh_under_mpi_owned_nodes_and_elements_partition_the_mesh():
    mesh = _square()
    assert mesh.is_partitioned and mesh.comm is not None

    nodes = _all_ranks(mesh.global_nodes[owned_nodes(mesh._get_function_space())], mesh)
    assert np.array_equal(np.sort(nodes), np.arange(nodes.size))
    for group_elem in mesh.dict_group_elem.values():
        owned = group_elem._global_elements[owned_elements(group_elem)]
        elements = np.sort(_all_ranks(owned, mesh))
        assert np.array_equal(elements, np.arange(elements.size))


@pytest.mark.mpi
def test_mesh_under_mpi_global_nodes_number_the_rank_nodes_read_only():
    mesh = _square()

    global_nodes = mesh.global_nodes

    assert not global_nodes.flags.writeable
    assert global_nodes.shape == (mesh.num_nodes,)
    assert np.all(np.diff(global_nodes) > 0)


@pytest.mark.mpi
def test_mesh_under_mpi_merge_refuses_a_partitioned_mesh():
    mesh = _square()

    with pytest.raises(ValueError, match="partitioned"):
        Mesh.merge([mesh, mesh])


@pytest.mark.mpi
def test_mesh_under_mpi_pickled_loads_detached(tmp_path):
    mesh = _square()

    loaded = pickle.loads(pickle.dumps(mesh))
    path = mesh.save(str(tmp_path / str(mpi.RANK)), "mesh")
    saved = load_mesh(path)

    for detached in (loaded, saved):
        assert not detached.is_partitioned and detached.comm is None
        assert np.array_equal(detached.global_nodes, mesh.global_nodes)
        assert np.array_equal(
            owned_nodes(detached._get_function_space()),
            owned_nodes(mesh._get_function_space()),
        )


@pytest.mark.mpi
def test_mesh_under_mpi_get_meshes_pieces_never_communicate():
    if mpi.RANK == 0:
        mesher = Mesher()
        mesher._surfaces(Domain((0, 0), (1, 1), 0.2))
        mesher._mesh_generate(2, ElemType.TRI3)
        pieces = mesher._mesh_get_meshes(3)
        for piece in pieces:
            assert piece.comm is None
            # partner groups and a reduced area, both collective on a shared mesh
            piece._with_function_space(ELASTIC, 2)
            assert piece.area > 0
        assert abs(sum(piece.area for piece in pieces) - 1) < 1e-12


@pytest.mark.mpi
def test_mesh_under_mpi_space_groups_take_their_group_partition():
    mesh = _square()._with_function_space(ELASTIC, 2)
    space = mesh._get_function_space(ELASTIC)

    for group_elem, space_group in zip(
        mesh.get_list_group_elem(), space.get_list_group_elem()
    ):
        assert space_group.is_partitioned and space_group.rank == group_elem.rank
        assert np.array_equal(owned_elements(space_group), owned_elements(group_elem))
        owned = np.flatnonzero(space_group._node_owners == space_group.rank)
        assert np.array_equal(owned, owned_nodes(space))


@pytest.mark.mpi
@pytest.mark.parametrize("order", [2, 3])
def test_mesh__with_function_space_over_the_ranks_have_the_serial_ids(order):
    mesh = _ranks.order_mesh(order)
    space = mesh._get_function_space(simulations.Elastic.problem_type)
    held = held_nodes(space)
    global_nodes = space.global_nodes

    serial = _ranks.serial_run("space", str(order))["coord"]

    assert mpi.reduce_max(int(global_nodes.max()), mesh.comm) + 1 == serial.shape[0]
    np.testing.assert_allclose(
        space.coord[held], serial[global_nodes[held]], rtol=0, atol=1e-12
    )
    owned = np.concatenate(mpi.allgather(global_nodes[owned_nodes(space)], mesh.comm))
    assert np.array_equal(np.sort(owned), np.arange(serial.shape[0]))


def test_mesh_optim_refuses_a_criterion_that_is_not_callable_before_meshing():
    calls: list[str | None] = []

    with pytest.raises(TypeError, match="criterion"):
        optimize_mesh(lambda refine: calls.append(refine) or _do_mesh(refine), "aspect")  # type: ignore [arg-type]

    assert calls == []


def test_mesh_get_new_mesh_size_refuses_an_error_with_nothing_to_refine():
    mesh = _do_mesh(None)

    with pytest.raises(ValueError, match="no element to refine"):
        mesh.get_new_mesh_size(np.zeros(mesh.num_elements))
