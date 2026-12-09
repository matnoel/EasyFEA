# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import copy
import pickle
from typing import Callable

import pytest

import numpy as np

from easyfea.fem import (
    ElemType,
    MatrixType,
    Mesh,
    FeArray,
    Quadrature,
    GroupElemFactory,
    _GroupElem,
)
from easyfea.geoms import Line, Domain, Circle, Points
from tests._owned import owned_elements

from tests._builders import element_mesh
from tests._numerics import affine, mandel, rel_error

from ._reference import MEASURES, REFERENCE_MEASURES, MeshOf, reference_element

ALL = (
    ElemType.get_list_elem_type(1)
    + ElemType.get_list_elem_type(2)
    + ElemType.get_list_elem_type(3)
)

# `mesh_of` (conftest): its box spans z in [-2, 0]
CENTERS = {1: (0.5, 0, 0), 2: (1, 0.5, 0), 3: (1, 0.5, -1)}


def _segments(coord: list, elem_type: ElemType = ElemType.SEG2) -> _GroupElem:
    """A chain of segments through `coord`."""
    coord = np.asarray(coord, dtype=float)
    connect = np.array([[i, i + 1] for i in range(len(coord) - 1)])
    return GroupElemFactory.create(elem_type, connect, coord)


def _point() -> _GroupElem:
    return GroupElemFactory.create(ElemType.POINT, np.array([[0]]), np.ones((1, 3)))


def _empty_tri3() -> _GroupElem:
    return GroupElemFactory.create(
        ElemType.TRI3, np.empty((0, 3), dtype=int), np.empty((0, 3))
    )


def _main(mesh: Mesh) -> _GroupElem:
    return mesh.get_list_group_elem(mesh.dim)[0]


# ----------------------------------------------------------------------------
# construction and properties
# ----------------------------------------------------------------------------


def test_group_elem_rejects_a_connect_of_the_wrong_width():
    with pytest.raises(AssertionError):
        GroupElemFactory.create(ElemType.TRI3, np.array([[0, 1]]), np.zeros((3, 3)))


def test_group_elem_rejects_coordinates_without_three_columns():
    with pytest.raises(AssertionError):
        GroupElemFactory.create(ElemType.SEG2, np.array([[0, 1]]), np.zeros((2, 2)))


def test_group_elem_rejects_a_node_without_coordinates():
    with pytest.raises(AssertionError):
        GroupElemFactory.create(ElemType.SEG2, np.array([[0, 2]]), np.zeros((2, 3)))


def test_group_elem__init_matrix_drops_the_cached_matrices():
    group_elem = reference_element(ElemType.QUAD4)
    jacobian = group_elem.get_jacobian(MatrixType.RIGI)
    assert group_elem.get_jacobian(MatrixType.RIGI) is jacobian

    group_elem._init_matrix()

    assert group_elem.get_jacobian(MatrixType.RIGI) is not jacobian


def test_group_elem_gmsh_id_is_the_gmsh_element_number(subtests):
    for elem_type, gmsh_id in [
        (ElemType.POINT, 15),
        (ElemType.SEG2, 1),
        (ElemType.TRI3, 2),
        (ElemType.HEXA27, 12),
    ]:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = reference_element(elem_type)

            assert group_elem.gmsh_id == gmsh_id


def test_group_elem_elem_type_is_the_created_type():
    assert reference_element(ElemType.QUAD9).elem_type is ElemType.QUAD9


def test_group_elem_topology_is_the_type_without_its_node_count():
    assert reference_element(ElemType.QUAD9).topology == "QUAD"


def test_group_elem_nnpe_counts_every_entity_node():
    group_elem = reference_element(ElemType.QUAD9)

    assert group_elem.num_nodes_per_element == group_elem.connect.shape[1] == 9
    assert group_elem.num_nodes_per_element == (
        group_elem.num_vertices
        + group_elem.num_edges
        + group_elem.num_faces
        + group_elem.num_volumes
    )


def test_group_elem_dim_is_the_reference_dimension():
    group_elem = reference_element(ElemType.QUAD9)

    assert group_elem.dim == group_elem.get_local_coords().shape[1] == 2


def test_group_elem_order_is_the_polynomial_degree(subtests):
    for elem_type, order in [
        (ElemType.SEG5, 4),
        (ElemType.TRI10, 3),
        (ElemType.QUAD8, 2),
        (ElemType.HEXA8, 1),
    ]:
        with subtests.test(elem_type=str(elem_type)):
            assert reference_element(elem_type).order == order


def test_group_elem_in_dim_reads_the_coordinates(subtests):
    for coord, in_dim in [
        ([(0, 0, 0), (1, 0, 0)], 1),
        ([(0, 0, 0), (1, 1, 0)], 2),
        ([(0, 0, 0), (1, 0, 1)], 3),
    ]:
        with subtests.test(inDim=in_dim):
            assert _segments(coord).in_dim == in_dim


def test_group_elem_in_dim_of_a_volume_or_an_empty_group():
    empty = _empty_tri3()

    assert reference_element(ElemType.TETRA4, b=(0, 0, 0)).in_dim == 3
    assert empty.in_dim == 2


def test_group_elem_ne_counts_the_connect_rows():
    assert _segments([(0, 0, 0), (1, 0, 0), (2, 0, 0)]).num_elements == 2


def test_group_elem_nodes_are_the_used_ones_sorted():
    connect = np.array([[4, 2]])
    group_elem = GroupElemFactory.create(ElemType.SEG2, connect, np.zeros((5, 3)))

    assert np.array_equal(group_elem.nodes, [2, 4])
    assert group_elem.nodes.size == 2 and group_elem.num_nodes == 5


def test_group_elem__nodes_idx_gives_the_coord_row_of_each_node():
    connect = np.array([[4, 2]])
    group_elem = GroupElemFactory.create(ElemType.SEG2, connect, np.zeros((5, 3)))

    assert np.array_equal(group_elem._nodes_idx[[2, 4]], [0, 1])


def test_group_elem__nodes_idx_is_read_only():
    group_elem = _segments([(0, 0, 0), (1, 0, 0), (2, 0, 0)])

    with pytest.raises(AttributeError):
        group_elem._nodes_idx = np.arange(3)  # type: ignore [misc]
    for group in (group_elem, pickle.loads(pickle.dumps(group_elem))):
        with pytest.raises(ValueError):
            group._nodes_idx[0] = 1


def test_group_elem_elements_are_the_connect_rows():
    group_elem = _segments([(0, 0, 0), (1, 0, 0), (2, 0, 0)])

    assert np.array_equal(group_elem.elements, [0, 1])


def test_group_elem_nn_counts_the_mesh_coordinates():
    connect = np.array([[3, 1]])

    assert (
        GroupElemFactory.create(ElemType.SEG2, connect, np.zeros((6, 3))).num_nodes == 6
    )


def test_group_elem_coord_holds_the_used_nodes_and_is_set_from_the_mesh():
    coord = np.arange(12.0).reshape(4, 3)
    group_elem = GroupElemFactory.create(ElemType.SEG2, np.array([[3, 1]]), coord)
    assert np.array_equal(group_elem.coord, coord[[1, 3]])
    length = group_elem.length

    group_elem.coord = 2 * coord

    assert np.array_equal(group_elem.coord, 2 * coord[[1, 3]])
    assert rel_error(group_elem.length, 2 * length) < 1e-12
    with pytest.raises(AssertionError):
        group_elem.coord = coord[:2]


def test_group_elem_nvertex_counts_the_corners():
    assert reference_element(ElemType.QUAD9).num_vertices == 4


def test_group_elem_nedge_counts_the_edge_nodes(subtests):
    for elem_type, num_edges in [
        (ElemType.SEG4, 2),
        (ElemType.TRI6, 3),
        (ElemType.TRI15, 9),
        (ElemType.HEXA20, 12),
    ]:
        with subtests.test(elem_type=str(elem_type)):
            assert reference_element(elem_type).num_edges == num_edges


def test_group_elem_nface_counts_the_face_nodes(subtests):
    for elem_type, num_faces in [
        (ElemType.TRI6, 0),
        (ElemType.TRI10, 1),
        (ElemType.QUAD9, 1),
        (ElemType.HEXA27, 6),
    ]:
        with subtests.test(elem_type=str(elem_type)):
            assert reference_element(elem_type).num_faces == num_faces


def test_group_elem_nvolume_counts_the_volume_nodes(subtests):
    for elem_type, num_volumes in [
        (ElemType.HEXA20, 0),
        (ElemType.HEXA27, 1),
        (ElemType.PRISM18, 0),
    ]:
        with subtests.test(elem_type=str(elem_type)):
            assert reference_element(elem_type).num_volumes == num_volumes


def test_group_elem_connect_is_a_copy():
    group_elem = _segments([(0, 0, 0), (1, 0, 0)])

    group_elem.connect[:] = -1

    assert np.array_equal(group_elem.connect, [[0, 1]])


# ----------------------------------------------------------------------------
# partition
# ----------------------------------------------------------------------------


def _partitioned(rank: int = 1):
    """Segments of length 1, 10, 100, 1000, rows of global elements [1, 2, 3, 5] owned by ranks [1, 0, 1, 1], on rank `rank`."""
    group_elem = _segments([(x, 0, 0) for x in (0, 1, 11, 111, 1111)])
    global_nodes = np.array([2, 3, 4, 6, 7])
    group_elem._set_partition(
        np.array([1, 2, 3, 5]),
        np.array([1, 0, 1, 1]),
        global_nodes,
        np.array([0, 1, 1, 1, 1]),
        rank,
    )
    return group_elem


def test_group_elem_partition_of_a_serial_group_owns_everything():
    group_elem = _segments([(i, 0, 0) for i in range(4)])

    assert group_elem.rank == 0 and not group_elem.is_partitioned
    assert np.array_equal(group_elem._global_elements, group_elem.elements)
    assert np.array_equal(owned_elements(group_elem), group_elem.elements)
    assert group_elem._element_owners is None
    assert group_elem._global_nodes is None and group_elem._node_owners is None


def test_group_elem__set_partition_owns_the_elements_of_its_rank():
    group_elem = _partitioned()

    assert group_elem.rank == 1
    assert np.array_equal(group_elem._global_elements, [1, 2, 3, 5])
    assert np.array_equal(owned_elements(group_elem), [0, 2, 3])
    mesh = Mesh({ElemType.SEG2: group_elem})
    assert mesh.length == pytest.approx(1101)


def test_group_elem__set_partition_locks_the_node_arrays():
    group_elem = _partitioned()

    with pytest.raises(ValueError):
        group_elem._global_nodes[0] = 0  # type: ignore [index]
    with pytest.raises(ValueError):
        group_elem._node_owners[0] = 0  # type: ignore [index]


def test_group_elem__set_partition_needs_sorted_global_ids():
    group_elem = _segments([(i, 0, 0) for i in range(3)])

    with pytest.raises(AssertionError, match="sorted"):
        group_elem._set_partition(np.array([2, 1]), np.zeros(2, int), None, None)


def test_group_elem__global_elements_of_an_empty_group_stays_int():
    group_elem = _empty_tri3()

    global_elements = group_elem._global_elements

    assert global_elements.size == 0 == group_elem.num_elements
    assert global_elements.dtype.kind == "i"


def test_group_elem_pickled_loads_detached():
    group_elem = _partitioned()
    group_elem.is_partitioned = True

    loaded = pickle.loads(pickle.dumps(group_elem))

    assert group_elem.is_partitioned and not loaded.is_partitioned
    assert np.array_equal(owned_elements(loaded), owned_elements(group_elem))
    assert not loaded._global_nodes.flags.writeable  # type: ignore [union-attr]


def test_group_elem_deep_copy_stays_partitioned():
    group_elem = _partitioned()
    group_elem.is_partitioned = True

    copied = copy.deepcopy(group_elem)

    assert copied.is_partitioned
    assert not copied._global_nodes.flags.writeable  # type: ignore [union-attr]


# ----------------------------------------------------------------------------
# assembly
# ----------------------------------------------------------------------------


def test_group_elem_get_connectivity_counts_the_elements_of_each_node():
    group_elem = _segments([(i, 0, 0) for i in range(4)])

    connect_n_e = group_elem.get_connectivity_matrix()

    assert connect_n_e.shape == (4, 3)
    assert np.array_equal(connect_n_e @ np.ones(3), [1, 2, 2, 1])


def test_group_elem_get_assembly_interleaves_the_dofs_of_each_node(
    mesh_of: MeshOf, subtests
):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = _main(mesh_of(elem_type))
            connect = group_elem.connect

            assembly_e = group_elem.get_assembly(3)

            assert np.array_equal(assembly_e[:, 0::3], 3 * connect)
            assert np.array_equal(assembly_e[:, 2::3], 3 * connect + 2)


def test_group_elem__get_assembly_takes_any_connect():
    assembly_e = _GroupElem._get_assembly(np.array([[2, 0]]), 2)

    assert np.array_equal(assembly_e, [[4, 5, 0, 1]])


def test_group_elem_get_rows_repeats_each_dof_along_the_row(mesh_of: MeshOf, subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = _main(mesh_of(elem_type))
            assembly_e = group_elem.get_assembly(2)
            ndof = assembly_e.shape[1]

            rows_e = group_elem.get_rows(2).reshape(-1, ndof, ndof)

            expected = np.repeat(assembly_e[:, :, None], ndof, axis=2)
            assert np.array_equal(rows_e, expected)


def test_group_elem_get_columns_repeats_the_dofs_down_the_column(
    mesh_of: MeshOf, subtests
):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = _main(mesh_of(elem_type))
            assembly_e = group_elem.get_assembly(2)
            ndof = assembly_e.shape[1]

            columns_e = group_elem.get_columns(2).reshape(-1, ndof, ndof)

            expected = np.repeat(assembly_e[:, None, :], ndof, axis=1)
            assert np.array_equal(columns_e, expected)


def test_group_elem_get_rows_and_get_columns_of_an_empty_group():
    group_elem = _empty_tri3()

    assert group_elem.get_rows(2).shape == group_elem.get_columns(2).shape == (0, 36)


# ----------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------


def test_group_elem__get_basis_transformation_matrix_of_a_segment_is_orthonormal_along_it(
    subtests,
):
    for name, coord in {
        "x axis": [(0, 0, 0), (1, 0, 0)],
        "plane": [(0, 0, 0), (1, 2, 0)],
        "space": [(0, 0, 0), (1, 2, 3)],
        "space along x": [(0, 0, 0), (2, 0, 0), (2, 0, 3)],
    }.items():
        with subtests.test(coord=name):
            group_elem = _segments(coord)

            P_e = group_elem._get_basis_transformation_matrix()

            identity = np.broadcast_to(np.eye(3), P_e.shape)
            assert rel_error(np.swapaxes(P_e, 1, 2) @ P_e, identity) < 1e-12
            tangents = np.diff(np.asarray(coord, dtype=float), axis=0)
            tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
            assert rel_error(P_e[:, :, 0], tangents) < 1e-12


def test_group_elem__get_basis_transformation_matrix_of_a_face_has_k_normal_to_it(
    subtests,
):
    """A face in the plane x + y + z = cst: k = ±(1, 1, 1)/√3."""
    A = np.array([[1, 0], [0, 1], [-1, -1]])
    for elem_type in ElemType.get_list_elem_type(2):
        with subtests.test(elem_type=str(elem_type)):
            group_elem = reference_element(elem_type, A)

            P_e = group_elem._get_basis_transformation_matrix(
                np.ones((group_elem.num_nodes, 3))
            )

            assert rel_error(np.swapaxes(P_e, 1, 2) @ P_e, np.eye(3)[None]) < 1e-12
            assert rel_error(np.abs(P_e[0, :, 2]), np.ones(3) / np.sqrt(3)) < 1e-12


def test_group_elem__get_basis_transformation_matrix_of_a_point_or_volume_is_the_global_frame(
    subtests,
):
    for elem_type in [ElemType.POINT, ElemType.HEXA8]:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = reference_element(elem_type)

            assert np.array_equal(
                group_elem._get_basis_transformation_matrix(), np.eye(3)[None]
            )


def _enclosed_measure(mesh: Mesh, displacement: np.ndarray | None = None) -> float:
    """Measure enclosed by the in_dim - 1 groups, from the divergence theorem: ∫ x·n dΓ / in_dim."""
    measure = 0.0
    for group_elem in mesh.get_list_group_elem(mesh.in_dim - 1):
        x_e_q = group_elem.get_quadrature_coordinates(
            MatrixType.MASS, displacement_matrix=displacement
        )
        normal_e_q = group_elem.get_normals(
            MatrixType.MASS, displacement, normalize=False
        )
        weight_e_q = FeArray.from_quadrature_values(
            group_elem.get_quadrature_weights(MatrixType.MASS), group_elem.num_elements
        )
        measure += float((x_e_q.dot(normal_e_q) * weight_e_q).integrate().sum())
    return measure / mesh.in_dim


# a flat-sided contour and a curved one, built per case: meshing mutates a geometry
CONTOURS = {
    "Points": lambda: Points([(0, 0), (2, 0), (2, 1), (0, 1)], 1 / 3),
    "Circle": lambda: Circle((1, 0.5), 2, 0.5),
}


def test_group_elem_get_normals_enclose_the_area(subtests):
    """1D normals point inward on a counterclockwise contour."""
    for elem_type in ElemType.get_list_elem_type(2):
        for is_organised in [True, False]:
            for name, make_contour in CONTOURS.items():
                with subtests.test(
                    elem_type=str(elem_type), is_organised=is_organised, contour=name
                ):
                    contour = make_contour()
                    mesh = contour.create_mesh_2d(
                        [], elem_type, is_organised=is_organised
                    )
                    mesh.rotate(30, direction=(0, 0, 1))
                    mesh.translate(-1, 2)

                    assert rel_error(-_enclosed_measure(mesh), mesh.area) < 1e-13


def test_group_elem_get_normals_enclose_the_volume(subtests):
    for elem_type in ElemType.get_list_elem_type(3):
        for extrude in [(0, 0, 1), (0, 0, -1)]:
            for name, make_contour in CONTOURS.items():
                with subtests.test(
                    elem_type=str(elem_type), extrude=extrude, contour=name
                ):
                    contour = make_contour()
                    mesh = contour.create_mesh_extrusion(
                        [], extrude, [3], elem_type, is_organised=True
                    )
                    mesh.rotate(45, direction=(1, 0, 0))
                    mesh.rotate(45, direction=(0, 1, 0))
                    mesh.translate(-1, 2, 3)

                    assert rel_error(_enclosed_measure(mesh), mesh.volume) < 1e-13


def test_group_elem_get_normals_follow_the_displacement(subtests):
    """Stretching x by 2 doubles the enclosed volume, read on the deformed configuration."""
    for elem_type in ElemType.get_list_elem_type(3):
        with subtests.test(elem_type=str(elem_type)):
            mesh = element_mesh(3, elem_type, layers=2)
            displacement = np.zeros_like(mesh.coord)
            displacement[:, 0] = mesh.coord[:, 0]

            assert rel_error(_enclosed_measure(mesh, displacement), 2.0) < 1e-12
            unit_e_q = mesh.get_list_group_elem(2)[0].get_normals(MatrixType.MASS)
            norms = np.linalg.norm(np.asarray(unit_e_q), axis=-1)
            assert rel_error(norms, 1.0) < 1e-12


def test_group_elem_get_normals_rejects_a_volume():
    with pytest.raises(AssertionError):
        reference_element(ElemType.HEXA8).get_normals(MatrixType.MASS)


def test_group_elem__get_gap_and_normal_measures_along_the_outward_normal(subtests):
    """Points pushed off the circle by t along the outward normal sit at gap t."""
    for elem_type in ElemType.get_list_elem_type(1):
        with subtests.test(elem_type=str(elem_type)):
            circle = Circle((1, 2), 2, 0.4)
            mesh = circle.create_mesh_2d(
                [], ElemType.TRI3 if elem_type == ElemType.SEG2 else ElemType.TRI6
            )
            surface = mesh.get_list_group_elem(1)[0]
            samples_e_q = surface.get_quadrature_coordinates(MatrixType.MASS)
            outward_e_q = np.asarray(samples_e_q) - [1, 2, 0]
            outward_e_q /= np.linalg.norm(outward_e_q, axis=-1, keepdims=True)

            for t in [0.1, -0.05]:
                normal_e_q = surface._get_gap_and_normal(samples_e_q)[1]
                x_e_q = samples_e_q + t * normal_e_q
                gap_e_q, _ = surface._get_gap_and_normal(
                    x_e_q, coord=np.array([1, 2, 0])
                )

                assert rel_error(gap_e_q, t) < 1e-12
            # the normals point away from the center
            assert np.all(np.einsum("eqi,eqi->eq", normal_e_q, outward_e_q) > 0.9)


def test_group_elem__get_gap_and_normal_on_a_patch():
    domain = Domain((0, 0), (2, 1), 0.5)
    mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    surface = mesh.get_list_group_elem(1)[0]
    bottom = surface.get_elements_tag("L0")
    x_e_q = FeArray.asfearray(np.array([[[0.6, -0.3, 0.0]]]))

    gap_e_q, normal_e_q = surface._get_gap_and_normal(x_e_q, bottom)

    assert rel_error(gap_e_q, 0.3) < 1e-12
    assert rel_error(normal_e_q, np.array([[[0, -1, 0]]]), scale=1.0) < 1e-12


def test_group_elem_integrate_e_integrates_x_over_the_mesh(mesh_of: MeshOf, subtests):
    """∫ x dΩ = measure · x̄."""
    for elem_type in ALL:
        for matrix_type in [MatrixType.RIGI, MatrixType.MASS]:
            with subtests.test(elem_type=str(elem_type), matrix_type=matrix_type):
                group_elem = _main(mesh_of(elem_type))
                dim = group_elem.dim

                values_e = group_elem.integrate_over_elements(
                    lambda x, y, z: x, matrix_type
                )

                assert values_e.shape == (group_elem.num_elements,)
                assert (
                    rel_error(values_e.sum(), MEASURES[dim] * CENTERS[dim][0]) < 1e-12
                )
                assert (
                    rel_error(group_elem.integrate_over_elements().sum(), MEASURES[dim])
                    < 1e-12
                )


def test_group_elem_length_e_sums_to_length(mesh_of: MeshOf, subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            mesh = mesh_of(elem_type)
            group_elem = mesh.get_list_group_elem(1)[0]
            if mesh.dim == 1:
                assert rel_error(group_elem.length, 1.0) < 1e-12
            assert (
                rel_error(group_elem.element_lengths.sum(), group_elem.length) < 1e-12
            )
            assert _main(mesh).element_lengths is None or mesh.dim == 1


def test_group_elem_length_is_none_off_lines():
    assert reference_element(ElemType.QUAD9).length is None


def test_group_elem_area_e_sums_to_area(mesh_of: MeshOf, subtests):
    for elem_type in ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(3):
        with subtests.test(elem_type=str(elem_type)):
            mesh = mesh_of(elem_type)
            group_elem = mesh.get_list_group_elem(2)[0]
            if mesh.dim == 2:
                assert rel_error(group_elem.area, 2.0) < 1e-12
            assert rel_error(group_elem.element_areas.sum(), group_elem.area) < 1e-12


def test_group_elem_area_is_none_off_surfaces():
    group_elem = reference_element(ElemType.SEG3)

    assert group_elem.area is None
    assert group_elem.element_areas is None


def test_group_elem_volume_e_sums_to_volume(mesh_of: MeshOf, subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = _main(mesh_of(elem_type))
            if group_elem.dim != 3:
                assert group_elem.element_volumes is None
            else:
                assert (
                    rel_error(group_elem.element_volumes.sum(), group_elem.volume)
                    < 1e-12
                )


def test_group_elem_volume_is_the_box_volume(mesh_of: MeshOf, subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = _main(mesh_of(elem_type))

            if group_elem.dim == 3:
                assert rel_error(group_elem.volume, 4.0) < 1e-12
            else:
                assert group_elem.volume is None


def test_group_elem_center_is_the_barycenter(mesh_of: MeshOf, subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = _main(mesh_of(elem_type))

            center = CENTERS[group_elem.dim]
            assert rel_error(group_elem.center, center, scale=1.0) < 1e-12


def test_group_elem_origin_is_the_first_node(subtests):
    """POINT overrides it."""
    for group_elem in [reference_element(ElemType.QUAD9), _point()]:
        with subtests.test(elem_type=str(group_elem.elem_type)):
            first = group_elem.get_local_coords()[0]

            assert np.array_equal(
                np.broadcast_to(group_elem.origin, first.shape), first
            )


def test_group_elem_triangles_tile_the_reference_element(subtests):
    for elem_type in ElemType.get_list_elem_type(2):
        with subtests.test(elem_type=str(elem_type)):
            group_elem = reference_element(elem_type)
            local = group_elem.get_local_coords()

            a, b, c = (
                local[np.asarray(group_elem.triangles).reshape(-1, 3)[:, i]]
                for i in range(3)
            )
            u, v = b - a, c - a
            areas = (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 2

            assert np.all(areas > 0)
            reference = REFERENCE_MEASURES[elem_type.topology]
            assert rel_error(areas.sum(), reference) < 1e-12


def test_group_elem_segments_join_two_vertices_through_the_edge_nodes(subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = reference_element(elem_type)
            local = group_elem.get_local_coords()
            segments = np.asarray(group_elem.segments)

            assert np.all(segments[:, [0, -1]] < group_elem.num_vertices)
            for segment in segments:
                start, end = local[segment[0]], local[segment[-1]]
                t = np.linspace(0, 1, segment.size)[:, None]
                expected = start + t * (end - start)
                assert rel_error(local[segment], expected, scale=1.0) < 1e-12


def test_group_elem_segments_of_a_point_is_none():
    group_elem = _point()

    assert group_elem.segments is None


def test_group_elem_edges_put_the_vertices_first(subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = reference_element(elem_type)
            segments = np.asarray(group_elem.segments)

            edges = group_elem.edges

            assert np.array_equal(edges[:, :2], segments[:, [0, -1]])
            assert np.array_equal(edges[:, 2:], segments[:, 1:-1])


def _face_normal(local: np.ndarray, face) -> np.ndarray:
    """Normal of the face through its first three nodes, its vertices."""
    a, b, c = local[list(face[:3])]
    return np.cross(b - a, c - a)


def _polygon_normal(local: np.ndarray, contour) -> np.ndarray:
    """Newell normal of the closed polygon through `contour`, whatever its edge nodes."""
    points = local[list(contour)]
    return np.cross(points, np.roll(points, -1, axis=0)).sum(0) / 2


def test_group_elem_surfaces_of_a_volume_point_outward(subtests):
    for elem_type in ElemType.get_list_elem_type(3):
        with subtests.test(elem_type=str(elem_type)):
            group_elem = reference_element(elem_type)
            local = group_elem.get_local_coords()
            centroid = local.mean(0)

            for surface in group_elem.surfaces:
                normal = _polygon_normal(local, surface)
                assert np.dot(normal, centroid - local[surface[0]]) < 0


def test_group_elem_surfaces_of_a_line_or_face_go_around_its_contour(subtests):
    for elem_type in ElemType.get_list_elem_type(1) + ElemType.get_list_elem_type(2):
        with subtests.test(elem_type=str(elem_type)):
            group_elem = reference_element(elem_type)

            surface = np.asarray(group_elem.surfaces).ravel()

            if group_elem.dim == 1:
                assert np.array_equal(surface, group_elem.segments[0])
            else:
                assert surface[0] == surface[-1]
                edges = sorted(group_elem.segments[:, :-1].ravel())
                assert sorted(surface[:-1]) == edges


def test_group_elem_faces_of_a_volume_point_outward(subtests):
    for elem_type in ElemType.get_list_elem_type(3):
        with subtests.test(elem_type=str(elem_type)):
            group_elem = reference_element(elem_type)
            local = group_elem.get_local_coords()
            centroid = local.mean(0)

            for face in group_elem.faces:
                normal = _face_normal(local, face)
                assert np.dot(normal, centroid - local[face[0]]) < 0


def test_group_elem_faces_of_a_face_start_counterclockwise(subtests):
    for elem_type in ElemType.get_list_elem_type(2):
        with subtests.test(elem_type=str(elem_type)):
            group_elem = reference_element(elem_type)
            local = np.pad(group_elem.get_local_coords(), ((0, 0), (0, 1)))

            assert sorted(group_elem.faces) == list(
                range(group_elem.num_nodes_per_element)
            )
            assert _face_normal(local, group_elem.faces)[2] > 0


def test_group_elem_faces_of_a_line_is_empty():
    assert reference_element(ElemType.SEG3).faces.size == 0


def test_group_elem_get_local_coords_lie_in_the_reference_element(subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            local = reference_element(elem_type).get_local_coords()

            quadrature = Quadrature(elem_type, MatrixType.MASS).coord
            low = np.minimum(local.min(0), quadrature.min(0))
            high = np.maximum(local.max(0), quadrature.max(0))
            assert np.array_equal(low, local.min(0))
            assert np.array_equal(high, local.max(0))
            assert len({tuple(xi) for xi in local}) == local.shape[0]


# ----------------------------------------------------------------------------
# Quadrature
# ----------------------------------------------------------------------------


def test_group_elem_get_quadrature_is_the_rule_of_the_element(subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            quadrature = reference_element(elem_type).get_quadrature(MatrixType.RIGI)

            assert np.array_equal(
                quadrature.coord, Quadrature(elem_type, MatrixType.RIGI).coord
            )


def test_group_elem_get_quadrature_weights_sum_to_the_reference_measure(subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            weights = reference_element(elem_type).get_quadrature_weights(
                MatrixType.MASS
            )

            reference = REFERENCE_MEASURES[elem_type.topology]
            assert rel_error(weights.sum(), reference) < 1e-12


def test_group_elem_get_quadrature_coordinates_maps_the_rule_affinely(subtests):
    """x = A ξ + b at every quadrature point, displaced by `displacement_matrix` if given."""
    b = np.array([1.0, -2.0, 3.0])
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            dim = reference_element(elem_type).dim
            A = np.random.default_rng(dim).random((3, dim)) + np.eye(3)[:, :dim]
            group_elem = reference_element(elem_type, A, b)
            xi_q = group_elem.get_quadrature(MatrixType.MASS).coord

            x_e_q = group_elem.get_quadrature_coordinates(MatrixType.MASS)
            moved_e_q = group_elem.get_quadrature_coordinates(
                MatrixType.MASS, displacement_matrix=np.ones((group_elem.num_nodes, 3))
            )
            first_e_q = group_elem.get_quadrature_coordinates(
                MatrixType.MASS, np.array([0])
            )

            assert rel_error(np.asarray(x_e_q)[0], xi_q @ A.T + b) < 1e-12
            assert rel_error(moved_e_q - x_e_q, 1.0) < 1e-12
            assert np.array_equal(first_e_q, x_e_q)


def test_group_elem_interpolate_e_q_is_exact_on_an_affine_field(
    mesh_of: MeshOf, subtests
):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            mesh = mesh_of(elem_type)
            group_elem = _main(mesh)
            coord = mesh.coord
            x_e_q = np.asarray(group_elem.get_quadrature_coordinates(MatrixType.RIGI))

            scalar_e_q = group_elem.interpolate_at_quadrature_points(
                1 + coord @ [1, 2, 3]
            )
            vector_e_q = group_elem.interpolate_at_quadrature_points(
                coord[:, :2].ravel()
            )

            assert rel_error(scalar_e_q, 1 + x_e_q @ [1, 2, 3]) < 1e-12
            vector = np.asarray(vector_e_q)
            assert rel_error(vector, x_e_q[..., :2], scale=1.0) < 1e-12


# ----------------------------------------------------------------------------
# isoparametric mapping
# ----------------------------------------------------------------------------

AFFINE = {
    1: np.array([[2.0], [0], [0]]),
    2: np.array([[2.0, 1], [0.5, 3], [0, 0]]),
    3: np.array([[2.0, 1, 0], [0.5, 3, 0], [0, 1, -4]]),
}


def _affine(elem_type: ElemType) -> tuple[_GroupElem, np.ndarray]:
    dim = reference_element(elem_type).dim
    A = AFFINE[dim]
    return reference_element(elem_type, A, b=(1, 2, 0)), A[:dim, :dim]


def test_group_elem__get_jacobian_is_the_transposed_affine_map(subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem, A = _affine(elem_type)

            J_e_q = group_elem._get_jacobian_matrix(MatrixType.RIGI)

            expected = np.broadcast_to(A.T, J_e_q.shape)
            assert rel_error(J_e_q, expected) < 1e-12


def test_group_elem__get_jacobian_of_a_face_in_space_keeps_its_area(subtests):
    """A unit-jacobian face rotated out of the plane."""
    c, s = np.cos(0.3), np.sin(0.3)
    R = np.array([[1, 0], [0, c], [0, s]])
    for elem_type in ElemType.get_list_elem_type(2):
        with subtests.test(elem_type=str(elem_type)):
            group_elem = reference_element(elem_type, R)

            jacobian_e_q = group_elem.get_jacobian(MatrixType.RIGI)

            assert group_elem.in_dim == 3
            assert rel_error(jacobian_e_q, 1.0) < 1e-12


def test_group_elem__get_jacobian_of_a_point_is_none():
    group_elem = _point()

    assert group_elem._get_jacobian_matrix(MatrixType.RIGI) is None
    assert group_elem.get_jacobian(MatrixType.RIGI) is None
    assert group_elem.get_weighted_jacobian(MatrixType.RIGI) is None
    assert group_elem._get_inverse_jacobian_matrix(MatrixType.RIGI) is None


def test_group_elem_get_jacobian_is_the_determinant_of_the_map(subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem, A = _affine(elem_type)
            det = np.linalg.det(A)

            jacobian_e_q = group_elem.get_jacobian(MatrixType.RIGI)
            signed_e_q = group_elem.get_jacobian(MatrixType.RIGI, absolute_values=False)

            assert rel_error(jacobian_e_q, abs(det)) < 1e-12
            assert rel_error(signed_e_q, det) < 1e-12


def test_group_elem_get_weighted_jacobian_sums_to_the_measure(
    mesh_of: MeshOf, subtests
):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = _main(mesh_of(elem_type))

            wj_e_q = group_elem.get_weighted_jacobian(MatrixType.MASS)

            assert rel_error(wj_e_q.sum(), MEASURES[group_elem.dim]) < 1e-12


def test_group_elem__get_inverse_jacobian_inverts_j(subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem, A = _affine(elem_type)

            invJ_e_q = group_elem._get_inverse_jacobian_matrix(MatrixType.RIGI)

            expected = np.broadcast_to(np.linalg.inv(A.T), invJ_e_q.shape)
            assert rel_error(invJ_e_q, expected) < 1e-12


def _curved(elem_type: ElemType, phi: Callable) -> _GroupElem:
    """One `elem_type` element whose nodes are `phi(ξ)`, ξ its reference coordinates as a (npe, dim) array."""
    xi = reference_element(elem_type).get_local_coords()
    connect = np.arange(xi.shape[0])[np.newaxis]
    return GroupElemFactory.create(elem_type, connect, phi(xi))


def test_group_elem_get_jacobian_of_a_curved_line_or_face_is_its_metric(
    subtests,
):
    """x = (ξ, a(1 - ξ²), 0): |∂x/∂ξ| = √(1 + 4a²ξ²); x = (ξ, η, c(ξ² + η²)): √(1 + 4c²(ξ² + η²))."""
    a = c = 0.3
    for elem_type in ElemType.get_list_elem_type(1) + ElemType.get_list_elem_type(2):
        if reference_element(elem_type).order < 2:
            continue
        with subtests.test(elem_type=str(elem_type)):
            if elem_type in ElemType.get_list_elem_type(1):
                group_elem = _curved(
                    elem_type,
                    lambda xi: np.column_stack(
                        [xi[:, 0], a * (1 - xi[:, 0] ** 2), 0 * xi[:, 0]]
                    ),
                )
                xi_q = group_elem.get_quadrature(MatrixType.RIGI).coord
                expected = np.sqrt(1 + 4 * a**2 * xi_q[:, 0] ** 2)
            else:
                group_elem = _curved(
                    elem_type, lambda xi: np.column_stack([xi, c * (xi**2).sum(1)])
                )
                xi_q = group_elem.get_quadrature(MatrixType.RIGI).coord
                expected = np.sqrt(1 + 4 * c**2 * (xi_q**2).sum(1))

            jacobian_e_q = group_elem.get_jacobian(MatrixType.RIGI)

            assert group_elem.dim < group_elem.in_dim
            assert rel_error(jacobian_e_q[0], expected) < 1e-12


def test_group_elem_get_weighted_jacobian_of_a_circle_converges_at_order_four():
    """The SEG3 boundary of a TRI6 disc: |Σ wJ - 2π| drops ~16× per halving."""
    errors = []
    for mesh_size in [0.4, 0.2]:
        circle = Circle((0, 0), 2, mesh_size)
        mesh = circle.create_mesh_2d([], ElemType.TRI6)
        boundary = mesh.get_list_group_elem(1)[0]
        wj_e_q = boundary.get_weighted_jacobian(MatrixType.MASS)
        errors.append(abs(wj_e_q.sum() - 2 * np.pi))

    assert errors[0] / errors[1] > 12


# ----------------------------------------------------------------------------
# shape functions
# ----------------------------------------------------------------------------


def test_group_elem__eval_functions_evaluates_each_function_at_each_point():
    functions = np.array(
        [[lambda x, y: x, lambda x, y: y], [lambda x, y: x * y, lambda x, y: 1]]
    )
    points = np.array([[1.0, 2.0], [3.0, 4.0]])

    values = _GroupElem._eval_functions(functions, points)

    assert values.shape == (2, 2, 2)
    assert np.array_equal(values[1], [[3, 12], [4, 1]])


def test_group_elem__init_functions_gives_zeros_above_the_element_order(subtests):
    for elem_type in [ElemType.SEG2, ElemType.TRI3, ElemType.TETRA4]:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = reference_element(elem_type)
            point = group_elem.get_local_coords()[:1]

            functions = group_elem._init_functions(2)

            assert functions.shape == (group_elem.num_nodes_per_element, group_elem.dim)
            assert not np.any(_GroupElem._eval_functions(functions, point))
            with pytest.raises(TypeError):
                group_elem._init_functions(1)


def test_group_elem__n_is_the_kronecker_delta_at_the_nodes():
    """N_i(ξ_j) = δ_ij on the reference element."""
    group_elem = reference_element(ElemType.QUAD9)

    values = _GroupElem._eval_functions(
        group_elem._get_shape_functions(), group_elem.get_local_coords()
    )

    assert rel_error(values[:, 0], np.eye(group_elem.num_nodes_per_element)) < 1e-12


def test_group_elem_get_shape_functions_is_a_partition_of_unity():
    N_q = reference_element(ElemType.QUAD9).get_shape_functions(MatrixType.MASS)

    assert rel_error(N_q.sum(-1), 1.0) < 1e-12


def test_group_elem_get_shape_functions_matrix_is_block_diagonal(subtests):
    group_elem = reference_element(ElemType.TRI6)
    N_q = group_elem.get_shape_functions(MatrixType.MASS)
    for repeat in [1, 2, 3]:
        with subtests.test(repeat=repeat):
            N_rep = group_elem.get_shape_functions_matrix(MatrixType.MASS, repeat)

            assert N_rep.shape == (
                N_q.shape[0],
                repeat,
                repeat * group_elem.num_nodes_per_element,
            )
            for r in range(repeat):
                assert np.array_equal(N_rep[:, r, r::repeat], N_q[:, 0])
                others = np.delete(
                    N_rep[:, r], np.arange(r, N_rep.shape[2], repeat), axis=1
                )
                assert not np.any(others)


def test_group_elem_get_shape_functions_matrix_of_a_point_is_none():
    group_elem = _point()

    assert group_elem.get_shape_functions_matrix(MatrixType.MASS, 2) is None


def test_group_elem__shape_gradients_sums_to_zero_at_the_nodes():
    group_elem = reference_element(ElemType.QUAD9)

    dN_n = _GroupElem._eval_functions(
        group_elem._get_shape_derivatives(1), group_elem.get_local_coords()
    )

    assert np.abs(dN_n.sum(-1)).max() < 1e-12


def test_group_elem_get_reference_shape_derivatives_of_order_1_sums_to_zero():
    dN_q = reference_element(ElemType.QUAD9).get_reference_shape_derivatives(
        MatrixType.MASS, 1
    )

    assert np.abs(dN_q.sum(-1)).max() < 1e-12


def test_group_elem_get_shape_derivatives_of_order_1_differentiates_the_coordinates_to_the_identity(
    mesh_of: MeshOf, subtests
):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            mesh = mesh_of(elem_type)
            group_elem = _main(mesh)
            dim = group_elem.dim
            coord_e = mesh.coord[group_elem.connect][..., :dim]

            dN_e_q = group_elem.get_shape_derivatives(MatrixType.RIGI, 1)

            gradient = np.einsum("eqdn,enj->eqdj", dN_e_q, coord_e)
            identity = np.broadcast_to(np.eye(dim), gradient.shape)
            assert rel_error(gradient, identity, scale=1.0) < 1e-10


def test_group_elem__shape_hessians_sums_to_zero_at_the_nodes():
    group_elem = reference_element(ElemType.QUAD9)

    ddN_n = _GroupElem._eval_functions(
        group_elem._get_shape_derivatives(2), group_elem.get_local_coords()
    )

    assert np.abs(ddN_n.sum(-1)).max() < 1e-10


def test_group_elem_get_reference_shape_derivatives_of_order_2_sums_to_zero():
    ddN_q = reference_element(ElemType.QUAD9).get_reference_shape_derivatives(
        MatrixType.MASS, 2
    )

    assert np.abs(ddN_q.sum(-1)).max() < 1e-10


def _assert_second_derivative_of_x2(group_elem: _GroupElem) -> None:
    """∂²(x²)/∂x² = 2 at every point, 0 in the other second derivatives."""
    x_n = group_elem.coord[:, 0]

    values = group_elem.get_shape_derivatives(MatrixType.MASS, 2) @ x_n**2

    expected = np.zeros(group_elem.dim)
    expected[0] = 2
    expected = np.broadcast_to(expected, values.shape)
    assert rel_error(values, expected, scale=2.0) < 1e-10


def test_group_elem_get_shape_derivatives_of_order_2_differentiates_a_square_twice(
    subtests,
):
    """∂²(x²)/∂x² = 2 on an axis-aligned element twice the reference size; x² needs order ≥ 2."""
    for elem_type in [e for e in ALL if reference_element(e).order >= 2]:
        with subtests.test(elem_type=str(elem_type)):
            dim = reference_element(elem_type).dim
            group_elem = reference_element(elem_type, 2 * np.eye(3)[:, :dim], (1, 2, 3))

            _assert_second_derivative_of_x2(group_elem)


def test_group_elem_get_shape_derivatives_of_order_2_differentiates_a_square_on_a_rotated_element(
    subtests,
):
    """∂²(x²)/∂x² = 2 once the reference axes are rotated, which needs the mixed derivatives."""
    for elem_type in ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(3):
        if reference_element(elem_type).order < 2:
            continue
        with subtests.test(elem_type=str(elem_type)):
            dim = reference_element(elem_type).dim
            cos, sin = np.cos(0.5), np.sin(0.5)
            R = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
            group_elem = reference_element(elem_type, 2 * R[:, :dim], (1, 2, 0))

            _assert_second_derivative_of_x2(group_elem)


def test_group_elem_get_shape_derivatives_of_order_2_of_the_coordinates_vanishes_on_a_curved_element(
    subtests,
):
    """x interpolates itself on a curved element, so ∂²x/∂x² = 0 once the curvature term ∂²x/∂ξ² is in."""
    for elem_type in ALL:
        if reference_element(elem_type).order < 2:
            continue
        with subtests.test(elem_type=str(elem_type)):
            dim = reference_element(elem_type).dim
            A = AFFINE[dim]

            def phi(xi: np.ndarray) -> np.ndarray:
                x = xi @ A.T
                x[:, 0] += 0.2 * xi[:, 0] * xi[:, -1] + 0.1 * xi[:, 0] ** 2
                return x

            group_elem = _curved(elem_type, phi)

            ddN_e_q = group_elem.get_shape_derivatives(MatrixType.MASS, 2)

            values = ddN_e_q @ group_elem.coord[:, :dim]
            assert np.abs(values).max() < 1e-10


def test_group_elem__shape_derivatives_of_order_3_sum_to_zero_at_the_nodes():
    group_elem = reference_element(ElemType.QUAD9)

    dddN_n = _GroupElem._eval_functions(
        group_elem._get_shape_derivatives(3), group_elem.get_local_coords()
    )

    assert np.abs(dddN_n.sum(-1)).max() < 1e-9


def test_group_elem_get_reference_shape_derivatives_of_order_3_sums_to_zero():
    dddN_q = reference_element(ElemType.QUAD9).get_reference_shape_derivatives(
        MatrixType.MASS, 3
    )

    assert np.abs(dddN_q.sum(-1)).max() < 1e-9


def test_group_elem__shape_derivatives_of_order_4_sum_to_zero_at_the_nodes():
    group_elem = reference_element(ElemType.QUAD9)

    ddddN_n = _GroupElem._eval_functions(
        group_elem._get_shape_derivatives(4), group_elem.get_local_coords()
    )

    assert np.abs(ddddN_n.sum(-1)).max() < 1e-9


def test_group_elem_get_reference_shape_derivatives_of_order_4_sums_to_zero():
    ddddN_q = reference_element(ElemType.QUAD9).get_reference_shape_derivatives(
        MatrixType.MASS, 4
    )

    assert np.abs(ddddN_q.sum(-1)).max() < 1e-9


def test_group_elem_get_shape_functions_and_derivatives_of_a_point_are_none(
    subtests,
):
    group_elem = GroupElemFactory.create(
        ElemType.POINT, np.array([[0], [1]]), np.array([[0.0, 0, 0], [1, 0, 0]])
    )
    assert group_elem.get_shape_functions(MatrixType.RIGI) is None
    for order in [1, 2, 3, 4]:
        with subtests.test(order=order):
            assert (
                group_elem.get_reference_shape_derivatives(MatrixType.RIGI, order)
                is None
            )


def test_group_elem_get_shape_derivatives_rejects_an_order_outside_1_to_2(subtests):
    group_elem = reference_element(ElemType.QUAD9)
    for order in [0, 3, 4]:
        with subtests.test(order=order):
            with pytest.raises(ValueError, match="order must be 1 or 2"):
                group_elem.get_shape_derivatives(MatrixType.MASS, order)


def test_group_elem_get_reference_shape_derivatives_rejects_an_order_outside_1_to_4(
    subtests,
):
    group_elem = reference_element(ElemType.QUAD9)
    for order in [0, 5, -1]:
        with subtests.test(order=order):
            with pytest.raises(ValueError, match="order must be 1, 2, 3 or 4"):
                group_elem.get_reference_shape_derivatives(MatrixType.MASS, order)
            with pytest.raises(ValueError, match="order must be 1, 2, 3 or 4"):
                group_elem._get_shape_derivatives(order)


# ----------------------------------------------------------------------------
# finite element matrices
# ----------------------------------------------------------------------------

DIM_2_3 = ElemType.get_list_elem_type(2) + ElemType.get_list_elem_type(3)


def _strain(dim: int) -> np.ndarray:
    E = np.array([[1.0, 0.2, -0.3], [0.2, -0.5, 0.4], [-0.3, 0.4, 2.0]])
    return E[:dim, :dim]


def _affine_displacement_e(mesh: Mesh, group_elem: _GroupElem, E: np.ndarray):
    """u = E x, as element dofs (ne, npe·dim)."""
    return affine(mesh.coord, E)[group_elem.get_assembly(E.shape[0])]


def test_group_elem_get_strain_matrix_gives_the_mandel_strain_of_an_affine_displacement(
    mesh_of: MeshOf, subtests
):
    for elem_type in DIM_2_3:
        with subtests.test(elem_type=str(elem_type)):
            mesh = mesh_of(elem_type)
            group_elem = _main(mesh)
            E = _strain(group_elem.dim)
            u_e = _affine_displacement_e(mesh, group_elem, E)

            B_e_q = group_elem.get_strain_matrix(MatrixType.RIGI)

            strain_e_q = np.einsum("eqij,ej->eqi", B_e_q, u_e)
            expected = np.broadcast_to(mandel(E), strain_e_q.shape)
            assert rel_error(strain_e_q, expected) < 1e-10


def test_group_elem_get_reaction_part_sums_to_ndpn_times_the_measure(
    mesh_of: MeshOf, subtests
):
    for elem_type in DIM_2_3:
        for dpn in [1, 2]:
            with subtests.test(elem_type=str(elem_type), num_dofs_per_node=dpn):
                group_elem = _main(mesh_of(elem_type))

                reaction_part_e_q = group_elem.get_reaction_part(MatrixType.MASS, dpn)

                assert (
                    reaction_part_e_q.shape[-1]
                    == group_elem.num_nodes_per_element * dpn
                )
                expected = dpn * MEASURES[group_elem.dim]
                assert rel_error(reaction_part_e_q.sum(), expected) < 1e-12


def test_group_elem_get_diffusion_part_integrates_the_gradient_energy(
    mesh_of: MeshOf, subtests
):
    """fᵀ ∫ ∇Nᵀ ∇N dΩ f = measure · |a|² for f = a·x."""
    for elem_type in DIM_2_3:
        with subtests.test(elem_type=str(elem_type)):
            mesh = mesh_of(elem_type)
            group_elem = _main(mesh)
            dim = group_elem.dim
            a = np.array([1.0, -2.0, 0.5])[:dim]
            f_e = affine(mesh.coord, a)[group_elem.connect]

            diffuse_part_e_q = group_elem.get_diffusion_part(MatrixType.RIGI)
            dN_e_q = group_elem.get_shape_derivatives(MatrixType.RIGI, 1)

            energy = np.einsum("ei,eqid,eqdj,ej->", f_e, diffuse_part_e_q, dN_e_q, f_e)
            assert rel_error(energy, MEASURES[dim] * a @ a) < 1e-10


def test_group_elem_get_source_part_sums_to_ndpn_times_the_measure(
    mesh_of: MeshOf, subtests
):
    for elem_type in DIM_2_3:
        for dpn in [1, 3]:
            with subtests.test(elem_type=str(elem_type), num_dofs_per_node=dpn):
                group_elem = _main(mesh_of(elem_type))

                source_part_e_q = group_elem.get_source_part(MatrixType.MASS, dpn)

                assert source_part_e_q.shape[-2:] == (
                    group_elem.num_nodes_per_element * dpn,
                    dpn,
                )
                expected = dpn * MEASURES[group_elem.dim]
                assert rel_error(source_part_e_q.sum(), expected) < 1e-12


def test_group_elem_get_gradient_of_an_affine_displacement_is_its_matrix(
    mesh_of: MeshOf, subtests
):
    G = _strain(3) + np.array([[0, 1, 0], [-1, 0, 0.5], [0, 0, 0]])
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            mesh = mesh_of(elem_type)
            group_elem = _main(mesh)
            dim = group_elem.dim
            u = affine(mesh.coord, G[:dim, :dim])

            grad_e_q = group_elem.get_gradient(u)

            expected = np.zeros((3, 3))
            expected[:dim, :dim] = G[:dim, :dim]
            expected = np.broadcast_to(expected, grad_e_q.shape)
            assert rel_error(grad_e_q, expected) < 1e-10


def test_group_elem_get_gradient_rejects_a_field_of_the_wrong_size():
    group_elem = reference_element(ElemType.TRI3)

    with pytest.raises(AssertionError):
        group_elem.get_gradient(np.ones(4))


# ----------------------------------------------------------------------------
# nodes and elements
# ----------------------------------------------------------------------------


def test_group_elem_get_elements_nodes_exclusively_or_not(grid: Mesh):
    group_elem = grid.group_elem
    corner = group_elem.get_nodes_where(lambda x, y, z: (x <= 1) & (y <= 1))

    only = group_elem.get_elements_nodes(corner)
    touching = group_elem.get_elements_nodes(list(corner), exclusively=False)

    assert only.size == 1
    assert touching.size == 4
    assert set(only) <= set(touching)


def test_group_elem_get_elements_nodes_ignores_nodes_beyond_the_mesh():
    """A group using nodes 5 and 6 of 7 keeps them when node 99 comes along."""
    group_elem = GroupElemFactory.create(
        ElemType.SEG2, np.array([[5, 6]]), np.zeros((7, 3))
    )

    elements = group_elem.get_elements_nodes(np.array([5, 6, 99]))

    assert np.array_equal(elements, [0])


def test_group_elem_get_nodes_conditions_selects_by_coordinates(grid: Mesh):
    nodes = grid.group_elem.get_nodes_where(lambda x, y, z: x == 0)

    assert nodes.size == 4
    assert np.all(grid.coord[nodes, 0] == 0)


def test_group_elem_get_nodes_conditions_needs_a_boolean_of_x_y_z(grid: Mesh):
    group_elem = grid.group_elem

    assert group_elem.get_nodes_where(lambda x, y, z: x) is None
    assert group_elem.get_nodes_where(lambda x: x == 0) is None


def test_group_elem_get_nodes_point_within_tolerance():
    """A point off by round-off finds its node, a point one tolerance away finds none."""
    group_elem = _segments([(0, 0, 0), (1, 1, 0)])

    with np.errstate(all="raise"):
        nodes = group_elem.get_nodes_point((1 + 1e-9, 1))

    assert np.array_equal(nodes, [1])
    assert np.array_equal(group_elem.get_nodes_point((0, 0)), [0])
    assert group_elem.get_nodes_point((1 + 1e-3, 1)).size == 0


def test_group_elem_get_nodes_line_selects_the_nodes_on_the_segment(grid: Mesh):
    line = Line((1, 0), (1, 2))

    nodes = grid.group_elem.get_nodes_line(line)

    assert np.array_equal(np.sort(grid.coord[nodes, 1]), [0, 1, 2])
    assert np.all(grid.coord[nodes, 0] == 1)


def test_group_elem_get_nodes_domain_selects_the_nodes_in_the_box(grid: Mesh):
    domain = Domain((1, 1), (2, 3))

    nodes = grid.group_elem.get_nodes_domain(domain)

    assert nodes.size == 6


def test_group_elem_get_nodes_circle_selects_in_or_on_the_circle(grid: Mesh, subtests):
    """Radius 1 around a node: itself and its four neighbours."""
    circle = Circle((2, 1), 2)
    for only_on_edge, count in [(False, 5), (True, 4)]:
        with subtests.test(onlyOnEdge=only_on_edge):
            nodes = grid.group_elem.get_nodes_circle(circle, only_on_edge)

            assert nodes.size == count


def test_group_elem_get_nodes_cylinder_selects_through_the_thickness(
    slab: Mesh, subtests
):
    circle = Circle((2, 1), 2)
    for only_on_edge, count in [(False, 5 * 3), (True, 4 * 3)]:
        with subtests.test(onlyOnEdge=only_on_edge):
            nodes = slab.group_elem.get_nodes_cylinder(
                circle, only_on_edge=only_on_edge
            )

            assert nodes.size == count


def test_group_elem_get_nodes_cylinder_along_another_axis(slab: Mesh):
    """Radius 1 around the x = 2, z = 1 line, along y: 5 nodes per y layer."""
    circle = Circle((2, 0, 1), 2, n=(0, 1, 0))

    nodes = slab.group_elem.get_nodes_cylinder(circle, direction=[0, 1, 0])

    assert nodes.size == 5 * 4
    distances = np.linalg.norm(slab.coord[nodes][:, [0, 2]] - [2, 1], axis=1)
    assert np.all(distances <= 1 + 1e-12)


def test_group_elem_get_nodes_cylinder_tilted_from_its_circle(slab: Mesh):
    """A circle in the xy plane swept along y selects within |x - 2| ≤ 1 at z = 1 only... and nothing outside the radius."""
    circle = Circle((2, 1, 1), 2)

    nodes = slab.group_elem.get_nodes_cylinder(circle, direction=[0, 1, 0])

    distances = np.linalg.norm(slab.coord[nodes][:, [0, 2]] - [2, 1], axis=1)
    assert nodes.size > 0 and np.all(distances <= 1 + 1e-12)


def test_group_elem_set_tag_tags_the_nodes_and_their_elements(grid: Mesh):
    group_elem = grid.copy().group_elem
    corner = group_elem.get_nodes_where(lambda x, y, z: (x <= 1) & (y <= 1))

    group_elem.set_tag(corner, "corner")
    group_elem.set_tag(corner, "picked", np.array([0, 1]))
    group_elem.set_tag(np.array([], dtype=int), "nothing")

    assert np.array_equal(group_elem.get_nodes_tag("corner"), corner)
    assert group_elem.get_elements_tag("corner").size == 1
    assert np.array_equal(group_elem.get_elements_tag("picked"), [0, 1])
    assert "nothing" not in group_elem.node_tags


def test_group_elem_set_tag_rejects_out_of_range_nodes_or_elements(grid: Mesh):
    group_elem = grid.copy().group_elem

    with pytest.raises(Exception, match="nodes must be"):
        group_elem.set_tag(np.array([grid.num_nodes]), "out")
    with pytest.raises(Exception, match="elements must be"):
        group_elem.set_tag(np.array([0]), "out", np.array([grid.num_elements]))
    with pytest.raises(Exception, match="1D array of integers"):
        group_elem.set_tag(np.array([0]), "out", np.array([0.5]))


def test_group_elem_node_tags_lists_the_node_tags(grid: Mesh):
    assert grid.get_list_group_elem(0)[0].node_tags == ["P0", "P1", "P2", "P3"]
    assert grid.get_list_group_elem(1)[0].node_tags == ["L0", "L1", "L2", "L3"]
    assert grid.group_elem.node_tags == ["S0"]


def test_group_elem__dict_nodes_tags_maps_tags_to_nodes(grid: Mesh):
    points = grid.get_list_group_elem(0)[0]

    tags = points._dict_nodes_tags

    assert list(tags) == points.node_tags
    assert np.array_equal(tags["P2"], grid.get_nodes_point((4, 3)))


def test_group_elem_element_tags_lists_the_element_tags(grid: Mesh):
    assert grid.group_elem.element_tags == ["S0"]


def test_group_elem__dict_elements_tags_maps_tags_to_elements(grid: Mesh):
    tags = grid.group_elem._dict_elements_tags

    assert np.array_equal(np.sort(tags["S0"]), np.arange(grid.num_elements))


def test_group_elem_get_elements_tag_and_get_nodes_tag_reject_an_unknown_tag(subtests):
    group_elem = _segments([(0, 0, 0), (1, 0, 0)])
    group_elem.set_tag(np.array([0, 1]), "L0")
    for name in ["get_elements_tag", "get_nodes_tag"]:
        with subtests.test(name=name):
            assert getattr(group_elem, name)("L0").size > 0
            with pytest.raises(KeyError, match="L1"):
                getattr(group_elem, name)("L1")


def test_group_elem_get_elements_tag_gives_the_tagged_elements(grid: Mesh):
    edges = grid.get_list_group_elem(1)[0]

    elements = edges.get_elements_tag("L0")

    assert elements.size == 4
    assert np.all(edges.coord[edges._nodes_idx[edges.connect[elements]], 1] == 0)


def test_group_elem_get_nodes_tag_gives_the_tagged_nodes(grid: Mesh):
    nodes = grid.get_list_group_elem(1)[0].get_nodes_tag("L1")

    assert np.all(grid.coord[nodes, 0] == 4)


def test_group_elem_locates_sol_e_reads_nodal_or_dof_values(grid: Mesh):
    group_elem = grid.group_elem
    connect = group_elem.connect
    scalar = np.arange(grid.num_nodes, dtype=float)
    vector = np.arange(2 * grid.num_nodes, dtype=float)

    assert np.array_equal(group_elem.locate_sol(scalar), connect)
    assert np.array_equal(group_elem.locate_sol(vector), group_elem.get_assembly(2))
    assert np.array_equal(group_elem.locate_sol(scalar, 1), connect)
    with pytest.raises(Exception, match="Wrong dimension"):
        group_elem.locate_sol(np.ones(grid.num_nodes + 1))


def test_group_elem_get_points_in_elem_finds_the_centroid_but_not_a_far_point(subtests):
    """POINT takes its own branch."""
    quad = reference_element(ElemType.QUAD9, 2 * np.eye(3)[:, :2], (1, 2, 3))
    for group_elem, inside in [(quad, quad.center), (_point(), np.ones(3))]:
        with subtests.test(elem_type=str(group_elem.elem_type)):
            points = np.array([inside, inside + 10])

            assert np.array_equal(group_elem.get_points_in_elem(points, 0), [0])
            assert group_elem.get_points_in_elem(np.empty((0, 3)), 0).size == 0


def _quadrature_points(mesh: Mesh) -> tuple[_GroupElem, np.ndarray, np.ndarray]:
    """Interior points of each element: its mass rule, or 8 points for prisms, whose 6-point rule sits on the edges."""
    group_elem = _main(mesh)
    matrix_type = (
        MatrixType.order(3) if group_elem.topology == "PRISM" else MatrixType.MASS
    )
    xi_q = Quadrature(group_elem.elem_type, matrix_type).coord  # type: ignore [arg-type]
    N_q = _GroupElem._eval_functions(group_elem._get_shape_functions(), xi_q)[:, 0]
    x_e_q = np.einsum("qn,end->eqd", N_q, mesh.coord[group_elem.connect])
    return group_elem, x_e_q.reshape(-1, 3), xi_q


def test_group_elem_get_mapping_finds_each_quadrature_point_in_its_element(
    mesh_of: MeshOf, subtests
):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem, points, xi_q = _quadrature_points(mesh_of(elem_type))
            nq = xi_q.shape[0]

            nodes, elements, connect_e_n, coord_in_elem = group_elem.get_mapping(
                points, need_coordinates=True
            )

            assert np.array_equal(nodes, np.arange(points.shape[0]))
            assert np.array_equal(elements, group_elem.elements)
            assert all(
                np.array_equal(c, e * nq + np.arange(nq))
                for e, c in zip(elements, connect_e_n)
            )
            expected = np.tile(xi_q, (group_elem.num_elements, 1))
            assert rel_error(coord_in_elem, expected, scale=1.0) < 1e-8


def test_group_elem_get_mapping_on_given_elements_of_a_distorted_mesh():
    """Distorted elements take the iterative inverse mapping."""
    contour = Domain((0, 0), (2, 2), 1.0)
    mesh = contour.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    coord = mesh.coord
    coord[(coord[:, 0] == 1) & (coord[:, 1] == 1), :2] = [1.3, 0.8]
    mesh.coord = coord
    group_elem, points, xi_q = _quadrature_points(mesh)

    nodes, elements, _, coord_in_elem = group_elem.get_mapping(
        points, np.array([0]), need_coordinates=True
    )

    assert np.array_equal(elements, [0])
    assert np.array_equal(nodes, np.arange(4))
    assert rel_error(coord_in_elem[:4], xi_q, scale=1.0) < 1e-8
    assert np.all(np.isinf(coord_in_elem[4:]))


def test_group_elem__get_xi_inverts_the_mapping_of_every_element(
    mesh_of: MeshOf, subtests
):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem, points, xi_q = _quadrature_points(mesh_of(elem_type))
            elements_n = group_elem.elements.repeat(xi_q.shape[0])

            xi_n = group_elem._get_xi(points, elements_n)

            expected = np.tile(xi_q, (group_elem.num_elements, 1))
            assert rel_error(xi_n, expected, scale=1.0) < 1e-8


def test_group_elem__get_xi_solves_a_bilinear_element():
    coord = np.array([[0, 0, 0], [2, 0, 0], [3, 2, 0], [0, 1, 0]], dtype=float)
    group_elem = GroupElemFactory.create(
        ElemType.QUAD4, np.array([[0, 1, 2, 3]]), coord
    )
    xi = np.array([[0.3, -0.4]])
    x = _GroupElem._eval_functions(group_elem._get_shape_functions(), xi)[:, 0] @ coord

    assert rel_error(group_elem._get_xi(x, np.array([0])), xi, scale=1.0) < 1e-12


def test_group_elem__get_xi_solves_a_curved_element_with_a_constant_jacobian():
    # x = ξ + 0.4 η², y = η: det J = 1 everywhere, yet the map is not affine
    local = reference_element(ElemType.TRI6).coord[:, :2]
    coord = np.column_stack(
        [local[:, 0] + 0.4 * local[:, 1] ** 2, local[:, 1], 0 * local[:, 0]]
    )
    group_elem = GroupElemFactory.create(ElemType.TRI6, np.arange(6)[None], coord)
    xi = np.array([[0.2, 0.6]])
    x = _GroupElem._eval_functions(group_elem._get_shape_functions(), xi)[:, 0] @ coord

    assert rel_error(group_elem._get_xi(x, np.array([0])), xi, scale=1.0) < 1e-12


def test_group_elem__get_xi_solves_a_curved_tetrahedron():
    group_elem = _curved(
        ElemType.TETRA10,
        lambda xi: (
            xi
            + 0.2 * np.column_stack([xi[:, 1] * xi[:, 2], xi[:, 0] ** 2, 0 * xi[:, 0]])
        ),
    )
    xi = np.array([[0.2, 0.3, 0.1]])
    x = (
        _GroupElem._eval_functions(group_elem._get_shape_functions(), xi)[:, 0]
        @ group_elem.coord
    )

    assert rel_error(group_elem._get_xi(x, np.array([0])), xi, scale=1.0) < 1e-12


def test_group_elem__get_xi_projects_on_a_curved_line_or_face(subtests):
    """A point off a curved element in space, along its normal at ξ, gives back ξ: the closest point, not a projection on the chord."""
    a = 0.3
    for elem_type, phi, xi, normal in [
        (
            ElemType.SEG3,
            lambda xi: np.column_stack(
                [xi[:, 0], a * (1 - xi[:, 0] ** 2), 0 * xi[:, 0]]
            ),
            np.array([[0.3]]),
            np.array([2 * a * 0.3, 1, 0]),
        ),
        (
            ElemType.TRI6,
            lambda xi: np.column_stack([xi, a * (xi**2).sum(1)]),
            np.array([[0.2, 0.6]]),
            np.array([-2 * a * 0.2, -2 * a * 0.6, 1]),
        ),
    ]:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = _curved(elem_type, phi)
            x = (
                _GroupElem._eval_functions(group_elem._get_shape_functions(), xi)[:, 0]
                @ group_elem.coord
            )
            x += 0.05 * normal / np.linalg.norm(normal)

            assert (
                rel_error(group_elem._get_xi(x, np.array([0])), xi, scale=1.0) < 1e-12
            )


def test_group_elem_get_points_in_elem_includes_the_boundary(subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = reference_element(elem_type)
            corner = group_elem.coord[group_elem.connect[0, 0]]
            points = np.array([corner, group_elem.center, corner - 0.5])

            assert np.array_equal(group_elem.get_points_in_elem(points, 0), [0, 1])


def test_group_elem_get_points_in_elem_needs_the_point_on_a_lower_dimensional_element():
    segment = _segments([[0, 0, 0], [2, 0, 0]])
    points = np.array([[1, 0, 0], [1, 1e-3, 0], [3, 0, 0]], dtype=float)

    assert np.array_equal(segment.get_points_in_elem(points, 0), [0])


def test_group_elem__get_all_containing_elements_lists_a_point_on_a_shared_edge_in_both_elements(
    grid: Mesh,
):
    points = np.array([[1, 0.5, 0], [10, 10, 0]], dtype=float)

    nodes, elements, xi, ref_distance = grid.group_elem._get_all_containing_elements(
        points
    )

    assert np.array_equal(nodes, [0, 0])
    assert np.unique(elements).size == 2
    assert np.allclose(ref_distance, 0) and xi.shape == (2, 2)


def test_group_elem__get_containing_elements_keeps_the_most_inside_element():
    """Overlapping segments [0, 2] and [1, 3]: x = 1.2 is deeper in the first."""
    coord = np.array([[0, 0, 0], [2, 0, 0], [1, 0, 0], [3, 0, 0]], dtype=float)
    group_elem = GroupElemFactory.create(
        ElemType.SEG2, np.array([[0, 1], [2, 3]]), coord
    )
    points = np.array([[1.2, 0, 0]])

    assert group_elem._get_containing_elements(points)[0][0] == 0
    keep = lambda nodes_p, elements_p: elements_p == 1  # noqa: E731
    assert group_elem._get_containing_elements(points, keep=keep)[0][0] == 1


def test_group_elem__get_containing_elements_finds_the_element_and_its_xi(grid: Mesh):
    group_elem = grid.group_elem
    points = np.array([[1.2, 0.5, 0], [10, 10, 0]])

    elem_n, xi_n = group_elem._get_containing_elements(points)

    assert group_elem.get_points_in_elem(points[:1], elem_n[0]).size == 1
    N = _GroupElem._eval_functions(group_elem._get_shape_functions(), xi_n[:1])[0, 0]
    assert rel_error(N @ grid.coord[group_elem.connect[elem_n[0]]], points[0]) < 1e-12
    assert elem_n[1] == -1 and np.all(np.isinf(xi_n[1]))


def test_group_elem__get_containing_elements_raises_on_an_unknown_topology(
    grid: Mesh, monkeypatch: pytest.MonkeyPatch
):
    group_elem = grid.group_elem
    monkeypatch.setattr(type(group_elem), "topology", property(lambda self: "PYRA"))

    with pytest.raises(ValueError, match="PYRA"):
        group_elem._get_containing_elements(np.array([[1.2, 0.5, 0]]))


# ----------------------------------------------------------------------------
# factory
# ----------------------------------------------------------------------------


def test_group_elem_factory_creates_the_element_class(subtests):
    for elem_type in [ElemType.POINT] + ALL:
        with subtests.test(elem_type=str(elem_type)):
            group_elem = reference_element(elem_type)

            assert type(group_elem).__name__ == elem_type.name


def test_group_elem_factory_get_elem_infos_reads_the_gmsh_table():
    assert GroupElemFactory.get_elem_infos(9) == (ElemType.TRI6, 6, 2, 2, 3, 3, 0, 0)
    with pytest.raises(KeyError):
        GroupElemFactory.get_elem_infos(7)


def test_group_elem_factory__create_builds_from_a_gmsh_id():
    group_elem = GroupElemFactory._create(3, np.array([[0, 1, 2, 3]]), np.zeros((4, 3)))

    assert group_elem.elem_type is ElemType.QUAD4


def test_group_elem_factory_create_rejects_an_unknown_type():
    with pytest.raises(KeyError):
        GroupElemFactory.create("PYRA5", np.array([[0]]), np.zeros((1, 3)))  # type: ignore [arg-type]


def test_group_elem_factory__get_2d_element_types_are_the_faces_of_the_mesh(subtests):
    for elem_type in ElemType.get_list_elem_type(3):
        with subtests.test(elem_type=str(elem_type)):
            contour = Domain((0, 0), (1, 1), 1.0)
            mesh = contour.create_mesh_extrusion(
                [], (0, 0, 1), [1], elem_type, is_organised=True
            )

            types = GroupElemFactory._get_2d_element_types(elem_type)

            assert {
                group_elem.elem_type for group_elem in mesh.get_list_group_elem(2)
            } == set(types)


def test_group_elem_factory__get_2d_element_types_needs_a_volume():
    with pytest.raises(AssertionError):
        GroupElemFactory._get_2d_element_types(ElemType.TRI3)


def test_group_elem_factory__get_reference_element_is_one_per_type(subtests):
    for elem_type in ALL:
        with subtests.test(elem_type=str(elem_type)):
            element = GroupElemFactory._get_reference_element(elem_type)

            assert element.elem_type == elem_type
            assert element is GroupElemFactory._get_reference_element(elem_type)
