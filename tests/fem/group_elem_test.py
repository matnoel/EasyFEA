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
    Gauss,
    GroupElemFactory,
    _GroupElem,
)
from easyfea.geoms import Line, Domain, Circle, Points
from tests._owned import owned_elements

from tests._builders import element_mesh
from tests._numerics import affine, mandel, rel_error

from ._reference import MEASURES, REFERENCE_MEASURES, MeshOf, reference_element

ALL = ElemType.get_1d() + ElemType.get_2d() + ElemType.get_3d()

# `mesh_of` (conftest): its box spans z in [-2, 0]
CENTERS = {1: (0.5, 0, 0), 2: (1, 0.5, 0), 3: (1, 0.5, -1)}


def _segments(coord: list, elemType: ElemType = ElemType.SEG2) -> _GroupElem:
    """A chain of segments through `coord`."""
    coord = np.asarray(coord, dtype=float)
    connect = np.array([[i, i + 1] for i in range(len(coord) - 1)])
    return GroupElemFactory.create(elemType, connect, coord)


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


def test_GroupElem_rejects_a_connect_of_the_wrong_width():
    with pytest.raises(AssertionError):
        GroupElemFactory.create(ElemType.TRI3, np.array([[0, 1]]), np.zeros((3, 3)))


def test_GroupElem_rejects_coordinates_without_three_columns():
    with pytest.raises(AssertionError):
        GroupElemFactory.create(ElemType.SEG2, np.array([[0, 1]]), np.zeros((2, 2)))


def test_GroupElem_rejects_a_node_without_coordinates():
    with pytest.raises(AssertionError):
        GroupElemFactory.create(ElemType.SEG2, np.array([[0, 2]]), np.zeros((2, 3)))


def test_GroupElem__init_matrix_drops_the_cached_matrices():
    groupElem = reference_element(ElemType.QUAD4)
    jacobian = groupElem.get_jacobian_determinant(MatrixType.RIGI)
    assert groupElem.get_jacobian_determinant(MatrixType.RIGI) is jacobian

    groupElem._init_matrix()

    assert groupElem.get_jacobian_determinant(MatrixType.RIGI) is not jacobian


def test_GroupElem_gmsh_id_is_the_gmsh_element_number(subtests):
    for elemType, gmshId in [
        (ElemType.POINT, 15),
        (ElemType.SEG2, 1),
        (ElemType.TRI3, 2),
        (ElemType.HEXA27, 12),
    ]:
        with subtests.test(elemType=str(elemType)):
            groupElem = reference_element(elemType)

            assert groupElem.gmsh_id == gmshId


def test_GroupElem_elem_type_is_the_created_type():
    assert reference_element(ElemType.QUAD9).elem_type is ElemType.QUAD9


def test_GroupElem_topology_is_the_type_without_its_node_count():
    assert reference_element(ElemType.QUAD9).topology == "QUAD"


def test_GroupElem_Nnpe_counts_every_entity_node():
    groupElem = reference_element(ElemType.QUAD9)

    assert groupElem.num_nodes_per_element == groupElem.connect.shape[1] == 9
    assert groupElem.num_nodes_per_element == (
        groupElem.num_vertices
        + groupElem.num_edges
        + groupElem.num_faces
        + groupElem.num_volumes
    )


def test_GroupElem_dim_is_the_reference_dimension():
    groupElem = reference_element(ElemType.QUAD9)

    assert groupElem.dim == groupElem.get_local_coords().shape[1] == 2


def test_GroupElem_order_is_the_polynomial_degree(subtests):
    for elemType, order in [
        (ElemType.SEG5, 4),
        (ElemType.TRI10, 3),
        (ElemType.QUAD8, 2),
        (ElemType.HEXA8, 1),
    ]:
        with subtests.test(elemType=str(elemType)):
            assert reference_element(elemType).order == order


def test_GroupElem_in_dim_reads_the_coordinates(subtests):
    for coord, inDim in [
        ([(0, 0, 0), (1, 0, 0)], 1),
        ([(0, 0, 0), (1, 1, 0)], 2),
        ([(0, 0, 0), (1, 0, 1)], 3),
    ]:
        with subtests.test(inDim=inDim):
            assert _segments(coord).in_dim == inDim


def test_GroupElem_in_dim_of_a_volume_or_an_empty_group():
    empty = _empty_tri3()

    assert reference_element(ElemType.TETRA4, b=(0, 0, 0)).in_dim == 3
    assert empty.in_dim == 2


def test_GroupElem_Ne_counts_the_connect_rows():
    assert _segments([(0, 0, 0), (1, 0, 0), (2, 0, 0)]).num_elements == 2


def test_GroupElem_nodes_are_the_used_ones_sorted():
    connect = np.array([[4, 2]])
    groupElem = GroupElemFactory.create(ElemType.SEG2, connect, np.zeros((5, 3)))

    assert np.array_equal(groupElem.nodes, [2, 4])
    assert groupElem.nodes.size == 2 and groupElem.num_nodes == 5


def test_GroupElem__nodes_idx_gives_the_coord_row_of_each_node():
    connect = np.array([[4, 2]])
    groupElem = GroupElemFactory.create(ElemType.SEG2, connect, np.zeros((5, 3)))

    assert np.array_equal(groupElem._nodes_idx[[2, 4]], [0, 1])


def test_GroupElem__nodes_idx_is_read_only():
    groupElem = _segments([(0, 0, 0), (1, 0, 0), (2, 0, 0)])

    with pytest.raises(AttributeError):
        groupElem._nodes_idx = np.arange(3)  # type: ignore [misc]
    for group in (groupElem, pickle.loads(pickle.dumps(groupElem))):
        with pytest.raises(ValueError):
            group._nodes_idx[0] = 1


def test_GroupElem_elements_are_the_connect_rows():
    groupElem = _segments([(0, 0, 0), (1, 0, 0), (2, 0, 0)])

    assert np.array_equal(groupElem.elements, [0, 1])


def test_GroupElem_Nn_counts_the_mesh_coordinates():
    connect = np.array([[3, 1]])

    assert (
        GroupElemFactory.create(ElemType.SEG2, connect, np.zeros((6, 3))).num_nodes == 6
    )


def test_GroupElem_coord_holds_the_used_nodes_and_is_set_from_the_mesh():
    coord = np.arange(12.0).reshape(4, 3)
    groupElem = GroupElemFactory.create(ElemType.SEG2, np.array([[3, 1]]), coord)
    assert np.array_equal(groupElem.coord, coord[[1, 3]])
    length = groupElem.length

    groupElem.coord = 2 * coord

    assert np.array_equal(groupElem.coord, 2 * coord[[1, 3]])
    assert rel_error(groupElem.length, 2 * length) < 1e-12
    with pytest.raises(AssertionError):
        groupElem.coord = coord[:2]


def test_GroupElem_Nvertex_counts_the_corners():
    assert reference_element(ElemType.QUAD9).num_vertices == 4


def test_GroupElem_Nedge_counts_the_edge_nodes(subtests):
    for elemType, num_edges in [
        (ElemType.SEG4, 2),
        (ElemType.TRI6, 3),
        (ElemType.TRI15, 9),
        (ElemType.HEXA20, 12),
    ]:
        with subtests.test(elemType=str(elemType)):
            assert reference_element(elemType).num_edges == num_edges


def test_GroupElem_Nface_counts_the_face_nodes(subtests):
    for elemType, num_faces in [
        (ElemType.TRI6, 0),
        (ElemType.TRI10, 1),
        (ElemType.QUAD9, 1),
        (ElemType.HEXA27, 6),
    ]:
        with subtests.test(elemType=str(elemType)):
            assert reference_element(elemType).num_faces == num_faces


def test_GroupElem_Nvolume_counts_the_volume_nodes(subtests):
    for elemType, num_volumes in [
        (ElemType.HEXA20, 0),
        (ElemType.HEXA27, 1),
        (ElemType.PRISM18, 0),
    ]:
        with subtests.test(elemType=str(elemType)):
            assert reference_element(elemType).num_volumes == num_volumes


def test_GroupElem_connect_is_a_copy():
    groupElem = _segments([(0, 0, 0), (1, 0, 0)])

    groupElem.connect[:] = -1

    assert np.array_equal(groupElem.connect, [[0, 1]])


# ----------------------------------------------------------------------------
# partition
# ----------------------------------------------------------------------------


def _partitioned(rank: int = 1):
    """Segments of length 1, 10, 100, 1000, rows of global elements [1, 2, 3, 5] owned by ranks [1, 0, 1, 1], on rank `rank`."""
    groupElem = _segments([(x, 0, 0) for x in (0, 1, 11, 111, 1111)])
    globalNodes = np.array([2, 3, 4, 6, 7])
    groupElem._set_partition(
        np.array([1, 2, 3, 5]),
        np.array([1, 0, 1, 1]),
        globalNodes,
        np.array([0, 1, 1, 1, 1]),
        rank,
    )
    return groupElem


def test_GroupElem_partition_of_a_serial_group_owns_everything():
    groupElem = _segments([(i, 0, 0) for i in range(4)])

    assert groupElem.rank == 0 and not groupElem.is_partitioned
    assert np.array_equal(groupElem._global_elements, groupElem.elements)
    assert np.array_equal(owned_elements(groupElem), groupElem.elements)
    assert groupElem._element_owners is None
    assert groupElem._global_nodes is None and groupElem._node_owners is None


def test_GroupElem__set_partition_owns_the_elements_of_its_rank():
    groupElem = _partitioned()

    assert groupElem.rank == 1
    assert np.array_equal(groupElem._global_elements, [1, 2, 3, 5])
    assert np.array_equal(owned_elements(groupElem), [0, 2, 3])
    mesh = Mesh({ElemType.SEG2: groupElem})
    assert mesh.length == pytest.approx(1101)


def test_GroupElem__set_partition_locks_the_node_arrays():
    groupElem = _partitioned()

    with pytest.raises(ValueError):
        groupElem._global_nodes[0] = 0  # type: ignore [index]
    with pytest.raises(ValueError):
        groupElem._node_owners[0] = 0  # type: ignore [index]


def test_GroupElem__set_partition_needs_sorted_global_ids():
    groupElem = _segments([(i, 0, 0) for i in range(3)])

    with pytest.raises(AssertionError, match="sorted"):
        groupElem._set_partition(np.array([2, 1]), np.zeros(2, int), None, None)


def test_GroupElem__global_elements_of_an_empty_group_stays_int():
    groupElem = _empty_tri3()

    globalElements = groupElem._global_elements

    assert globalElements.size == 0 == groupElem.num_elements
    assert globalElements.dtype.kind == "i"


def test_GroupElem_pickled_loads_detached():
    groupElem = _partitioned()
    groupElem.is_partitioned = True

    loaded = pickle.loads(pickle.dumps(groupElem))

    assert groupElem.is_partitioned and not loaded.is_partitioned
    assert np.array_equal(owned_elements(loaded), owned_elements(groupElem))
    assert not loaded._global_nodes.flags.writeable  # type: ignore [union-attr]


def test_GroupElem_deep_copy_stays_partitioned():
    groupElem = _partitioned()
    groupElem.is_partitioned = True

    copied = copy.deepcopy(groupElem)

    assert copied.is_partitioned
    assert not copied._global_nodes.flags.writeable  # type: ignore [union-attr]


# ----------------------------------------------------------------------------
# assembly
# ----------------------------------------------------------------------------


def test_GroupElem_get_connectivity_counts_the_elements_of_each_node():
    groupElem = _segments([(i, 0, 0) for i in range(4)])

    connect_n_e = groupElem.get_connectivity()

    assert connect_n_e.shape == (4, 3)
    assert np.array_equal(connect_n_e @ np.ones(3), [1, 2, 2, 1])


def test_GroupElem_get_assembly_interleaves_the_dofs_of_each_node(
    mesh_of: MeshOf, subtests
):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            groupElem = _main(mesh_of(elemType))
            connect = groupElem.connect

            assembly_e = groupElem.get_assembly(3)

            assert np.array_equal(assembly_e[:, 0::3], 3 * connect)
            assert np.array_equal(assembly_e[:, 2::3], 3 * connect + 2)


def test_GroupElem__get_assembly_takes_any_connect():
    assembly_e = _GroupElem._get_assembly(np.array([[2, 0]]), 2)

    assert np.array_equal(assembly_e, [[4, 5, 0, 1]])


def test_GroupElem_get_rows_repeats_each_dof_along_the_row(mesh_of: MeshOf, subtests):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            groupElem = _main(mesh_of(elemType))
            assembly_e = groupElem.get_assembly(2)
            ndof = assembly_e.shape[1]

            rows_e = groupElem.get_rows(2).reshape(-1, ndof, ndof)

            expected = np.repeat(assembly_e[:, :, None], ndof, axis=2)
            assert np.array_equal(rows_e, expected)


def test_GroupElem_get_columns_repeats_the_dofs_down_the_column(
    mesh_of: MeshOf, subtests
):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            groupElem = _main(mesh_of(elemType))
            assembly_e = groupElem.get_assembly(2)
            ndof = assembly_e.shape[1]

            columns_e = groupElem.get_columns(2).reshape(-1, ndof, ndof)

            expected = np.repeat(assembly_e[:, None, :], ndof, axis=1)
            assert np.array_equal(columns_e, expected)


def test_GroupElem_get_rows_and_get_columns_of_an_empty_group():
    groupElem = _empty_tri3()

    assert groupElem.get_rows(2).shape == groupElem.get_columns(2).shape == (0, 36)


# ----------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------


def test_GroupElem__get_sys_coord_of_a_segment_is_orthonormal_along_it(subtests):
    for name, coord in {
        "x axis": [(0, 0, 0), (1, 0, 0)],
        "plane": [(0, 0, 0), (1, 2, 0)],
        "space": [(0, 0, 0), (1, 2, 3)],
        "space along x": [(0, 0, 0), (2, 0, 0), (2, 0, 3)],
    }.items():
        with subtests.test(coord=name):
            groupElem = _segments(coord)

            P_e = groupElem._get_sys_coord()

            identity = np.broadcast_to(np.eye(3), P_e.shape)
            assert rel_error(np.swapaxes(P_e, 1, 2) @ P_e, identity) < 1e-12
            tangents = np.diff(np.asarray(coord, dtype=float), axis=0)
            tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
            assert rel_error(P_e[:, :, 0], tangents) < 1e-12


def test_GroupElem__get_sys_coord_of_a_face_has_k_normal_to_it(subtests):
    """A face in the plane x + y + z = cst: k = ±(1, 1, 1)/√3."""
    A = np.array([[1, 0], [0, 1], [-1, -1]])
    for elemType in ElemType.get_2d():
        with subtests.test(elemType=str(elemType)):
            groupElem = reference_element(elemType, A)

            P_e = groupElem._get_sys_coord(np.ones((groupElem.num_nodes, 3)))

            assert rel_error(np.swapaxes(P_e, 1, 2) @ P_e, np.eye(3)[None]) < 1e-12
            assert rel_error(np.abs(P_e[0, :, 2]), np.ones(3) / np.sqrt(3)) < 1e-12


def test_GroupElem__get_sys_coord_of_a_point_or_volume_is_the_global_frame(subtests):
    for elemType in [ElemType.POINT, ElemType.HEXA8]:
        with subtests.test(elemType=str(elemType)):
            groupElem = reference_element(elemType)

            assert np.array_equal(groupElem._get_sys_coord(), np.eye(3)[None])


def _enclosed_measure(mesh: Mesh, displacement: np.ndarray | None = None) -> float:
    """Measure enclosed by the in_dim - 1 groups, from the divergence theorem: ∫ x·n dΓ / in_dim."""
    measure = 0.0
    for groupElem in mesh.get_list_group_elem(mesh.in_dim - 1):
        x_e_q = groupElem.get_quadrature_coordinates(
            MatrixType.MASS, displacement_matrix=displacement
        )
        normal_e_q = groupElem.get_normals(
            MatrixType.MASS, displacement, normalize=False
        )
        weight_e_q = FeArray.from_q(
            groupElem.get_quadrature_weights(MatrixType.MASS), groupElem.num_elements
        )
        measure += float((x_e_q.dot(normal_e_q) * weight_e_q).integrate().sum())
    return measure / mesh.in_dim


# a flat-sided contour and a curved one, built per case: meshing mutates a geometry
CONTOURS = {
    "Points": lambda: Points([(0, 0), (2, 0), (2, 1), (0, 1)], 1 / 3),
    "Circle": lambda: Circle((1, 0.5), 2, 0.5),
}


def test_GroupElem_get_normals_enclose_the_area(subtests):
    """1D normals point inward on a counterclockwise contour."""
    for elemType in ElemType.get_2d():
        for isOrganised in [True, False]:
            for name, make_contour in CONTOURS.items():
                with subtests.test(
                    elemType=str(elemType), isOrganised=isOrganised, contour=name
                ):
                    contour = make_contour()
                    mesh = contour.mesh_2d([], elemType, is_organised=isOrganised)
                    mesh.rotate(30, direction=(0, 0, 1))
                    mesh.translate(-1, 2)

                    assert rel_error(-_enclosed_measure(mesh), mesh.area) < 1e-13


def test_GroupElem_get_normals_enclose_the_volume(subtests):
    for elemType in ElemType.get_3d():
        for extrude in [(0, 0, 1), (0, 0, -1)]:
            for name, make_contour in CONTOURS.items():
                with subtests.test(
                    elemType=str(elemType), extrude=extrude, contour=name
                ):
                    contour = make_contour()
                    mesh = contour.mesh_extrude(
                        [], extrude, [3], elemType, is_organised=True
                    )
                    mesh.rotate(45, direction=(1, 0, 0))
                    mesh.rotate(45, direction=(0, 1, 0))
                    mesh.translate(-1, 2, 3)

                    assert rel_error(_enclosed_measure(mesh), mesh.volume) < 1e-13


def test_GroupElem_get_normals_follow_the_displacement(subtests):
    """Stretching x by 2 doubles the enclosed volume, read on the deformed configuration."""
    for elemType in ElemType.get_3d():
        with subtests.test(elemType=str(elemType)):
            mesh = element_mesh(3, elemType, layers=2)
            displacement = np.zeros_like(mesh.coord)
            displacement[:, 0] = mesh.coord[:, 0]

            assert rel_error(_enclosed_measure(mesh, displacement), 2.0) < 1e-12
            unit_e_q = mesh.get_list_group_elem(2)[0].get_normals(MatrixType.MASS)
            norms = np.linalg.norm(np.asarray(unit_e_q), axis=-1)
            assert rel_error(norms, 1.0) < 1e-12


def test_GroupElem_get_normals_rejects_a_volume():
    with pytest.raises(AssertionError):
        reference_element(ElemType.HEXA8).get_normals(MatrixType.MASS)


def test_GroupElem__get_gap_and_normal_measures_along_the_outward_normal(subtests):
    """Points pushed off the circle by t along the outward normal sit at gap t."""
    for elemType in ElemType.get_1d():
        with subtests.test(elemType=str(elemType)):
            circle = Circle((1, 2), 2, 0.4)
            mesh = circle.mesh_2d(
                [], ElemType.TRI3 if elemType == ElemType.SEG2 else ElemType.TRI6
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


def test_GroupElem__get_gap_and_normal_on_a_patch():
    domain = Domain((0, 0), (2, 1), 0.5)
    mesh = domain.mesh_2d([], ElemType.QUAD4, is_organised=True)
    surface = mesh.get_list_group_elem(1)[0]
    bottom = surface.get_elements_tag("L0")
    x_e_q = FeArray.asfearray(np.array([[[0.6, -0.3, 0.0]]]))

    gap_e_q, normal_e_q = surface._get_gap_and_normal(x_e_q, bottom)

    assert rel_error(gap_e_q, 0.3) < 1e-12
    assert rel_error(normal_e_q, np.array([[[0, -1, 0]]]), scale=1.0) < 1e-12


def test_GroupElem_integrate_e_integrates_x_over_the_mesh(mesh_of: MeshOf, subtests):
    """∫ x dΩ = measure · x̄."""
    for elemType in ALL:
        for matrixType in [MatrixType.RIGI, MatrixType.MASS]:
            with subtests.test(elemType=str(elemType), matrixType=matrixType):
                groupElem = _main(mesh_of(elemType))
                dim = groupElem.dim

                values_e = groupElem.integrate_e(lambda x, y, z: x, matrixType)

                assert values_e.shape == (groupElem.num_elements,)
                assert (
                    rel_error(values_e.sum(), MEASURES[dim] * CENTERS[dim][0]) < 1e-12
                )
                assert rel_error(groupElem.integrate_e().sum(), MEASURES[dim]) < 1e-12


def test_GroupElem_length_e_sums_to_length(mesh_of: MeshOf, subtests):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            mesh = mesh_of(elemType)
            groupElem = mesh.get_list_group_elem(1)[0]
            if mesh.dim == 1:
                assert rel_error(groupElem.length, 1.0) < 1e-12
            assert rel_error(groupElem.length_e.sum(), groupElem.length) < 1e-12
            assert _main(mesh).length_e is None or mesh.dim == 1


def test_GroupElem_length_is_None_off_lines():
    assert reference_element(ElemType.QUAD9).length is None


def test_GroupElem_area_e_sums_to_area(mesh_of: MeshOf, subtests):
    for elemType in ElemType.get_2d() + ElemType.get_3d():
        with subtests.test(elemType=str(elemType)):
            mesh = mesh_of(elemType)
            groupElem = mesh.get_list_group_elem(2)[0]
            if mesh.dim == 2:
                assert rel_error(groupElem.area, 2.0) < 1e-12
            assert rel_error(groupElem.area_e.sum(), groupElem.area) < 1e-12


def test_GroupElem_area_is_None_off_surfaces():
    groupElem = reference_element(ElemType.SEG3)

    assert groupElem.area is None
    assert groupElem.area_e is None


def test_GroupElem_volume_e_sums_to_volume(mesh_of: MeshOf, subtests):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            groupElem = _main(mesh_of(elemType))
            if groupElem.dim != 3:
                assert groupElem.volume_e is None
            else:
                assert rel_error(groupElem.volume_e.sum(), groupElem.volume) < 1e-12


def test_GroupElem_volume_is_the_box_volume(mesh_of: MeshOf, subtests):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            groupElem = _main(mesh_of(elemType))

            if groupElem.dim == 3:
                assert rel_error(groupElem.volume, 4.0) < 1e-12
            else:
                assert groupElem.volume is None


def test_GroupElem_center_is_the_barycenter(mesh_of: MeshOf, subtests):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            groupElem = _main(mesh_of(elemType))

            center = CENTERS[groupElem.dim]
            assert rel_error(groupElem.center, center, scale=1.0) < 1e-12


def test_GroupElem_origin_is_the_first_node(subtests):
    """POINT overrides it."""
    for groupElem in [reference_element(ElemType.QUAD9), _point()]:
        with subtests.test(elemType=str(groupElem.elem_type)):
            first = groupElem.get_local_coords()[0]

            assert np.array_equal(np.broadcast_to(groupElem.origin, first.shape), first)


def test_GroupElem_triangles_tile_the_reference_element(subtests):
    for elemType in ElemType.get_2d():
        with subtests.test(elemType=str(elemType)):
            groupElem = reference_element(elemType)
            local = groupElem.get_local_coords()

            a, b, c = (
                local[np.asarray(groupElem.triangles).reshape(-1, 3)[:, i]]
                for i in range(3)
            )
            u, v = b - a, c - a
            areas = (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 2

            assert np.all(areas > 0)
            reference = REFERENCE_MEASURES[elemType.topology]
            assert rel_error(areas.sum(), reference) < 1e-12


def test_GroupElem_segments_join_two_vertices_through_the_edge_nodes(subtests):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            groupElem = reference_element(elemType)
            local = groupElem.get_local_coords()
            segments = np.asarray(groupElem.segments)

            assert np.all(segments[:, [0, -1]] < groupElem.num_vertices)
            for segment in segments:
                start, end = local[segment[0]], local[segment[-1]]
                t = np.linspace(0, 1, segment.size)[:, None]
                expected = start + t * (end - start)
                assert rel_error(local[segment], expected, scale=1.0) < 1e-12


def test_GroupElem_segments_of_a_point_is_none():
    groupElem = _point()

    assert groupElem.segments is None


def test_GroupElem_edges_put_the_vertices_first(subtests):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            groupElem = reference_element(elemType)
            segments = np.asarray(groupElem.segments)

            edges = groupElem.edges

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


def test_GroupElem_surfaces_of_a_volume_point_outward(subtests):
    for elemType in ElemType.get_3d():
        with subtests.test(elemType=str(elemType)):
            groupElem = reference_element(elemType)
            local = groupElem.get_local_coords()
            centroid = local.mean(0)

            for surface in groupElem.surfaces:
                normal = _polygon_normal(local, surface)
                assert np.dot(normal, centroid - local[surface[0]]) < 0


def test_GroupElem_surfaces_of_a_line_or_face_go_around_its_contour(subtests):
    for elemType in ElemType.get_1d() + ElemType.get_2d():
        with subtests.test(elemType=str(elemType)):
            groupElem = reference_element(elemType)

            surface = np.asarray(groupElem.surfaces).ravel()

            if groupElem.dim == 1:
                assert np.array_equal(surface, groupElem.segments[0])
            else:
                assert surface[0] == surface[-1]
                edges = sorted(groupElem.segments[:, :-1].ravel())
                assert sorted(surface[:-1]) == edges


def test_GroupElem_faces_of_a_volume_point_outward(subtests):
    for elemType in ElemType.get_3d():
        with subtests.test(elemType=str(elemType)):
            groupElem = reference_element(elemType)
            local = groupElem.get_local_coords()
            centroid = local.mean(0)

            for face in groupElem.faces:
                normal = _face_normal(local, face)
                assert np.dot(normal, centroid - local[face[0]]) < 0


def test_GroupElem_faces_of_a_face_start_counterclockwise(subtests):
    for elemType in ElemType.get_2d():
        with subtests.test(elemType=str(elemType)):
            groupElem = reference_element(elemType)
            local = np.pad(groupElem.get_local_coords(), ((0, 0), (0, 1)))

            assert sorted(groupElem.faces) == list(
                range(groupElem.num_nodes_per_element)
            )
            assert _face_normal(local, groupElem.faces)[2] > 0


def test_GroupElem_faces_of_a_line_is_empty():
    assert reference_element(ElemType.SEG3).faces.size == 0


def test_GroupElem_get_local_coords_lie_in_the_reference_element(subtests):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            local = reference_element(elemType).get_local_coords()

            gauss = Gauss(elemType, MatrixType.MASS).coord
            low = np.minimum(local.min(0), gauss.min(0))
            high = np.maximum(local.max(0), gauss.max(0))
            assert np.array_equal(low, local.min(0))
            assert np.array_equal(high, local.max(0))
            assert len({tuple(xi) for xi in local}) == local.shape[0]


# ----------------------------------------------------------------------------
# Gauss
# ----------------------------------------------------------------------------


def test_GroupElem_get_gauss_is_the_rule_of_the_element(subtests):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            gauss = reference_element(elemType).get_gauss(MatrixType.RIGI)

            assert np.array_equal(gauss.coord, Gauss(elemType, MatrixType.RIGI).coord)


def test_GroupElem_get_quadrature_weights_sum_to_the_reference_measure(subtests):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            weights = reference_element(elemType).get_quadrature_weights(
                MatrixType.MASS
            )

            reference = REFERENCE_MEASURES[elemType.topology]
            assert rel_error(weights.sum(), reference) < 1e-12


def test_GroupElem_get_quadrature_coordinates_maps_the_rule_affinely(subtests):
    """x = A ξ + b at every Gauss point, displaced by `displacement_matrix` if given."""
    b = np.array([1.0, -2.0, 3.0])
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            dim = reference_element(elemType).dim
            A = np.random.default_rng(dim).random((3, dim)) + np.eye(3)[:, :dim]
            groupElem = reference_element(elemType, A, b)
            xi_q = groupElem.get_gauss(MatrixType.MASS).coord

            x_e_q = groupElem.get_quadrature_coordinates(MatrixType.MASS)
            moved_e_q = groupElem.get_quadrature_coordinates(
                MatrixType.MASS, displacement_matrix=np.ones((groupElem.num_nodes, 3))
            )
            first_e_q = groupElem.get_quadrature_coordinates(
                MatrixType.MASS, np.array([0])
            )

            assert rel_error(np.asarray(x_e_q)[0], xi_q @ A.T + b) < 1e-12
            assert rel_error(moved_e_q - x_e_q, 1.0) < 1e-12
            assert np.array_equal(first_e_q, x_e_q)


def test_GroupElem_interpolate_e_q_is_exact_on_an_affine_field(
    mesh_of: MeshOf, subtests
):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            mesh = mesh_of(elemType)
            groupElem = _main(mesh)
            coord = mesh.coord
            x_e_q = np.asarray(groupElem.get_quadrature_coordinates(MatrixType.RIGI))

            scalar_e_q = groupElem.interpolate_e_q(1 + coord @ [1, 2, 3])
            vector_e_q = groupElem.interpolate_e_q(coord[:, :2].ravel())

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


def _affine(elemType: ElemType) -> tuple[_GroupElem, np.ndarray]:
    dim = reference_element(elemType).dim
    A = AFFINE[dim]
    return reference_element(elemType, A, b=(1, 2, 0)), A[:dim, :dim]


def test_GroupElem__get_jacobian_is_the_transposed_affine_map(subtests):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            groupElem, A = _affine(elemType)

            J_e_q = groupElem._get_jacobian(MatrixType.RIGI)

            expected = np.broadcast_to(A.T, J_e_q.shape)
            assert rel_error(J_e_q, expected) < 1e-12


def test_GroupElem__get_jacobian_of_a_face_in_space_keeps_its_area(subtests):
    """A unit-jacobian face rotated out of the plane."""
    c, s = np.cos(0.3), np.sin(0.3)
    R = np.array([[1, 0], [0, c], [0, s]])
    for elemType in ElemType.get_2d():
        with subtests.test(elemType=str(elemType)):
            groupElem = reference_element(elemType, R)

            jacobian_e_q = groupElem.get_jacobian_determinant(MatrixType.RIGI)

            assert groupElem.in_dim == 3
            assert rel_error(jacobian_e_q, 1.0) < 1e-12


def test_GroupElem__get_jacobian_of_a_point_is_none():
    groupElem = _point()

    assert groupElem._get_jacobian(MatrixType.RIGI) is None
    assert groupElem.get_jacobian_determinant(MatrixType.RIGI) is None
    assert groupElem.get_weighted_jacobian(MatrixType.RIGI) is None
    assert groupElem._get_inverse_jacobian(MatrixType.RIGI) is None


def test_GroupElem_get_jacobian_determinant_is_the_determinant_of_the_map(subtests):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            groupElem, A = _affine(elemType)
            det = np.linalg.det(A)

            jacobian_e_q = groupElem.get_jacobian_determinant(MatrixType.RIGI)
            signed_e_q = groupElem.get_jacobian_determinant(
                MatrixType.RIGI, absolute_values=False
            )

            assert rel_error(jacobian_e_q, abs(det)) < 1e-12
            assert rel_error(signed_e_q, det) < 1e-12


def test_GroupElem_get_weighted_jacobian_sums_to_the_measure(mesh_of: MeshOf, subtests):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            groupElem = _main(mesh_of(elemType))

            wJ_e_q = groupElem.get_weighted_jacobian(MatrixType.MASS)

            assert rel_error(wJ_e_q.sum(), MEASURES[groupElem.dim]) < 1e-12


def test_GroupElem__get_inverse_jacobian_inverts_J(subtests):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            groupElem, A = _affine(elemType)

            invJ_e_q = groupElem._get_inverse_jacobian(MatrixType.RIGI)

            expected = np.broadcast_to(np.linalg.inv(A.T), invJ_e_q.shape)
            assert rel_error(invJ_e_q, expected) < 1e-12


def _curved(elemType: ElemType, phi: Callable) -> _GroupElem:
    """One `elem_type` element whose nodes are `phi(ξ)`, ξ its reference coordinates as a (npe, dim) array."""
    xi = reference_element(elemType).get_local_coords()
    connect = np.arange(xi.shape[0])[np.newaxis]
    return GroupElemFactory.create(elemType, connect, phi(xi))


def test_GroupElem_get_jacobian_determinant_of_a_curved_line_or_face_is_its_metric(
    subtests,
):
    """x = (ξ, a(1 - ξ²), 0): |∂x/∂ξ| = √(1 + 4a²ξ²); x = (ξ, η, c(ξ² + η²)): √(1 + 4c²(ξ² + η²))."""
    a = c = 0.3
    for elemType in ElemType.get_1d() + ElemType.get_2d():
        if reference_element(elemType).order < 2:
            continue
        with subtests.test(elemType=str(elemType)):
            if elemType in ElemType.get_1d():
                groupElem = _curved(
                    elemType,
                    lambda xi: np.column_stack(
                        [xi[:, 0], a * (1 - xi[:, 0] ** 2), 0 * xi[:, 0]]
                    ),
                )
                xi_q = groupElem.get_gauss(MatrixType.RIGI).coord
                expected = np.sqrt(1 + 4 * a**2 * xi_q[:, 0] ** 2)
            else:
                groupElem = _curved(
                    elemType, lambda xi: np.column_stack([xi, c * (xi**2).sum(1)])
                )
                xi_q = groupElem.get_gauss(MatrixType.RIGI).coord
                expected = np.sqrt(1 + 4 * c**2 * (xi_q**2).sum(1))

            jacobian_e_q = groupElem.get_jacobian_determinant(MatrixType.RIGI)

            assert groupElem.dim < groupElem.in_dim
            assert rel_error(jacobian_e_q[0], expected) < 1e-12


def test_GroupElem_get_weighted_jacobian_of_a_circle_converges_at_order_four():
    """The SEG3 boundary of a TRI6 disc: |Σ wJ - 2π| drops ~16× per halving."""
    errors = []
    for meshSize in [0.4, 0.2]:
        circle = Circle((0, 0), 2, meshSize)
        mesh = circle.mesh_2d([], ElemType.TRI6)
        boundary = mesh.get_list_group_elem(1)[0]
        wJ_e_q = boundary.get_weighted_jacobian(MatrixType.MASS)
        errors.append(abs(wJ_e_q.sum() - 2 * np.pi))

    assert errors[0] / errors[1] > 12


# ----------------------------------------------------------------------------
# shape functions
# ----------------------------------------------------------------------------


def test_GroupElem__eval_functions_evaluates_each_function_at_each_point():
    functions = np.array(
        [[lambda x, y: x, lambda x, y: y], [lambda x, y: x * y, lambda x, y: 1]]
    )
    points = np.array([[1.0, 2.0], [3.0, 4.0]])

    values = _GroupElem._eval_functions(functions, points)

    assert values.shape == (2, 2, 2)
    assert np.array_equal(values[1], [[3, 12], [4, 1]])


def test_GroupElem__init_functions_gives_zeros_above_the_element_order(subtests):
    for elemType in [ElemType.SEG2, ElemType.TRI3, ElemType.TETRA4]:
        with subtests.test(elemType=str(elemType)):
            groupElem = reference_element(elemType)
            point = groupElem.get_local_coords()[:1]

            functions = groupElem._init_functions(2)

            assert functions.shape == (groupElem.num_nodes_per_element, groupElem.dim)
            assert not np.any(_GroupElem._eval_functions(functions, point))
            with pytest.raises(TypeError):
                groupElem._init_functions(1)


def test_GroupElem__N_is_the_kronecker_delta_at_the_nodes():
    """N_i(ξ_j) = δ_ij on the reference element."""
    groupElem = reference_element(ElemType.QUAD9)

    values = _GroupElem._eval_functions(
        groupElem._shape_functions(), groupElem.get_local_coords()
    )

    assert rel_error(values[:, 0], np.eye(groupElem.num_nodes_per_element)) < 1e-12


def test_GroupElem_get_shape_functions_ref_is_a_partition_of_unity():
    N_q = reference_element(ElemType.QUAD9).get_shape_functions_ref(MatrixType.MASS)

    assert rel_error(N_q.sum(-1), 1.0) < 1e-12


def test_GroupElem_get_shape_functions_rep_is_block_diagonal(subtests):
    groupElem = reference_element(ElemType.TRI6)
    N_q = groupElem.get_shape_functions_ref(MatrixType.MASS)
    for repeat in [1, 2, 3]:
        with subtests.test(repeat=repeat):
            N_rep = groupElem.get_shape_functions_rep(MatrixType.MASS, repeat)

            assert N_rep.shape == (
                N_q.shape[0],
                repeat,
                repeat * groupElem.num_nodes_per_element,
            )
            for r in range(repeat):
                assert np.array_equal(N_rep[:, r, r::repeat], N_q[:, 0])
                others = np.delete(
                    N_rep[:, r], np.arange(r, N_rep.shape[2], repeat), axis=1
                )
                assert not np.any(others)


def test_GroupElem_get_shape_functions_rep_of_a_point_is_none():
    groupElem = _point()

    assert groupElem.get_shape_functions_rep(MatrixType.MASS, 2) is None


def test_GroupElem__shape_gradients_sums_to_zero_at_the_nodes():
    groupElem = reference_element(ElemType.QUAD9)

    dN_n = _GroupElem._eval_functions(
        groupElem._shape_derivatives(1), groupElem.get_local_coords()
    )

    assert np.abs(dN_n.sum(-1)).max() < 1e-12


def test_GroupElem_get_shape_derivatives_ref_of_order_1_sums_to_zero():
    dN_q = reference_element(ElemType.QUAD9).get_shape_derivatives_ref(
        MatrixType.MASS, 1
    )

    assert np.abs(dN_q.sum(-1)).max() < 1e-12


def test_GroupElem_get_shape_derivatives_of_order_1_differentiates_the_coordinates_to_the_identity(
    mesh_of: MeshOf, subtests
):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            mesh = mesh_of(elemType)
            groupElem = _main(mesh)
            dim = groupElem.dim
            coord_e = mesh.coord[groupElem.connect][..., :dim]

            dN_e_q = groupElem.get_shape_derivatives(MatrixType.RIGI, 1)

            gradient = np.einsum("eqdn,enj->eqdj", dN_e_q, coord_e)
            identity = np.broadcast_to(np.eye(dim), gradient.shape)
            assert rel_error(gradient, identity, scale=1.0) < 1e-10


def test_GroupElem__shape_hessians_sums_to_zero_at_the_nodes():
    groupElem = reference_element(ElemType.QUAD9)

    ddN_n = _GroupElem._eval_functions(
        groupElem._shape_derivatives(2), groupElem.get_local_coords()
    )

    assert np.abs(ddN_n.sum(-1)).max() < 1e-10


def test_GroupElem_get_shape_derivatives_ref_of_order_2_sums_to_zero():
    ddN_q = reference_element(ElemType.QUAD9).get_shape_derivatives_ref(
        MatrixType.MASS, 2
    )

    assert np.abs(ddN_q.sum(-1)).max() < 1e-10


def _assert_second_derivative_of_x2(groupElem: _GroupElem) -> None:
    """∂²(x²)/∂x² = 2 at every point, 0 in the other second derivatives."""
    x_n = groupElem.coord[:, 0]

    values = groupElem.get_shape_derivatives(MatrixType.MASS, 2) @ x_n**2

    expected = np.zeros(groupElem.dim)
    expected[0] = 2
    expected = np.broadcast_to(expected, values.shape)
    assert rel_error(values, expected, scale=2.0) < 1e-10


def test_GroupElem_get_shape_derivatives_of_order_2_differentiates_a_square_twice(
    subtests,
):
    """∂²(x²)/∂x² = 2 on an axis-aligned element twice the reference size; x² needs order ≥ 2."""
    for elemType in [e for e in ALL if reference_element(e).order >= 2]:
        with subtests.test(elemType=str(elemType)):
            dim = reference_element(elemType).dim
            groupElem = reference_element(elemType, 2 * np.eye(3)[:, :dim], (1, 2, 3))

            _assert_second_derivative_of_x2(groupElem)


def test_GroupElem_get_shape_derivatives_of_order_2_differentiates_a_square_on_a_rotated_element(
    subtests,
):
    """∂²(x²)/∂x² = 2 once the reference axes are rotated, which needs the mixed derivatives."""
    for elemType in ElemType.get_2d() + ElemType.get_3d():
        if reference_element(elemType).order < 2:
            continue
        with subtests.test(elemType=str(elemType)):
            dim = reference_element(elemType).dim
            cos, sin = np.cos(0.5), np.sin(0.5)
            R = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
            groupElem = reference_element(elemType, 2 * R[:, :dim], (1, 2, 0))

            _assert_second_derivative_of_x2(groupElem)


def test_GroupElem_get_shape_derivatives_of_order_2_of_the_coordinates_vanishes_on_a_curved_element(
    subtests,
):
    """x interpolates itself on a curved element, so ∂²x/∂x² = 0 once the curvature term ∂²x/∂ξ² is in."""
    for elemType in ALL:
        if reference_element(elemType).order < 2:
            continue
        with subtests.test(elemType=str(elemType)):
            dim = reference_element(elemType).dim
            A = AFFINE[dim]

            def phi(xi: np.ndarray) -> np.ndarray:
                x = xi @ A.T
                x[:, 0] += 0.2 * xi[:, 0] * xi[:, -1] + 0.1 * xi[:, 0] ** 2
                return x

            groupElem = _curved(elemType, phi)

            ddN_e_q = groupElem.get_shape_derivatives(MatrixType.MASS, 2)

            values = ddN_e_q @ groupElem.coord[:, :dim]
            assert np.abs(values).max() < 1e-10


def test_GroupElem__shape_derivatives_of_order_3_sum_to_zero_at_the_nodes():
    groupElem = reference_element(ElemType.QUAD9)

    dddN_n = _GroupElem._eval_functions(
        groupElem._shape_derivatives(3), groupElem.get_local_coords()
    )

    assert np.abs(dddN_n.sum(-1)).max() < 1e-9


def test_GroupElem_get_shape_derivatives_ref_of_order_3_sums_to_zero():
    dddN_q = reference_element(ElemType.QUAD9).get_shape_derivatives_ref(
        MatrixType.MASS, 3
    )

    assert np.abs(dddN_q.sum(-1)).max() < 1e-9


def test_GroupElem__shape_derivatives_of_order_4_sum_to_zero_at_the_nodes():
    groupElem = reference_element(ElemType.QUAD9)

    ddddN_n = _GroupElem._eval_functions(
        groupElem._shape_derivatives(4), groupElem.get_local_coords()
    )

    assert np.abs(ddddN_n.sum(-1)).max() < 1e-9


def test_GroupElem_get_shape_derivatives_ref_of_order_4_sums_to_zero():
    ddddN_q = reference_element(ElemType.QUAD9).get_shape_derivatives_ref(
        MatrixType.MASS, 4
    )

    assert np.abs(ddddN_q.sum(-1)).max() < 1e-9


def test_GroupElem_get_shape_functions_ref_and_derivatives_of_a_point_are_none(
    subtests,
):
    groupElem = GroupElemFactory.create(
        ElemType.POINT, np.array([[0], [1]]), np.array([[0.0, 0, 0], [1, 0, 0]])
    )
    assert groupElem.get_shape_functions_ref(MatrixType.RIGI) is None
    for order in [1, 2, 3, 4]:
        with subtests.test(order=order):
            assert groupElem.get_shape_derivatives_ref(MatrixType.RIGI, order) is None


def test_GroupElem_get_shape_derivatives_rejects_an_order_outside_1_to_2(subtests):
    groupElem = reference_element(ElemType.QUAD9)
    for order in [0, 3, 4]:
        with subtests.test(order=order):
            with pytest.raises(ValueError, match="order must be 1 or 2"):
                groupElem.get_shape_derivatives(MatrixType.MASS, order)


def test_GroupElem_get_shape_derivatives_ref_rejects_an_order_outside_1_to_4(subtests):
    groupElem = reference_element(ElemType.QUAD9)
    for order in [0, 5, -1]:
        with subtests.test(order=order):
            with pytest.raises(ValueError, match="order must be 1, 2, 3 or 4"):
                groupElem.get_shape_derivatives_ref(MatrixType.MASS, order)
            with pytest.raises(ValueError, match="order must be 1, 2, 3 or 4"):
                groupElem._shape_derivatives(order)


# ----------------------------------------------------------------------------
# finite element matrices
# ----------------------------------------------------------------------------

DIM_2_3 = ElemType.get_2d() + ElemType.get_3d()


def _strain(dim: int) -> np.ndarray:
    E = np.array([[1.0, 0.2, -0.3], [0.2, -0.5, 0.4], [-0.3, 0.4, 2.0]])
    return E[:dim, :dim]


def _affine_displacement_e(mesh: Mesh, groupElem: _GroupElem, E: np.ndarray):
    """u = E x, as element dofs (ne, npe·dim)."""
    return affine(mesh.coord, E)[groupElem.get_assembly(E.shape[0])]


def test_GroupElem_get_strain_matrix_gives_the_mandel_strain_of_an_affine_displacement(
    mesh_of: MeshOf, subtests
):
    for elemType in DIM_2_3:
        with subtests.test(elemType=str(elemType)):
            mesh = mesh_of(elemType)
            groupElem = _main(mesh)
            E = _strain(groupElem.dim)
            u_e = _affine_displacement_e(mesh, groupElem, E)

            B_e_q = groupElem.get_strain_matrix(MatrixType.RIGI)

            strain_e_q = np.einsum("eqij,ej->eqi", B_e_q, u_e)
            expected = np.broadcast_to(mandel(E), strain_e_q.shape)
            assert rel_error(strain_e_q, expected) < 1e-10


def test_GroupElem_get_reaction_part_sums_to_Ndpn_times_the_measure(
    mesh_of: MeshOf, subtests
):
    for elemType in DIM_2_3:
        for dpn in [1, 2]:
            with subtests.test(elemType=str(elemType), num_dofs_per_node=dpn):
                groupElem = _main(mesh_of(elemType))

                reactionPart_e_q = groupElem.get_reaction_part(MatrixType.MASS, dpn)

                assert (
                    reactionPart_e_q.shape[-1] == groupElem.num_nodes_per_element * dpn
                )
                expected = dpn * MEASURES[groupElem.dim]
                assert rel_error(reactionPart_e_q.sum(), expected) < 1e-12


def test_GroupElem_get_diffusion_part_integrates_the_gradient_energy(
    mesh_of: MeshOf, subtests
):
    """fᵀ ∫ ∇Nᵀ ∇N dΩ f = measure · |a|² for f = a·x."""
    for elemType in DIM_2_3:
        with subtests.test(elemType=str(elemType)):
            mesh = mesh_of(elemType)
            groupElem = _main(mesh)
            dim = groupElem.dim
            a = np.array([1.0, -2.0, 0.5])[:dim]
            f_e = affine(mesh.coord, a)[groupElem.connect]

            diffusePart_e_q = groupElem.get_diffusion_part(MatrixType.RIGI)
            dN_e_q = groupElem.get_shape_derivatives(MatrixType.RIGI, 1)

            energy = np.einsum("ei,eqid,eqdj,ej->", f_e, diffusePart_e_q, dN_e_q, f_e)
            assert rel_error(energy, MEASURES[dim] * a @ a) < 1e-10


def test_GroupElem_get_source_part_sums_to_Ndpn_times_the_measure(
    mesh_of: MeshOf, subtests
):
    for elemType in DIM_2_3:
        for dpn in [1, 3]:
            with subtests.test(elemType=str(elemType), num_dofs_per_node=dpn):
                groupElem = _main(mesh_of(elemType))

                sourcePart_e_q = groupElem.get_source_part(MatrixType.MASS, dpn)

                assert sourcePart_e_q.shape[-2:] == (
                    groupElem.num_nodes_per_element * dpn,
                    dpn,
                )
                expected = dpn * MEASURES[groupElem.dim]
                assert rel_error(sourcePart_e_q.sum(), expected) < 1e-12


def test_GroupElem_get_gradient_of_an_affine_displacement_is_its_matrix(
    mesh_of: MeshOf, subtests
):
    G = _strain(3) + np.array([[0, 1, 0], [-1, 0, 0.5], [0, 0, 0]])
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            mesh = mesh_of(elemType)
            groupElem = _main(mesh)
            dim = groupElem.dim
            u = affine(mesh.coord, G[:dim, :dim])

            grad_e_q = groupElem.get_gradient(u)

            expected = np.zeros((3, 3))
            expected[:dim, :dim] = G[:dim, :dim]
            expected = np.broadcast_to(expected, grad_e_q.shape)
            assert rel_error(grad_e_q, expected) < 1e-10


def test_GroupElem_get_gradient_rejects_a_field_of_the_wrong_size():
    groupElem = reference_element(ElemType.TRI3)

    with pytest.raises(AssertionError):
        groupElem.get_gradient(np.ones(4))


# ----------------------------------------------------------------------------
# nodes and elements
# ----------------------------------------------------------------------------


def test_GroupElem_get_elements_nodes_exclusively_or_not(grid: Mesh):
    groupElem = grid.group_elem
    corner = groupElem.get_nodes_conditions(lambda x, y, z: (x <= 1) & (y <= 1))

    only = groupElem.get_elements_nodes(corner)
    touching = groupElem.get_elements_nodes(list(corner), exclusively=False)

    assert only.size == 1
    assert touching.size == 4
    assert set(only) <= set(touching)


def test_GroupElem_get_elements_nodes_ignores_nodes_beyond_the_mesh():
    """A group using nodes 5 and 6 of 7 keeps them when node 99 comes along."""
    groupElem = GroupElemFactory.create(
        ElemType.SEG2, np.array([[5, 6]]), np.zeros((7, 3))
    )

    elements = groupElem.get_elements_nodes(np.array([5, 6, 99]))

    assert np.array_equal(elements, [0])


def test_GroupElem_get_nodes_conditions_selects_by_coordinates(grid: Mesh):
    nodes = grid.group_elem.get_nodes_conditions(lambda x, y, z: x == 0)

    assert nodes.size == 4
    assert np.all(grid.coord[nodes, 0] == 0)


def test_GroupElem_get_nodes_conditions_needs_a_boolean_of_x_y_z(grid: Mesh):
    groupElem = grid.group_elem

    assert groupElem.get_nodes_conditions(lambda x, y, z: x) is None
    assert groupElem.get_nodes_conditions(lambda x: x == 0) is None


def test_GroupElem_get_nodes_point_within_tolerance():
    """A point off by round-off finds its node, a point one tolerance away finds none."""
    groupElem = _segments([(0, 0, 0), (1, 1, 0)])

    with np.errstate(all="raise"):
        nodes = groupElem.get_nodes_point((1 + 1e-9, 1))

    assert np.array_equal(nodes, [1])
    assert np.array_equal(groupElem.get_nodes_point((0, 0)), [0])
    assert groupElem.get_nodes_point((1 + 1e-3, 1)).size == 0


def test_GroupElem_get_nodes_line_selects_the_nodes_on_the_segment(grid: Mesh):
    line = Line((1, 0), (1, 2))

    nodes = grid.group_elem.get_nodes_line(line)

    assert np.array_equal(np.sort(grid.coord[nodes, 1]), [0, 1, 2])
    assert np.all(grid.coord[nodes, 0] == 1)


def test_GroupElem_get_nodes_domain_selects_the_nodes_in_the_box(grid: Mesh):
    domain = Domain((1, 1), (2, 3))

    nodes = grid.group_elem.get_nodes_domain(domain)

    assert nodes.size == 6


def test_GroupElem_get_nodes_circle_selects_in_or_on_the_circle(grid: Mesh, subtests):
    """Radius 1 around a node: itself and its four neighbours."""
    circle = Circle((2, 1), 2)
    for onlyOnEdge, count in [(False, 5), (True, 4)]:
        with subtests.test(onlyOnEdge=onlyOnEdge):
            nodes = grid.group_elem.get_nodes_circle(circle, onlyOnEdge)

            assert nodes.size == count


def test_GroupElem_get_nodes_cylinder_selects_through_the_thickness(
    slab: Mesh, subtests
):
    circle = Circle((2, 1), 2)
    for onlyOnEdge, count in [(False, 5 * 3), (True, 4 * 3)]:
        with subtests.test(onlyOnEdge=onlyOnEdge):
            nodes = slab.group_elem.get_nodes_cylinder(circle, only_on_edge=onlyOnEdge)

            assert nodes.size == count


def test_GroupElem_get_nodes_cylinder_along_another_axis(slab: Mesh):
    """Radius 1 around the x = 2, z = 1 line, along y: 5 nodes per y layer."""
    circle = Circle((2, 0, 1), 2, n=(0, 1, 0))

    nodes = slab.group_elem.get_nodes_cylinder(circle, direction=[0, 1, 0])

    assert nodes.size == 5 * 4
    distances = np.linalg.norm(slab.coord[nodes][:, [0, 2]] - [2, 1], axis=1)
    assert np.all(distances <= 1 + 1e-12)


def test_GroupElem_get_nodes_cylinder_tilted_from_its_circle(slab: Mesh):
    """A circle in the xy plane swept along y selects within |x - 2| ≤ 1 at z = 1 only... and nothing outside the radius."""
    circle = Circle((2, 1, 1), 2)

    nodes = slab.group_elem.get_nodes_cylinder(circle, direction=[0, 1, 0])

    distances = np.linalg.norm(slab.coord[nodes][:, [0, 2]] - [2, 1], axis=1)
    assert nodes.size > 0 and np.all(distances <= 1 + 1e-12)


def test_GroupElem_set_tag_tags_the_nodes_and_their_elements(grid: Mesh):
    groupElem = grid.copy().group_elem
    corner = groupElem.get_nodes_conditions(lambda x, y, z: (x <= 1) & (y <= 1))

    groupElem.set_tag(corner, "corner")
    groupElem.set_tag(corner, "picked", np.array([0, 1]))
    groupElem.set_tag(np.array([], dtype=int), "nothing")

    assert np.array_equal(groupElem.get_nodes_tag("corner"), corner)
    assert groupElem.get_elements_tag("corner").size == 1
    assert np.array_equal(groupElem.get_elements_tag("picked"), [0, 1])
    assert "nothing" not in groupElem.node_tags


def test_GroupElem_set_tag_rejects_out_of_range_nodes_or_elements(grid: Mesh):
    groupElem = grid.copy().group_elem

    with pytest.raises(Exception, match="nodes must be"):
        groupElem.set_tag(np.array([grid.num_nodes]), "out")
    with pytest.raises(Exception, match="elements must be"):
        groupElem.set_tag(np.array([0]), "out", np.array([grid.num_elements]))
    with pytest.raises(Exception, match="1D array of integers"):
        groupElem.set_tag(np.array([0]), "out", np.array([0.5]))


def test_GroupElem_node_tags_lists_the_node_tags(grid: Mesh):
    assert grid.get_list_group_elem(0)[0].node_tags == ["P0", "P1", "P2", "P3"]
    assert grid.get_list_group_elem(1)[0].node_tags == ["L0", "L1", "L2", "L3"]
    assert grid.group_elem.node_tags == ["S0"]


def test_GroupElem__dict_nodes_tags_maps_tags_to_nodes(grid: Mesh):
    points = grid.get_list_group_elem(0)[0]

    tags = points._dict_nodes_tags

    assert list(tags) == points.node_tags
    assert np.array_equal(tags["P2"], grid.nodes_point((4, 3)))


def test_GroupElem_element_tags_lists_the_element_tags(grid: Mesh):
    assert grid.group_elem.element_tags == ["S0"]


def test_GroupElem__dict_elements_tags_maps_tags_to_elements(grid: Mesh):
    tags = grid.group_elem._dict_elements_tags

    assert np.array_equal(np.sort(tags["S0"]), np.arange(grid.num_elements))


def test_GroupElem_get_elements_tag_and_get_nodes_tag_reject_an_unknown_tag(subtests):
    groupElem = _segments([(0, 0, 0), (1, 0, 0)])
    groupElem.set_tag(np.array([0, 1]), "L0")
    for name in ["get_elements_tag", "get_nodes_tag"]:
        with subtests.test(name=name):
            assert getattr(groupElem, name)("L0").size > 0
            with pytest.raises(KeyError, match="L1"):
                getattr(groupElem, name)("L1")


def test_GroupElem_get_elements_tag_gives_the_tagged_elements(grid: Mesh):
    edges = grid.get_list_group_elem(1)[0]

    elements = edges.get_elements_tag("L0")

    assert elements.size == 4
    assert np.all(edges.coord[edges._nodes_idx[edges.connect[elements]], 1] == 0)


def test_GroupElem_get_nodes_tag_gives_the_tagged_nodes(grid: Mesh):
    nodes = grid.get_list_group_elem(1)[0].get_nodes_tag("L1")

    assert np.all(grid.coord[nodes, 0] == 4)


def test_GroupElem_locates_sol_e_reads_nodal_or_dof_values(grid: Mesh):
    groupElem = grid.group_elem
    connect = groupElem.connect
    scalar = np.arange(grid.num_nodes, dtype=float)
    vector = np.arange(2 * grid.num_nodes, dtype=float)

    assert np.array_equal(groupElem.locates_sol_e(scalar), connect)
    assert np.array_equal(groupElem.locates_sol_e(vector), groupElem.get_assembly(2))
    assert np.array_equal(groupElem.locates_sol_e(scalar, 1), connect)
    with pytest.raises(Exception, match="Wrong dimension"):
        groupElem.locates_sol_e(np.ones(grid.num_nodes + 1))


def test_GroupElem_get_points_in_elem_finds_the_centroid_but_not_a_far_point(subtests):
    """POINT takes its own branch."""
    quad = reference_element(ElemType.QUAD9, 2 * np.eye(3)[:, :2], (1, 2, 3))
    for groupElem, inside in [(quad, quad.center), (_point(), np.ones(3))]:
        with subtests.test(elemType=str(groupElem.elem_type)):
            points = np.array([inside, inside + 10])

            assert np.array_equal(groupElem.get_points_in_elem(points, 0), [0])
            assert groupElem.get_points_in_elem(np.empty((0, 3)), 0).size == 0


def _gauss_points(mesh: Mesh) -> tuple[_GroupElem, np.ndarray, np.ndarray]:
    """Interior points of each element: its mass rule, or 8 points for prisms, whose 6-point rule sits on the edges."""
    groupElem = _main(mesh)
    matrixType = (
        MatrixType.order(3) if groupElem.topology == "PRISM" else MatrixType.MASS
    )
    xi_q = Gauss(groupElem.elem_type, matrixType).coord  # type: ignore [arg-type]
    N_q = _GroupElem._eval_functions(groupElem._shape_functions(), xi_q)[:, 0]
    x_e_q = np.einsum("qn,end->eqd", N_q, mesh.coord[groupElem.connect])
    return groupElem, x_e_q.reshape(-1, 3), xi_q


def test_GroupElem_get_mapping_finds_each_gauss_point_in_its_element(
    mesh_of: MeshOf, subtests
):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            groupElem, points, xi_q = _gauss_points(mesh_of(elemType))
            nq = xi_q.shape[0]

            nodes, elements, connect_e_n, coordInElem = groupElem.get_mapping(
                points, need_coordinates=True
            )

            assert np.array_equal(nodes, np.arange(points.shape[0]))
            assert np.array_equal(elements, groupElem.elements)
            assert all(
                np.array_equal(c, e * nq + np.arange(nq))
                for e, c in zip(elements, connect_e_n)
            )
            expected = np.tile(xi_q, (groupElem.num_elements, 1))
            assert rel_error(coordInElem, expected, scale=1.0) < 1e-8


def test_GroupElem_get_mapping_on_given_elements_of_a_distorted_mesh():
    """Distorted elements take the iterative inverse mapping."""
    contour = Domain((0, 0), (2, 2), 1.0)
    mesh = contour.mesh_2d([], ElemType.QUAD4, is_organised=True)
    coord = mesh.coord
    coord[(coord[:, 0] == 1) & (coord[:, 1] == 1), :2] = [1.3, 0.8]
    mesh.coord = coord
    groupElem, points, xi_q = _gauss_points(mesh)

    nodes, elements, _, coordInElem = groupElem.get_mapping(
        points, np.array([0]), need_coordinates=True
    )

    assert np.array_equal(elements, [0])
    assert np.array_equal(nodes, np.arange(4))
    assert rel_error(coordInElem[:4], xi_q, scale=1.0) < 1e-8
    assert np.all(np.isinf(coordInElem[4:]))


def test_GroupElem__get_xi_inverts_the_mapping_of_every_element(
    mesh_of: MeshOf, subtests
):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            groupElem, points, xi_q = _gauss_points(mesh_of(elemType))
            elements_n = groupElem.elements.repeat(xi_q.shape[0])

            xi_n = groupElem._get_xi(points, elements_n)

            expected = np.tile(xi_q, (groupElem.num_elements, 1))
            assert rel_error(xi_n, expected, scale=1.0) < 1e-8


def test_GroupElem__get_xi_solves_a_bilinear_element():
    coord = np.array([[0, 0, 0], [2, 0, 0], [3, 2, 0], [0, 1, 0]], dtype=float)
    groupElem = GroupElemFactory.create(ElemType.QUAD4, np.array([[0, 1, 2, 3]]), coord)
    xi = np.array([[0.3, -0.4]])
    x = _GroupElem._eval_functions(groupElem._shape_functions(), xi)[:, 0] @ coord

    assert rel_error(groupElem._get_xi(x, np.array([0])), xi, scale=1.0) < 1e-12


def test_GroupElem__get_xi_solves_a_curved_element_with_a_constant_jacobian():
    # x = ξ + 0.4 η², y = η: det J = 1 everywhere, yet the map is not affine
    local = reference_element(ElemType.TRI6).coord[:, :2]
    coord = np.column_stack(
        [local[:, 0] + 0.4 * local[:, 1] ** 2, local[:, 1], 0 * local[:, 0]]
    )
    groupElem = GroupElemFactory.create(ElemType.TRI6, np.arange(6)[None], coord)
    xi = np.array([[0.2, 0.6]])
    x = _GroupElem._eval_functions(groupElem._shape_functions(), xi)[:, 0] @ coord

    assert rel_error(groupElem._get_xi(x, np.array([0])), xi, scale=1.0) < 1e-12


def test_GroupElem__get_xi_solves_a_curved_tetrahedron():
    groupElem = _curved(
        ElemType.TETRA10,
        lambda xi: (
            xi
            + 0.2 * np.column_stack([xi[:, 1] * xi[:, 2], xi[:, 0] ** 2, 0 * xi[:, 0]])
        ),
    )
    xi = np.array([[0.2, 0.3, 0.1]])
    x = (
        _GroupElem._eval_functions(groupElem._shape_functions(), xi)[:, 0]
        @ groupElem.coord
    )

    assert rel_error(groupElem._get_xi(x, np.array([0])), xi, scale=1.0) < 1e-12


def test_GroupElem__get_xi_projects_on_a_curved_line_or_face(subtests):
    """A point off a curved element in space, along its normal at ξ, gives back ξ: the closest point, not a projection on the chord."""
    a = 0.3
    for elemType, phi, xi, normal in [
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
        with subtests.test(elemType=str(elemType)):
            groupElem = _curved(elemType, phi)
            x = (
                _GroupElem._eval_functions(groupElem._shape_functions(), xi)[:, 0]
                @ groupElem.coord
            )
            x += 0.05 * normal / np.linalg.norm(normal)

            assert rel_error(groupElem._get_xi(x, np.array([0])), xi, scale=1.0) < 1e-12


def test_GroupElem_get_points_in_elem_includes_the_boundary(subtests):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            groupElem = reference_element(elemType)
            corner = groupElem.coord[groupElem.connect[0, 0]]
            points = np.array([corner, groupElem.center, corner - 0.5])

            assert np.array_equal(groupElem.get_points_in_elem(points, 0), [0, 1])


def test_GroupElem_get_points_in_elem_needs_the_point_on_a_lower_dimensional_element():
    segment = _segments([[0, 0, 0], [2, 0, 0]])
    points = np.array([[1, 0, 0], [1, 1e-3, 0], [3, 0, 0]], dtype=float)

    assert np.array_equal(segment.get_points_in_elem(points, 0), [0])


def test_GroupElem__get_all_containing_elements_lists_a_point_on_a_shared_edge_in_both_elements(
    grid: Mesh,
):
    points = np.array([[1, 0.5, 0], [10, 10, 0]], dtype=float)

    nodes, elements, xi, refDistance = grid.group_elem._get_all_containing_elements(
        points
    )

    assert np.array_equal(nodes, [0, 0])
    assert np.unique(elements).size == 2
    assert np.allclose(refDistance, 0) and xi.shape == (2, 2)


def test_GroupElem__get_containing_elements_keeps_the_most_inside_element():
    """Overlapping segments [0, 2] and [1, 3]: x = 1.2 is deeper in the first."""
    coord = np.array([[0, 0, 0], [2, 0, 0], [1, 0, 0], [3, 0, 0]], dtype=float)
    groupElem = GroupElemFactory.create(
        ElemType.SEG2, np.array([[0, 1], [2, 3]]), coord
    )
    points = np.array([[1.2, 0, 0]])

    assert groupElem._get_containing_elements(points)[0][0] == 0
    keep = lambda nodes_p, elements_p: elements_p == 1  # noqa: E731
    assert groupElem._get_containing_elements(points, keep=keep)[0][0] == 1


def test_GroupElem__get_containing_elements_finds_the_element_and_its_xi(grid: Mesh):
    groupElem = grid.group_elem
    points = np.array([[1.2, 0.5, 0], [10, 10, 0]])

    elem_n, xi_n = groupElem._get_containing_elements(points)

    assert groupElem.get_points_in_elem(points[:1], elem_n[0]).size == 1
    N = _GroupElem._eval_functions(groupElem._shape_functions(), xi_n[:1])[0, 0]
    assert rel_error(N @ grid.coord[groupElem.connect[elem_n[0]]], points[0]) < 1e-12
    assert elem_n[1] == -1 and np.all(np.isinf(xi_n[1]))


def test_GroupElem__get_containing_elements_raises_on_an_unknown_topology(
    grid: Mesh, monkeypatch: pytest.MonkeyPatch
):
    groupElem = grid.group_elem
    monkeypatch.setattr(type(groupElem), "topology", property(lambda self: "PYRA"))

    with pytest.raises(ValueError, match="PYRA"):
        groupElem._get_containing_elements(np.array([[1.2, 0.5, 0]]))


# ----------------------------------------------------------------------------
# factory
# ----------------------------------------------------------------------------


def test_GroupElemFactory_creates_the_element_class(subtests):
    for elemType in [ElemType.POINT] + ALL:
        with subtests.test(elemType=str(elemType)):
            groupElem = reference_element(elemType)

            assert type(groupElem).__name__ == elemType.name


def test_GroupElemFactory_get_elem_infos_reads_the_gmsh_table():
    assert GroupElemFactory.get_elem_infos(9) == (ElemType.TRI6, 6, 2, 2, 3, 3, 0, 0)
    with pytest.raises(KeyError):
        GroupElemFactory.get_elem_infos(7)


def test_GroupElemFactory__Create_builds_from_a_gmsh_id():
    groupElem = GroupElemFactory._create(3, np.array([[0, 1, 2, 3]]), np.zeros((4, 3)))

    assert groupElem.elem_type is ElemType.QUAD4


def test_GroupElemFactory_Create_rejects_an_unknown_type():
    with pytest.raises(KeyError):
        GroupElemFactory.create("PYRA5", np.array([[0]]), np.zeros((1, 3)))  # type: ignore [arg-type]


def test_GroupElemFactory__get_2d_element_types_are_the_faces_of_the_mesh(subtests):
    for elemType in ElemType.get_3d():
        with subtests.test(elemType=str(elemType)):
            contour = Domain((0, 0), (1, 1), 1.0)
            mesh = contour.mesh_extrude([], (0, 0, 1), [1], elemType, is_organised=True)

            types = GroupElemFactory._get_2d_element_types(elemType)

            assert {g.elem_type for g in mesh.get_list_group_elem(2)} == set(types)


def test_GroupElemFactory__get_2d_element_types_needs_a_volume():
    with pytest.raises(AssertionError):
        GroupElemFactory._get_2d_element_types(ElemType.TRI3)


def test_GroupElemFactory__get_reference_element_is_one_per_type(subtests):
    for elemType in ALL:
        with subtests.test(elemType=str(elemType)):
            element = GroupElemFactory._get_reference_element(elemType)

            assert element.elem_type == elemType
            assert element is GroupElemFactory._get_reference_element(elemType)
