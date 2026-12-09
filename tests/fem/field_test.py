# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import operator

import pytest
import numpy as np

from easyfea.fem import ElemType, MatrixType, Mesh, FeArray, Field, sym_grad, trace
from easyfea.geoms import Domain

from tests._numerics import affine, rel_error

G = np.array([[0.1, 0.2], [-0.3, 0.4]])
"""gradient of the affine vector field x ↦ G x"""


@pytest.fixture(scope="module")
def mesh() -> Mesh:
    """2 × 1 TRI6 rectangle."""
    contour = Domain((0, 0), (2, 1), 0.5)
    return contour.create_mesh_2d([], ElemType.TRI6, is_organised=True)


def _shape_function(field: Field) -> np.ndarray:
    """N of the active node at the quadrature points, (ne, nq)."""
    N_q = field.group_elem.get_shape_functions_ref(field.matrix_type)[
        :, 0, field._get_current_active_node()
    ]
    return np.broadcast_to(N_q, (field.group_elem.num_elements, N_q.size))


def test_field_needs_a_group_and_a_ndpn_within_its_dimension(mesh: Mesh):
    with pytest.raises(AssertionError):
        Field(mesh, 1)  # type: ignore [arg-type]
    with pytest.raises(AssertionError):
        Field(mesh.group_elem, 3)


@pytest.mark.parametrize("dpn", [1, 2])
def test_field_value_is_the_active_shape_function_on_the_active_dof(
    mesh: Mesh, dpn: int
):
    field = Field(mesh.group_elem, dpn)
    field._set_current_active_node(2)
    field._set_current_active_dof(dpn - 1)

    values = np.asarray(field())

    assert values.shape == (*_shape_function(field).shape, dpn)
    assert np.array_equal(values[..., dpn - 1], _shape_function(field))
    assert not np.any(values[..., : dpn - 1])


OPERATORS = {
    "*": operator.mul,
    "+": operator.add,
    "-": operator.sub,
    "/": operator.truediv,
}


@pytest.mark.parametrize("op", OPERATORS.values(), ids=OPERATORS.keys())
def test_field_arithmetic_acts_on_its_value_in_either_order(mesh: Mesh, op):
    field = Field(mesh.group_elem, 1)
    N = np.asarray(field())

    assert rel_error(op(field, 2.0), op(N, 2.0)) < 1e-12
    assert rel_error(op(2.0, field), op(2.0, N)) < 1e-12


def test_field_matmul_acts_on_its_value_in_either_order(mesh: Mesh):
    field = Field(mesh.group_elem, 2)
    field._set_current_active_dof(1)
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    value = np.asarray(field())

    assert rel_error(field @ A, value @ A, scale=1.0) < 1e-12
    assert rel_error(A @ field, value @ A.T, scale=1.0) < 1e-12


def test_field_group_elem_is_the_given_group(mesh: Mesh):
    assert Field(mesh.group_elem, 1).group_elem is mesh.group_elem


def test_field_ndpn_is_the_given_one(mesh: Mesh):
    assert Field(mesh.group_elem, 2).num_dofs_per_node == 2


def test_field_matrix_type_sets_the_quadrature_points(mesh: Mesh):
    rigi = Field(mesh.group_elem, 1, MatrixType.RIGI)
    mass = Field(mesh.group_elem, 1)

    assert rigi.matrix_type == MatrixType.RIGI and mass.matrix_type == MatrixType.MASS
    assert rigi().shape[1] < mass().shape[1]


def test_field_get_coords_are_the_quadrature_point_coordinates(mesh: Mesh):
    field = Field(mesh.group_elem, 1)
    expected = np.asarray(mesh.group_elem.get_quadrature_coordinates(MatrixType.MASS))

    x, y, z = field.get_coords()

    assert np.array_equal(np.asarray(field.get_coords(concatenate=True)), expected)
    assert np.array_equal(np.stack([x, y, z], -1), expected)


def test_field_copy_is_independent(mesh: Mesh):
    field = Field(mesh.group_elem, 1)

    copied = field.copy()
    copied._set_current_active_node(1)
    copied._get_dofs_values()[:] = 1

    assert field._get_current_active_node() == 0
    assert not np.any(field._get_dofs_values())


def test_field__get_current_active_node_starts_at_zero(mesh: Mesh):
    assert Field(mesh.group_elem, 1)._get_current_active_node() == 0


def test_field__set_current_active_node_stays_within_the_element(mesh: Mesh):
    field = Field(mesh.group_elem, 1)

    field._set_current_active_node(5)

    assert field._get_current_active_node() == 5
    with pytest.raises(AssertionError):
        field._set_current_active_node(6)


def test_field__get_current_active_dof_starts_at_zero(mesh: Mesh):
    assert Field(mesh.group_elem, 2)._get_current_active_dof() == 0


def test_field__set_current_active_dof_stays_within_ndpn(mesh: Mesh):
    field = Field(mesh.group_elem, 2)

    field._set_current_active_dof(1)

    assert field._get_current_active_dof() == 1
    with pytest.raises(AssertionError):
        field._set_current_active_dof(2)


def test_field__get_dofs_values_starts_at_zero(mesh: Mesh):
    values = Field(mesh.group_elem, 2)._get_dofs_values()

    assert values.shape == (2 * mesh.num_nodes,) and not np.any(values)


def test_field__set_dofs_values_needs_one_value_per_dof(mesh: Mesh):
    field = Field(mesh.group_elem, 2)

    field._set_dofs_values(np.ones(2 * mesh.num_nodes))

    assert np.all(field._get_dofs_values() == 1)
    with pytest.raises(AssertionError):
        field._set_dofs_values(np.ones(mesh.num_nodes))


def test_field_dot_contracts_the_values(mesh: Mesh):
    u, v = Field(mesh.group_elem, 2), Field(mesh.group_elem, 2)
    v._set_current_active_dof(1)

    assert rel_error(u.dot(u), _shape_function(u) ** 2) < 1e-12
    assert not np.any(u.dot(v))


def test_field_ddot_contracts_the_gradients(mesh: Mesh):
    u = Field(mesh.group_elem, 2)
    dN = np.asarray(mesh.group_elem.get_shape_derivatives(MatrixType.MASS, 1))[..., 0]

    assert rel_error(u.grad.ddot(u.grad), (dN**2).sum(-1)) < 1e-12
    with pytest.raises(ValueError):
        u.ddot(u)


@pytest.mark.parametrize("dpn", [1, 2])
def test_field_grad_of_the_shape_functions_reproduces_the_coordinates(
    mesh: Mesh, dpn: int
):
    """Σₙ xₙ ⊗ ∇Nₙ = I: the gradient of x is the identity."""
    field = Field(mesh.group_elem, dpn)
    connect = mesh.group_elem.connect

    total = 0.0
    for node in range(mesh.group_elem.num_nodes_per_element):
        field._set_current_active_node(node)
        grad = np.asarray(field.grad)
        if dpn == 2:
            grad = grad[..., field._get_current_active_dof()]
        total += np.einsum("ei,eqj->eqij", mesh.coord[connect[:, node], :2], grad)

    assert rel_error(total, np.broadcast_to(np.eye(2), total.shape), scale=1.0) < 1e-10


def test_field_grad_while_evaluated_is_the_field_gradient(mesh: Mesh):
    field = Field(mesh.group_elem, 2)

    grad_e = field.evaluate_at_elements(lambda u: u.grad, affine(mesh.coord, G))

    assert rel_error(grad_e, np.broadcast_to(G, grad_e.shape)) < 1e-10


def test_field_evaluate_e_gives_element_means_or_quadrature_values(mesh: Mesh):
    field = Field(mesh.group_elem, 2)
    x_e_q = np.asarray(field.get_coords(concatenate=True))[..., :2]

    values_e = field.evaluate_at_elements(lambda u: u() * 1.0, affine(mesh.coord, G))
    values_e_q = field.evaluate_at_elements(
        lambda u: u() * 1.0, affine(mesh.coord, G), False
    )

    assert rel_error(values_e_q, x_e_q @ G.T) < 1e-12
    assert rel_error(values_e, (x_e_q @ G.T).mean(1)) < 1e-12


def test_field_evaluate_e_needs_a_fe_array(mesh: Mesh):
    field = Field(mesh.group_elem, 1)

    with pytest.raises(AssertionError):
        field.evaluate_at_elements(lambda u: 1.0, np.zeros(mesh.num_nodes))  # type: ignore [arg-type, return-value]


def test_field_evaluate_n_gives_nodal_values(mesh: Mesh):
    field = Field(mesh.group_elem, 2)

    values_n = field.evaluate_at_nodes(lambda u: trace(u.grad), affine(mesh.coord, G))

    assert values_n.shape == (mesh.num_nodes,)
    assert rel_error(values_n, np.trace(G)) < 1e-10


@pytest.mark.parametrize("dpn", [1, 2])
def test_field_interpolate_is_exact_on_an_affine_field(mesh: Mesh, dpn: int):
    field = Field(mesh.group_elem, 1)
    values = affine(mesh.coord, G).reshape(-1, 2)[:, :dpn].ravel()
    x_e_q = np.asarray(field.get_coords(concatenate=True))[..., :2]

    values_e_q = field.interpolate(values)

    assert isinstance(values_e_q, FeArray)
    assert rel_error(values_e_q, (x_e_q @ G.T)[..., :dpn]) < 1e-12


def test_sym_grad_is_the_symmetric_gradient(mesh: Mesh):
    field = Field(mesh.group_elem, 2)

    strain_e = field.evaluate_at_elements(sym_grad, affine(mesh.coord, G))

    expected = (G + G.T) / 2
    assert rel_error(strain_e, np.broadcast_to(expected, strain_e.shape)) < 1e-10
