# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Patch tests: on an L × H rectangle, the mass and `LinearForm(1)` sum to the area, and the stiffness of an affine field is exact."""

import pickle

import pytest
import numpy as np

from easyfea.fem import ElemType, Mesh, Field, BiLinearForm, LinearForm

from tests._numerics import rel_error

AREA = 2.0


@pytest.fixture
def meshes(mesh_of) -> list[Mesh]:
    """2 × 1 rectangle of each 2D element type."""
    return [mesh_of(elem_type) for elem_type in ElemType.get_list_elem_type(2)]


MASS = BiLinearForm(lambda u, v: u.dot(v))
ONE = LinearForm(lambda v: 1.0 * v)
FORMS = {"BiLinearForm": (MASS, 2), "LinearForm": (ONE, 1)}


@BiLinearForm
def _decorated(u, v):
    return u.dot(v)


def _plain(v):
    return 2.0 * v


def test_form_decorated_pickles_as_itself():
    assert pickle.loads(pickle.dumps(_decorated)) is _decorated


def test_form_of_a_named_function_pickles_by_value():
    form = LinearForm(_plain)

    copy = pickle.loads(pickle.dumps(form))

    assert copy is not form and copy._form is _plain


def test_form_calls_its_function():
    form = BiLinearForm(lambda u, v: u + v)

    assert form(1, 2) == 3


def test_form_integrate_e_sums_to_the_area(meshes: list[Mesh], subtests):
    for mesh in meshes:
        for form_name, (form, rank) in FORMS.items():
            with subtests.test(elem_type=str(mesh.elem_type), form=form_name):
                field = Field(mesh.group_elem, 1)

                values_e = form.integrate_over_elements(field)

                assert (
                    values_e.shape
                    == (mesh.num_elements,)
                    + (mesh.group_elem.num_nodes_per_element,) * rank
                )
                assert rel_error(values_e.sum(), AREA) < 1e-12


def test_form_assemble_sums_to_the_area(meshes: list[Mesh], subtests):
    for mesh in meshes:
        for form_name, (form, rank) in FORMS.items():
            with subtests.test(elem_type=str(mesh.elem_type), form=form_name):
                field = Field(mesh.group_elem, 1)

                assembled = form.assemble(field)

                assert assembled.shape == (
                    mesh.num_nodes,
                    mesh.num_nodes if rank == 2 else 1,
                )
                assert rel_error(assembled.sum(), AREA) < 1e-12


def test_bi_linear_form_stiffness_of_an_affine_field_is_exact(
    meshes: list[Mesh], subtests
):
    """fᵀ K f = ∫ |∇f|² = |a|² · area for f = a · x."""
    for mesh in meshes:
        with subtests.test(elem_type=str(mesh.elem_type)):
            a = np.array([1.0, -2.0])
            f = mesh.coord[:, :2] @ a
            field = Field(mesh.group_elem, 1)
            stiffness = BiLinearForm(lambda u, v: u.grad.dot(v.grad))

            K = stiffness.assemble(field)

            assert rel_error(f @ K @ f, a @ a * AREA) < 1e-10
            assert np.abs(K @ np.ones(mesh.num_nodes)).max() < 1e-10


def test_bi_linear_form_vector_mass_keeps_the_components_apart(
    meshes: list[Mesh], subtests
):
    """Each of the 2 components carries the area, and x never meets y."""
    for mesh in meshes:
        with subtests.test(elem_type=str(mesh.elem_type)):
            field = Field(mesh.group_elem, 2)

            M = MASS.assemble(field)

            assert rel_error(M.sum(), 2 * AREA) < 1e-12
            assert np.abs(M[0::2][:, 1::2]).max() == 0


def test_linear_form_vector_load_sums_to_the_load_times_the_area(
    meshes: list[Mesh], subtests
):
    for mesh in meshes:
        with subtests.test(elem_type=str(mesh.elem_type)):
            load = np.array([3.0, -1.0])
            field = Field(mesh.group_elem, 2)
            form = LinearForm(lambda v: v.dot(load))

            F = form.assemble(field).toarray().ravel()

            assert rel_error(F.reshape(-1, 2).sum(0), load * AREA) < 1e-12
