# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pytest

from easyfea import ElemType
from easyfea.fem import BiLinearForm, Field, LinearForm
from easyfea.geoms import Domain
from easyfea.models import WeakForms

STIFFNESS = BiLinearForm(lambda u, v: u.grad.dot(v.grad))
MASS = BiLinearForm(lambda u, v: u.dot(v))
LOAD = LinearForm(lambda v: v)


@pytest.fixture(scope="module")
def field() -> Field:
    domain = Domain((0, 0), (1, 1), 0.5)
    return Field(domain.create_mesh_2d([], ElemType.TRI3).group_elem, 2)


def test_weak_forms_thickness_is_the_given_one(field: Field):
    assert WeakForms(field, STIFFNESS, thickness=2.0).thickness == 2.0


def test_weak_forms_field_is_read_only(field: Field):
    weak_forms = WeakForms(field, STIFFNESS)

    assert weak_forms.field is field
    with pytest.raises(AttributeError):
        weak_forms.field = field  # type: ignore[misc]


def test_weak_forms_compute_k_is_the_stiffness_form(field: Field):
    assert WeakForms(field, STIFFNESS).compute_k is STIFFNESS


def test_weak_forms_compute_c_defaults_to_none(field: Field):
    assert WeakForms(field, STIFFNESS).compute_c is None
    assert WeakForms(field, STIFFNESS, compute_c=MASS).compute_c is MASS


def test_weak_forms_compute_m_defaults_to_none(field: Field):
    assert WeakForms(field, STIFFNESS).compute_m is None
    assert WeakForms(field, STIFFNESS, compute_m=MASS).compute_m is MASS


def test_weak_forms_compute_f_defaults_to_none(field: Field):
    assert WeakForms(field, STIFFNESS).compute_f is None
    assert WeakForms(field, STIFFNESS, compute_f=LOAD).compute_f is LOAD


def test_weak_forms_dim_is_the_dofs_per_node(field: Field):
    assert WeakForms(field, STIFFNESS).dim == field.num_dofs_per_node == 2
