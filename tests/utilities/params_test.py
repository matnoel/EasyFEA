# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from easyfea.utilities import _params


def test_check_is_positive_accepts_non_negative_values(subtests):
    for value in [0, 2.0, [0.0, 1.0], np.array([3.0])]:
        with subtests.test(value=value):
            _params._check_is_positive(value)


def test_check_is_positive_rejects_a_negative_value(subtests):
    for value in [-1.0, [1.0, -1.0]]:
        with subtests.test(value=value):
            with pytest.raises(AssertionError):
                _params._check_is_positive(value)


def test_check_is_positive_rejects_a_non_numeric_type():
    with pytest.raises(TypeError):
        _params._check_is_positive(None)  # type: ignore[arg-type]


def test_check_is_negative_accepts_non_positive_values(subtests):
    for value in [0, -2.0, [0.0, -1.0], np.array([-3.0])]:
        with subtests.test(value=value):
            _params._check_is_negative(value)


def test_check_is_negative_rejects_a_positive_value(subtests):
    for value in [1.0, [-1.0, 1.0]]:
        with subtests.test(value=value):
            with pytest.raises(AssertionError):
                _params._check_is_negative(value)


def test_check_is_negative_rejects_a_non_numeric_type():
    with pytest.raises(TypeError):
        _params._check_is_negative(None)  # type: ignore[arg-type]


def test_check_is_in_intervaloo_accepts_inner_values(subtests):
    for value in [0.5, [0.1, 0.9]]:
        with subtests.test(value=value):
            _params._check_is_in_intervaloo(value, 0, 1)


def test_check_is_in_intervaloo_rejects_its_bounds(subtests):
    for value in [0.0, 1.0, [0.5, 1.0]]:
        with subtests.test(value=value):
            with pytest.raises(AssertionError):
                _params._check_is_in_intervaloo(value, 0, 1)


def test_check_is_in_intervaloo_rejects_a_non_numeric_type():
    with pytest.raises(TypeError):
        _params._check_is_in_intervaloo(None, 0, 1)  # type: ignore[arg-type]


def test_check_is_in_intervalcc_accepts_its_bounds(subtests):
    for value in [0.0, 1.0, [0.0, 0.5, 1.0]]:
        with subtests.test(value=value):
            _params._check_is_in_intervalcc(value, 0, 1)


def test_check_is_in_intervalcc_rejects_outer_values(subtests):
    for value in [-0.1, [0.5, 1.1]]:
        with subtests.test(value=value):
            with pytest.raises(AssertionError):
                _params._check_is_in_intervalcc(value, 0, 1)


def test_check_is_in_intervalcc_rejects_a_non_numeric_type():
    with pytest.raises(TypeError):
        _params._check_is_in_intervalcc(None, 0, 1)  # type: ignore[arg-type]


class Model(_params.Updatable):
    def request_update(self, value=True) -> None:
        super().request_update(value)


def test_updatable_cannot_be_instantiated_without_need_update():
    with pytest.raises(TypeError):
        _params.Updatable()  # type: ignore[abstract]


def test_updatable_need_update_sets_need_update():
    model = Model()
    model.request_update(False)
    assert model.needs_update is False
    model.request_update()
    assert model.needs_update is True


def test_updatable_need_update_is_true_on_a_new_object():
    assert Model().needs_update is True
