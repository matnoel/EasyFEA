# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""create_requires_decorator: runs when the modules exist, raises ImportError otherwise."""

import pytest

from easyfea.utilities._requires import _is_available, create_requires_decorator


def test_is_available_is_false_for_a_missing_module():
    assert _is_available("numpy")
    assert not _is_available("no_such_module_xyz")
    assert not _is_available("no_such_pkg_xyz.sub")


def test_requires_runs_the_function_when_available():
    @create_requires_decorator("numpy")
    def func(x):
        return x + 1

    assert func(1) == 2 and func.__name__ == "func"


def test_requires_names_the_missing_module():
    @create_requires_decorator("no_such_module_xyz", libraries=["pkg"])
    def func(): ...

    with pytest.raises(
        ImportError,
        match="(?s)no_such_module_xyz is required for func function.*pip install pkg",
    ):
        func()


def test_requires_lists_several_modules():
    @create_requires_decorator("no_a", "no_b", "no_c")
    def func(): ...

    with pytest.raises(ImportError, match="no_a, no_b and no_c are required"):
        func()
