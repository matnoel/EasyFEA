# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Type aliases shared by the package."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from easyfea.utilities import _types


def test_types_aliases_are_numpy_array_types():
    assert _types.FloatArray == NDArray[np.floating]
    assert _types.IntArray == NDArray[np.int_]
    assert _types.BoolArray == NDArray[np.bool_]
    assert _types.AnyArray == NDArray[Any]


def test_types_number_covers_int_and_float():
    assert set(_types.Number.__args__) == {int, float}
