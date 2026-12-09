# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Point element module."""

import numpy as np

from .._group_elem import _GroupElem
from .._reference_element import _ReferenceElement
from ...utilities import _types


class _POINT(_ReferenceElement):
    @property
    def origin(self) -> list[int]:
        return super().origin

    @property
    def triangles(self) -> list[int]:
        return super().triangles

    @property
    def surfaces(self) -> _types.IntArray:
        return np.empty((0), dtype=int)

    @property
    def faces(self) -> _types.IntArray:
        return self.surfaces

    def get_local_coords(self):
        return np.array([0]).reshape(1, 1)

    def _get_shape_functions(self) -> _types.FloatArray:
        return None  # type: ignore [return-value]

    def _get_shape_derivatives_1(self) -> _types.FloatArray:
        return None  # type: ignore [return-value]

    def _get_shape_derivatives_2(self) -> _types.FloatArray:
        return None  # type: ignore [return-value]

    def _get_shape_derivatives_3(self) -> _types.FloatArray:
        return None  # type: ignore [return-value]

    def _get_shape_derivatives_4(self) -> _types.FloatArray:
        return None  # type: ignore [return-value]


class POINT(_GroupElem):
    """POINT elements, over `_POINT`."""
