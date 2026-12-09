# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np

from easyfea.fem import ElemType, MatrixType, GroupElemFactory


def test_point_has_no_shape_functions():
    group_elem = GroupElemFactory.create(
        ElemType.POINT, np.array([[0], [1]]), np.array([[0.0, 0, 0], [1, 0, 0]])
    )

    assert group_elem.dim == 0
    assert group_elem._get_shape_functions() is None
    assert group_elem.get_shape_functions(MatrixType.RIGI) is None
    assert group_elem.get_reference_shape_derivatives(MatrixType.RIGI, 1) is None
