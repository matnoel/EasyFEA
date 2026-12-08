# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pytest

from EasyFEA import Mesh

from tests._builders import grid_mesh, slab_mesh


@pytest.fixture(scope="module")
def grid() -> Mesh:
    """`grid_mesh`, once per module: mutate only a `grid.copy()`."""
    return grid_mesh()


@pytest.fixture(scope="module")
def slab() -> Mesh:
    """`slab_mesh`, once per module: mutate only a `slab.copy()`."""
    return slab_mesh()
