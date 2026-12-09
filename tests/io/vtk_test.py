# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Tests of the VTK cell types and node orderings."""

import numpy as np

from easyfea import ElemType
from easyfea.io._vtk import (
    DICT_EASYFEA_TO_VTK_INDEXES,
    DICT_ELEMTYPE_TO_VTK,
    DICT_VTK_TO_ELEMTYPE,
    DICT_VTK_TO_EASYFEA_INDEXES,
    VTKCellType,
)


def test_vtk_cell_type_is_an_int_with_vtk_values():
    assert VTKCellType.TRIANGLE == 5 and VTKCellType.HEXAHEDRON == 12
    assert VTKCellType.QUADRATIC_TETRA == 24


def test_every_elem_type_has_a_vtk_cell_type_and_back():
    # several orders share one Lagrange cell type, so the way back lands on one of them
    assert set(DICT_ELEMTYPE_TO_VTK) == set(ElemType)
    for elem_type, cell_type in DICT_ELEMTYPE_TO_VTK.items():
        assert DICT_ELEMTYPE_TO_VTK[DICT_VTK_TO_ELEMTYPE[cell_type]] == cell_type


def test_node_orderings_are_permutations_of_the_element_nodes():
    for elem_type, indexes in DICT_EASYFEA_TO_VTK_INDEXES.items():
        assert sorted(indexes) == list(range(len(indexes)))


def test_vtk_to_easyfea_indexes_invert_the_forward_orderings():
    assert len(DICT_VTK_TO_EASYFEA_INDEXES) == len(DICT_EASYFEA_TO_VTK_INDEXES)
    for elem_type, indexes in DICT_EASYFEA_TO_VTK_INDEXES.items():
        inverse = DICT_VTK_TO_EASYFEA_INDEXES[DICT_ELEMTYPE_TO_VTK[elem_type]]
        nodes = np.arange(len(indexes))
        assert np.array_equal(nodes[indexes][inverse], nodes)
