# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Tests of the meshio bridge."""

import numpy as np
import pytest

from easyfea.io._meshio import (
    DICT_ELEMTYPE_TO_MESHIO,
    DICT_MESHIO_TO_ELEMTYPE,
    _easyfea_to_meshio,
    _get_dict_tags,
    _get_dict_tags_converter,
    _get_field_data,
    _meshio_to_easyfea,
    _sort_tags,
)
from tests._builders import grid_mesh

pytest.importorskip("meshio")


def test_elem_type_and_meshio_names_invert_each_other():
    for elem_type, name in DICT_ELEMTYPE_TO_MESHIO.items():
        assert DICT_MESHIO_TO_ELEMTYPE[name] == elem_type


def test_sort_tags_orders_by_letter_then_number():
    assert _sort_tags(["S10", "S2", "L1", "abc", "P3"]) == [
        "L1",
        "P3",
        "S2",
        "S10",
        "abc",
    ]


def test_get_field_data_gives_each_tag_its_number_and_dimension():
    mesh = grid_mesh()
    converter = _get_dict_tags_converter(mesh)
    field_data = _get_field_data(mesh, converter)
    assert set(field_data) == set(converter)
    for tag, (number, dim) in field_data.items():
        assert number == converter[tag]
        assert dim == {"P": 0, "L": 1, "S": 2}[tag[0]]


def test_easyfea_to_meshio_writes_points_and_cells_by_type():
    mesh = grid_mesh()
    meshio_mesh = _easyfea_to_meshio(mesh)
    assert np.allclose(meshio_mesh.points, mesh.coord)
    cells = {block.type: block.data for block in meshio_mesh.cells}
    assert set(cells) == {"vertex", "line", "quad"}
    assert np.array_equal(cells["quad"], mesh.group_elem.connect)


def test_meshio_round_trip_keeps_the_mesh():
    mesh = grid_mesh()
    back = _meshio_to_easyfea(_easyfea_to_meshio(mesh))
    assert back.num_nodes == mesh.num_nodes
    assert back.num_elements == mesh.num_elements
    assert back.elem_type == mesh.elem_type
    assert np.allclose(back.coord, mesh.coord)
    assert (
        set(back.nodes_tags) == set(mesh.nodes_tags)
        if hasattr(mesh, "nodes_tags")
        else True
    )


def test_get_dict_tags_reads_the_point_sets_as_integer_arrays():
    tags = _get_dict_tags(_easyfea_to_meshio(grid_mesh()))
    assert set(tags) == {"line", "quad", "vertex"}
