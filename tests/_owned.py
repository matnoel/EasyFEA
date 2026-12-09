# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The rows a rank owns or holds, as the tests read them."""

import numpy as np

from easyfea.utilities import mpi


def owned_elements(group_elem) -> np.ndarray:
    """Rows of the elements this rank owns."""
    return np.arange(group_elem.num_elements)[
        mpi._get_owned(group_elem._element_owners, group_elem.rank)
    ]


def owned_nodes(space) -> np.ndarray:
    """Node ids of the DOF rows this rank owns."""
    return space._dof_nodes[mpi._get_owned(space._dof_owners, space.rank)]


def held_nodes(space) -> np.ndarray:
    """Node ids of this rank's main-dimension elements, ghosts included."""
    return np.unique(
        np.concatenate([group_elem.nodes for group_elem in space.get_list_group_elem()])
    )
