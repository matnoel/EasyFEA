# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Where the dofs of problem types sit end to end in one system, and which rank owns each."""

from typing import TYPE_CHECKING, Callable

import numpy as np

from ...fem._function_space import _FunctionSpace
from ...utilities import _types
from ...utilities import mpi
from ._problem_type import ProblemType

if TYPE_CHECKING:
    from ...fem import _GroupElem
    from .._simu import _Simu


def _get_field_size(simu: "_Simu", problem_type: ProblemType) -> int:
    """Number of dofs of one problem type."""
    return simu._get_function_space(
        problem_type
    ).num_nodes * simu.get_num_dofs_per_node(problem_type)


class DofLayout:
    """The dofs of `problem_types` end to end: sizes, slices, element dofs, owners and global ids."""

    def __init__(self, simu: "_Simu", problem_types: tuple[ProblemType, ...]) -> None:
        self.problem_types = problem_types
        self.blocks: dict[ProblemType, tuple[_FunctionSpace, int, int]] = {}
        """`{problem_type: (space, dpn, offset)}`"""
        self.slices: dict[ProblemType, slice] = {}
        offset = 0
        for problem_type in problem_types:
            space = simu._get_function_space(problem_type)
            dpn = simu.get_num_dofs_per_node(problem_type)
            self.blocks[problem_type] = (space, dpn, offset)
            self.slices[problem_type] = slice(offset, offset + space.num_nodes * dpn)
            offset += space.num_nodes * dpn
        self.num_dofs = offset
        """number of dofs"""

    def get_dofs(
        self, problem_type: ProblemType, group: "_GroupElem"
    ) -> _types.IntArray:
        """`problem_type`'s dofs on each element of `group`, in the system's vector."""
        space, dpn, offset = self.blocks[problem_type]
        return space.get_assembly(group, dpn) + offset

    def concatenate(self, get: Callable[[ProblemType], np.ndarray]) -> np.ndarray:
        """`get(problem_type)` of each problem type end to end; `get(problem_type)` itself for one alone."""
        if len(self.problem_types) == 1:
            return get(self.problem_types[0])
        return np.concatenate([np.asarray(get(pt)) for pt in self.problem_types])

    def concatenate_dofs(self, get: Callable[[ProblemType], np.ndarray]) -> np.ndarray:
        """`get(problem_type)`'s dof ids of each problem type end to end, shifted to its offset in the system."""
        if len(self.problem_types) == 1:
            return get(self.problem_types[0])
        return np.concatenate(
            [
                np.asarray(get(pt)).astype(int) + self.blocks[pt][2]
                for pt in self.problem_types
            ]
        )

    def get_owners(self) -> tuple[_types.IntArray | None, int]:
        """Owner rank of each dof, None when never partitioned, and this rank."""
        spaces = [space for space, *_ in self.blocks.values()]
        rank = spaces[0].rank
        if any(space._dof_owners is None for space in spaces):
            return None, rank
        owners = [
            np.repeat(space._dof_owners, dpn) for space, dpn, _ in self.blocks.values()
        ]
        return np.concatenate(owners), rank

    def get_owned_mask(self) -> _types.BoolArray:
        """Whether this rank owns each dof."""
        owners, rank = self.get_owners()
        is_owned = np.zeros(self.num_dofs, dtype=bool)
        is_owned[mpi._get_owned(owners, rank)] = True
        return is_owned

    def get_global_ids(self) -> _types.IntArray:
        """Global id of each dof, unique over the ranks."""
        global_ids = []
        for f, (space, dpn, _) in enumerate(self.blocks.values()):
            nodes = space.global_nodes[space._dof_nodes].astype(np.int64)
            dofs = nodes[:, None] * dpn + np.arange(dpn)
            global_ids.append((dofs * len(self.problem_types) + f).ravel())
        return np.concatenate(global_ids)
