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


def _Field_size(simu: "_Simu", problemType: ProblemType) -> int:
    """Number of dofs of one problem type."""
    return simu._Get_FunctionSpace(problemType).num_nodes * simu.Get_dof_n(problemType)


class DofLayout:
    """The dofs of `problemTypes` end to end: sizes, slices, element dofs, owners and global ids."""

    def __init__(self, simu: "_Simu", problemTypes: tuple[ProblemType, ...]) -> None:
        self.problemTypes = problemTypes
        self.blocks: dict[ProblemType, tuple[_FunctionSpace, int, int]] = {}
        """`{problemType: (space, dof_n, offset)}`"""
        self.slices: dict[ProblemType, slice] = {}
        offset = 0
        for problemType in problemTypes:
            space = simu._Get_FunctionSpace(problemType)
            dof_n = simu.Get_dof_n(problemType)
            self.blocks[problemType] = (space, dof_n, offset)
            self.slices[problemType] = slice(offset, offset + space.num_nodes * dof_n)
            offset += space.num_nodes * dof_n
        self.Ndof = offset
        """number of dofs"""

    def Dofs_e(self, problemType: ProblemType, group: "_GroupElem") -> _types.IntArray:
        """`problemType`'s dofs on each element of `group`, in the system's vector."""
        space, dof_n, offset = self.blocks[problemType]
        return space.get_assembly(group, dof_n) + offset

    def Concatenate(self, get: Callable[[ProblemType], np.ndarray]) -> np.ndarray:
        """`get(problemType)` of each problem type end to end; `get(problemType)` itself for one alone."""
        if len(self.problemTypes) == 1:
            return get(self.problemTypes[0])
        return np.concatenate([np.asarray(get(pt)) for pt in self.problemTypes])

    def Concatenate_dofs(self, get: Callable[[ProblemType], np.ndarray]) -> np.ndarray:
        """`get(problemType)`'s dof ids of each problem type end to end, shifted to its offset in the system."""
        if len(self.problemTypes) == 1:
            return get(self.problemTypes[0])
        return np.concatenate(
            [
                np.asarray(get(pt)).astype(int) + self.blocks[pt][2]
                for pt in self.problemTypes
            ]
        )

    def Owners(self) -> tuple[_types.IntArray | None, int]:
        """Owner rank of each dof, None when never partitioned, and this rank."""
        spaces = [space for space, *_ in self.blocks.values()]
        rank = spaces[0].rank
        if any(space._dof_owners is None for space in spaces):
            return None, rank
        owners = [
            np.repeat(space._dof_owners, dof_n)
            for space, dof_n, _ in self.blocks.values()
        ]
        return np.concatenate(owners), rank

    def _owned_mask(self) -> _types.BoolArray:
        """Whether this rank owns each dof."""
        owners, rank = self.Owners()
        is_owned = np.zeros(self.Ndof, dtype=bool)
        is_owned[mpi._owned(owners, rank)] = True
        return is_owned

    def GlobalIds(self) -> _types.IntArray:
        """Global id of each dof, unique over the ranks."""
        globalIds = []
        for f, (space, dof_n, _) in enumerate(self.blocks.values()):
            nodes = space.global_nodes[space._dof_nodes].astype(np.int64)
            dofs = nodes[:, None] * dof_n + np.arange(dof_n)
            globalIds.append((dofs * len(self.problemTypes) + f).ravel())
        return np.concatenate(globalIds)
