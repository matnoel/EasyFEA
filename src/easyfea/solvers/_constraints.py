# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Constraints on the unknowns of `A x = b`: known dofs and Lagrange constraints."""

from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple


from ..utilities import _types


class ResolType(str, Enum):
    """Resolution type."""

    R1 = "R1"
    r""":math:`\mathrm{x}_\irm = {\Arm_{\irm\irm}}^{-1} \cdot (b_\irm - \Arm_{\irm\crm} * \mathrm{x}_\crm)`,
    where :math:`\irm` and :math:`\crm` are unknown and known degrees of freedom."""
    R2 = "R2"
    """Lagrange multipliers"""
    R3 = "R3"
    """Penality"""

    def __str__(self) -> str:
        return self.value


class LagrangeConstraint(NamedTuple):
    """A constraint `coefs · x[dofs] = value`."""

    dofs: _types.IntArray
    coefs: _types.FloatArray
    value: float


@dataclass(frozen=True)
class Constraints:
    """The `known_dofs` (indices) at their `known_values`, the Lagrange constraints and the `resolution`, None = R2 with Lagrange constraints, R1 without."""

    known_dofs: _types.IntArray
    known_values: _types.FloatArray
    list_lagrange_constraints: tuple[LagrangeConstraint, ...] = ()
    resolution: ResolType | None = None

    def __post_init__(self) -> None:
        assert self.known_values.size == self.known_dofs.size, "one value per known dof"
        if self.resolution is None:
            resolution = (
                ResolType.R2 if self.list_lagrange_constraints else ResolType.R1
            )
            object.__setattr__(self, "resolution", resolution)
        elif self.list_lagrange_constraints and self.resolution != ResolType.R2:
            raise NotImplementedError(
                f"{self.resolution} does not support Lagrange constraints."
            )
