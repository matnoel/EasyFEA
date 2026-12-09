# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from dataclasses import dataclass
from enum import Enum


class ElemType(str, Enum):
    """Implemented Lagrange isoparametric element types."""

    POINT = "POINT"
    SEG2 = "SEG2"
    SEG3 = "SEG3"
    SEG4 = "SEG4"
    SEG5 = "SEG5"
    TRI3 = "TRI3"
    TRI6 = "TRI6"
    TRI10 = "TRI10"
    TRI15 = "TRI15"
    QUAD4 = "QUAD4"
    QUAD8 = "QUAD8"
    QUAD9 = "QUAD9"
    TETRA4 = "TETRA4"
    TETRA10 = "TETRA10"
    HEXA8 = "HEXA8"
    HEXA20 = "HEXA20"
    HEXA27 = "HEXA27"
    PRISM6 = "PRISM6"
    PRISM15 = "PRISM15"
    PRISM18 = "PRISM18"
    # PYRA5 = "PYRA5"
    # PYRA13 = "PYRA13"
    # PYRA14 = "PYRA14"

    def __str__(self) -> str:
        return self.name

    @property
    def topology(self) -> str:
        return "".join([s for s in self.name if not s.isdigit()])

    @staticmethod
    def get_1d() -> list["ElemType"]:
        """Returns 1D element types."""
        elems_1d = [ElemType.SEG2, ElemType.SEG3, ElemType.SEG4, ElemType.SEG5]
        return elems_1d

    @staticmethod
    def get_2d() -> list["ElemType"]:
        """Returns 2D element types."""
        elems_2d = [
            ElemType.TRI3,
            ElemType.TRI6,
            ElemType.TRI10,
            ElemType.TRI15,
            ElemType.QUAD4,
            ElemType.QUAD8,
            ElemType.QUAD9,
        ]
        return elems_2d

    @staticmethod
    def get_3d() -> list["ElemType"]:
        """Returns 3D element types."""
        elems_3d = [
            ElemType.TETRA4,
            ElemType.TETRA10,
            ElemType.HEXA8,
            ElemType.HEXA20,
            ElemType.HEXA27,
            ElemType.PRISM6,
            ElemType.PRISM15,
            ElemType.PRISM18,
        ]
        return elems_3d


class MatrixType(str, Enum):
    """Order used for integration over elements, which determines the number of integration points."""

    RIGI = "RIGI"
    """int_Ω dN • dN dΩ type, order 2(k-1), 2k per direction on QUAD, HEXA and PRISM"""
    MASS = "MASS"
    """int_Ω N • N dΩ type, order 2k"""
    BEAM = "BEAM"
    """int_Ω ddNv • ddNv dΩ type, order 2(2k-1) (Hermite of degree 2k+1), segments only"""
    BEAM_SHEAR = "BEAM_SHEAR"
    """n-1 quadrature points on SEGn, where the Timoshenko assumed shear strain is sampled; it gives the selective reduced-integration K, the standard cure for shear locking in Lagrange Timoshenko beams (Hughes 1987; Bathe 2006)."""

    def __str__(self) -> str:
        return self.value

    @staticmethod
    def get_types() -> list["MatrixType"]:
        return [
            MatrixType.RIGI,
            MatrixType.MASS,
            MatrixType.BEAM,
            MatrixType.BEAM_SHEAR,
        ]

    @staticmethod
    def order(n: int) -> "_Order":
        """Explicit integration order n (per direction on QUAD, HEXA and PRISM), in place of a matrix type."""
        return _Order(n)

    def _get_order(self, order: int, topology: str) -> int:
        """Integration order on an element of `order` and `topology`."""
        if self == MatrixType.MASS:
            return 2 * order
        if self == MatrixType.RIGI:
            # a derivative lowers the degree only along its own direction of a tensor basis
            is_tensor = topology in ("QUAD", "HEXA", "PRISM")
            return 2 * order if is_tensor else 2 * (order - 1)
        if topology != "SEG":
            raise ValueError(f"{self} is only defined on segments.")
        if self == MatrixType.BEAM:
            return 2 * (2 * order - 1)
        return 2 * (order - 1)


@dataclass(frozen=True)
class _Order:
    """An explicit integration order, from `MatrixType.order`."""

    order: int

    def _get_order(self, order: int, topology: str) -> int:
        """The explicit order, whatever the element."""
        return self.order
