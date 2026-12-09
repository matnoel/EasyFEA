# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module containing the Quadrature class used to determine the coordinates and weights of integration points."""

import numpy as np

# utils
from ._utils import ElemType, MatrixType, _Order
from ..utilities import _types


class Quadrature:
    """quadrature."""

    __orders = {
        "TRI": ((1, 1), (3, 2), (6, 4), (7, 5), (12, 6)),
        "QUAD": ((4, 3), (9, 5)),
        "TETRA": ((1, 1), (4, 2), (5, 3), (15, 5)),
        "HEXA": ((8, 3), (27, 5)),
        "PRISM": ((6, 2), (8, 3), (21, 5)),
    }
    """(nq, exact order) of each rule per topology, per direction on QUAD, HEXA and PRISM"""

    def __init__(self, elem_type: ElemType, matrix_type: MatrixType):
        """Creates integration points.

        Parameters
        ----------
        elem_type : ElemType
            element type.
        matrix_type : MatrixType
            matrix type (e.g [MatrixType.RIGI, MatrixType.MASS, MatrixType.BEAM]) or MatrixType.order(n)
        """

        if isinstance(matrix_type, (MatrixType, str, _Order)):
            coord, weights = Quadrature.create(elem_type, matrix_type)
        else:
            raise NotImplementedError

        self.__coord = coord
        self.__weights = weights

    @property
    def coord(self) -> _types.FloatArray:
        """integration point coordinates"""
        return self.__coord

    @property
    def weights(self) -> _types.FloatArray:
        """integration point weights"""
        return self.__weights

    @property
    def num_quadrature_points(self) -> int:
        """number of integration points"""
        return self.__weights.size

    @staticmethod
    def _get_triangle_quadrature(
        nq: int,
    ) -> tuple[_types.Numbers, _types.Numbers, _types.Numbers]:
        """available [1, 3, 6, 7, 12]\n
        order = [1, 2, 4, 5, 6]"""
        if nq == 1:
            ksis = [1 / 3]
            etas = [1 / 3]

            weights = [1 / 2]

        elif nq == 3:
            ksis = [1 / 6, 2 / 3, 1 / 6]
            etas = [1 / 6, 1 / 6, 2 / 3]

            weights = [1 / 6] * 3

        elif nq == 6:
            a = 0.44594849091596488
            b = 0.091576213509770743
            p1 = 0.11169079483900573
            p2 = 0.054975871827660933

            ksis = [b, 1 - 2 * b, b, a, a, 1 - 2 * a]
            etas = [b, b, 1 - 2 * b, 1 - 2 * a, a, a]

            weights = [p2, p2, p2, p1, p1, p1]

        elif nq == 7:
            a = 0.470142064105115
            b = 0.101286507323456
            p1 = 0.066197076394253
            p2 = 0.062969590272413

            ksis = [1 / 3, a, 1 - 2 * a, a, b, 1 - 2 * b, b]
            etas = [1 / 3, a, a, 1 - 2 * a, b, b, 1 - 2 * b]

            weights = [9 / 80, p1, p1, p1, p2, p2, p2]

        elif nq == 12:
            a = 0.063089014491502
            b = 0.249286745170910
            c = 0.310352451033785
            d = 0.053145049844816
            p1 = 0.025422453185103
            p2 = 0.058393137863189
            p3 = 0.041425537809187

            ksis = [a, 1 - 2 * a, a, b, 1 - 2 * b, b, c, d, 1 - c - d, 1 - c - d, c, d]
            etas = [a, a, 1 - 2 * a, b, b, 1 - 2 * b, d, c, c, d, 1 - c - d, 1 - c - d]

            weights = [p1, p1, p1, p2, p2, p2, p3, p3, p3, p3, p3, p3]
        else:
            raise NotImplementedError("unknown nq")

        return ksis, etas, weights

    @staticmethod
    def _get_quadrangle_quadrature(
        nq: int,
    ) -> tuple[_types.Numbers, _types.Numbers, _types.Numbers]:
        """available [4, 9]\n
        order per axis = [3, 5]"""
        if nq == 4:
            a = 1 / np.sqrt(3)
            ksis = [-a, a, a, -a]
            etas = [-a, -a, a, a]

            weights = [1.0] * nq
        elif nq == 9:
            a = 0.774596669241483

            ksis = [-a, a, a, -a, 0.0, a, 0.0, -a, 0.0]
            etas = [-a, -a, a, a, -a, 0.0, a, 0.0, 0.0]
            weights = [
                25 / 81,
                25 / 81,
                25 / 81,
                25 / 81,
                40 / 81,
                40 / 81,
                40 / 81,
                40 / 81,
                64 / 81,
            ]
        else:
            raise NotImplementedError("unknown nq")

        return ksis, etas, weights

    @staticmethod
    def _get_tetrahedron_quadrature(
        nq: int,
    ) -> tuple[_types.Numbers, _types.Numbers, _types.Numbers, _types.Numbers]:
        """available [1, 4, 5, 15]\n
        order = [1, 2, 3, 5]"""

        if nq == 1:
            x = [1 / 4]
            y = [1 / 4]
            z = [1 / 4]

            weights = [1 / 6]

        elif nq == 4:
            a: float = (5 - np.sqrt(5)) / 20
            b: float = (5 + 3 * np.sqrt(5)) / 20

            x = [a, a, a, b]
            y = [a, a, b, a]
            z = [a, b, a, a]

            weights = [1 / 24] * nq

        elif nq == 5:
            a = 1 / 4
            b = 1 / 6
            c = 1 / 2

            x = [a, b, b, b, c]
            y = [a, b, b, c, b]
            z = [a, b, c, b, b]

            weights = [-2 / 15, 3 / 40, 3 / 40, 3 / 40, 3 / 40]

        elif nq == 15:
            a = 1 / 4
            b1: float = (7 + np.sqrt(15)) / 34
            b2: float = (7 - np.sqrt(15)) / 34
            c1: float = (13 - 3 * np.sqrt(15)) / 34
            c2: float = (13 + 3 * np.sqrt(15)) / 34
            d: float = (5 - np.sqrt(15)) / 20
            e: float = (5 + np.sqrt(15)) / 20

            x = [a, b1, b1, b1, c1, b2, b2, b2, c2, d, d, e, d, e, e]
            y = [a, b1, b1, c1, b1, b2, b2, c2, b2, d, e, d, e, d, e]
            z = [a, b1, c1, b1, b1, b2, c2, b2, b2, e, d, d, e, e, d]

            p1: float = 8 / 405
            p2: float = (2665 - 14 * np.sqrt(15)) / 226800
            p3: float = (2665 + 14 * np.sqrt(15)) / 226800
            p4: float = 5 / 567

            weights = [p1, p2, p2, p2, p2, p3, p3, p3, p3, p4, p4, p4, p4, p4, p4]
        else:
            raise NotImplementedError("unknown nq")

        return x, y, z, weights

    @staticmethod
    def _get_hexahedron_quadrature(
        nq: int,
    ) -> tuple[_types.Numbers, _types.Numbers, _types.Numbers, _types.Numbers]:
        """available [8, 27]\n
        order = [3, 5]"""

        if nq == 8:
            a: float = 1 / np.sqrt(3)

            x = [-a, -a, -a, -a, a, a, a, a]
            y = [-a, -a, a, a, -a, -a, a, a]
            z = [-a, a, -a, a, -a, a, -a, a]

            weights = [1.0] * nq

        elif nq == 27:
            a = np.sqrt(3 / 5)
            c1: float = 5 / 9
            c2: float = 8 / 9

            x = [-a] * 9
            x.extend([0] * 9)
            x.extend([a] * 9)
            y = [-a, -a, -a, 0.0, 0.0, 0.0, a, a, a] * 3
            z = [-a, 0.0, a] * 9

            c13 = c1**3
            c23 = c2**3

            c12 = c1**2 * c2
            c22 = c1 * c2**2

            weights = [
                c13,
                c12,
                c13,
                c12,
                c22,
                c12,
                c13,
                c12,
                c13,
                c12,
                c22,
                c12,
                c22,
                c23,
                c22,
                c12,
                c22,
                c12,
                c13,
                c12,
                c13,
                c12,
                c22,
                c12,
                c13,
                c12,
                c13,
            ]
        else:
            raise NotImplementedError("unknown nq")

        return x, y, z, weights

    @staticmethod
    def _get_prism_quadrature(
        nq: int,
    ) -> tuple[_types.Numbers, _types.Numbers, _types.Numbers, _types.Numbers]:
        """available [6, 8, 21]\n
        order X = [3, 3, 5]\n
        order Y & Z = [2, 3, 5]"""

        if nq == 6:
            a: float = 1 / np.sqrt(3)

            xc = [-a, -a, -a, a, a, a]
            yc = [0.5, 0.0, 0.5, 0.5, 0.0, 0.5]
            zc = [0.5, 0.5, 0.0, 0.5, 0.5, 0.0]

            weights = [1 / 6] * nq

        elif nq == 8:
            a = 0.577350269189626

            xc = [-a, -a, -a, -a, a, a, a, a]
            yc = [1 / 3, 0.6, 0.2, 0.2] * 2
            zc = [1 / 3, 0.2, 0.6, 0.2] * 2

            weights = [-27 / 96, 25 / 96, 25 / 96, 25 / 96] * 2

        elif nq == 21:
            al: float = np.sqrt(3 / 5)
            c1: float = 5 / 9
            c2: float = 8 / 9
            a = (6 + np.sqrt(15)) / 21
            b: float = (6 - np.sqrt(15)) / 21
            cp: float = (155 + np.sqrt(15)) / 2400
            cm: float = (155 - np.sqrt(15)) / 2400

            xc = [
                -al,
                -al,
                -al,
                -al,
                -al,
                -al,
                -al,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                al,
                al,
                al,
                al,
                al,
                al,
                al,
            ]
            yc = [1 / 3, a, 1 - 2 * a, a, b, 1 - 2 * b, b] * 3
            zc = [1 / 3, a, a, 1 - 2 * a, b, b, 1 - 2 * b] * 3

            weights = [
                c1 * 9 / 80,
                c1 * cp,
                c1 * cp,
                c1 * cp,
                c1 * cm,
                c1 * cm,
                c1 * cm,
                c2 * 9 / 80,
                c2 * cp,
                c2 * cp,
                c2 * cp,
                c2 * cm,
                c2 * cm,
                c2 * cm,
                c1 * 9 / 80,
                c1 * cp,
                c1 * cp,
                c1 * cp,
                c1 * cm,
                c1 * cm,
                c1 * cm,
            ]
        else:
            raise NotImplementedError("unknown nq")

        # xc, yc, zc -> base code aster
        # z, x, y -> gmsh
        # yc -> x, zc -> y, xc -> z
        x = np.array(yc)
        y = np.array(zc)
        z = np.array(xc)

        return x, y, z, weights

    @staticmethod
    def create(
        elem_type: ElemType, matrix_type: MatrixType
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        """Returns the integration points and weights based on the element and matrix type."""
        from ._group_elem import GroupElemFactory

        reference_element = GroupElemFactory._get_reference_element(elem_type)
        nq = Quadrature._get_num_quadrature_points(
            elem_type.topology, reference_element._get_order(matrix_type)
        )

        return Quadrature._create_num_quadrature_points(elem_type, nq)

    @staticmethod
    def _get_num_quadrature_points(topology: str, order: int) -> int:
        """Number of points of the smallest rule on topology exact at order."""
        if topology == "SEG":
            return order // 2 + 1  # Gauss-Legendre, exact at 2 nq - 1
        for nq, exact in Quadrature.__orders.get(topology, ()):
            if exact >= order:
                return nq
        raise NotImplementedError(f"No {topology} rule exact at order {order}.")

    @staticmethod
    def _create_num_quadrature_points(
        elem_type: ElemType, nq
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        """Returns the integration points and weights based on the element type and the number of quadrature points (nq)."""

        if elem_type.startswith(ElemType.SEG2.topology):
            x, weights = np.polynomial.legendre.leggauss(nq)

        elif elem_type.startswith(ElemType.TRI3.topology):
            xis, etas, weights = Quadrature._get_triangle_quadrature(nq)  # type: ignore [assignment]

        elif elem_type.startswith(ElemType.QUAD4.topology):
            xis, etas, weights = Quadrature._get_quadrangle_quadrature(nq)  # type: ignore [assignment]

        elif elem_type.startswith(ElemType.TETRA4.topology):
            x, y, z, weights = Quadrature._get_tetrahedron_quadrature(nq)  # type: ignore [assignment]

        elif elem_type.startswith(ElemType.HEXA8.topology):
            x, y, z, weights = Quadrature._get_hexahedron_quadrature(nq)  # type: ignore [assignment]

        elif elem_type.startswith(ElemType.PRISM6.topology):
            x, y, z, weights = Quadrature._get_prism_quadrature(nq)  # type: ignore [assignment]

        else:
            raise NotImplementedError(f"Element {elem_type} not implemented.")

        if elem_type in ElemType.get_list_elem_type(1):
            coord = np.asarray([x]).T.reshape((nq, 1))  # type: ignore
        elif elem_type in ElemType.get_list_elem_type(2):
            coord = np.asarray([xis, etas]).T.reshape((nq, 2))  # type: ignore
        elif elem_type in ElemType.get_list_elem_type(3):
            coord = np.asarray([x, y, z]).T.reshape((nq, 3))  # type: ignore
        else:
            raise ValueError("Unknown element type")

        weights = np.asarray(weights).reshape(nq)

        return coord, weights
