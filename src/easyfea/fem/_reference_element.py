# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Reference element module.\n
The mesh-free element of one `ElemType`: shape functions in (ξ, η, ζ), local coordinates, entity topology and integration rules.
"""

from abc import ABC, abstractmethod

import numpy as np

from ._quadrature import Quadrature
from ._utils import ElemType, MatrixType
from ..utilities import _types
from ..utilities._cache import cache_computed_values


class _ReferenceElement(ABC):
    """The `_ReferenceElement` base class, from which every element type inherits; one instance per `ElemType`, from `GroupElemFactory._get_reference_element`."""

    _reduced_orders: dict[MatrixType, int] = {}
    """integration orders below the matrix type's rule, kept from the former rule table"""

    def __init__(
        self,
        elem_type: ElemType,
        npe: int,
        dim: int,
        order: int,
        num_vertices: int,
        num_edges: int,
        num_faces: int,
        num_volumes: int,
    ):
        self.__elem_type = elem_type
        self.__num_nodes_per_element = npe
        self.__dim = dim
        self.__order = order
        self.__num_vertices = num_vertices
        self.__num_edges = num_edges
        self.__num_faces = num_faces
        self.__num_volumes = num_volumes

    def __reduce__(self):
        """Pickles as the shared instance of its elem_type, not a copy."""
        from ._group_elem import GroupElemFactory

        return GroupElemFactory._get_reference_element, (self.__elem_type,)

    # --------------------------------------------------------------------------------------------
    # Properties
    # --------------------------------------------------------------------------------------------

    @property
    def elem_type(self) -> ElemType:
        """element type"""
        return self.__elem_type

    @property
    def topology(self) -> str:
        """element topology"""
        return self.__elem_type.topology

    @property
    def num_nodes_per_element(self) -> int:
        """nodes per element"""
        return self.__num_nodes_per_element

    @property
    def dim(self) -> int:
        """element dimension"""
        return self.__dim

    @property
    def order(self) -> int:
        """element order"""
        return self.__order

    @property
    def num_vertices(self) -> int:
        """number of vertex nodes per element"""
        return self.__num_vertices

    @property
    def num_edges(self) -> int:
        """number of edge nodes per element"""
        return self.__num_edges

    @property
    def num_faces(self) -> int:
        """number of face nodes per element"""
        return self.__num_faces

    @property
    def num_volumes(self) -> int:
        """number of volume nodes per element"""
        return self.__num_volumes

    @property
    @abstractmethod
    def origin(self) -> list[int]:
        """reference element origin coordinates"""
        return [0]

    @property
    @abstractmethod
    def triangles(self) -> list[int]:
        """list of index used to form the triangles of an element that will be used for the 2D trisurf function"""

    @property
    def segments(self) -> _types.IntArray:  # type: ignore [return]
        """array of indices used to construct segments (for display purposes)."""
        npe = 2 + self.order - 1
        if self.__dim == 1:
            segments = np.zeros((1, npe), dtype=int)
            segments[0, 0] = 0
            segments[0, -1] = 1
            if npe > 2:
                vertices_on_seg = np.arange(
                    segments.max() + 1, segments.max() + 1 + self.order - 1
                )
                segments[0, 1 : npe - 1] = vertices_on_seg

            return segments
        elif self.__dim == 2:
            segments = np.zeros((self.num_vertices, npe), dtype=int)
            segments[:, 0] = np.arange(self.num_vertices)
            segments[:, -1] = np.append(np.arange(1, self.num_vertices, 1), 0)

            if npe > 2:
                for i in range(self.num_vertices):
                    vertices_on_seg = np.arange(
                        segments.max() + 1, segments.max() + 1 + self.order - 1
                    )
                    segments[i, 1 : npe - 1] = vertices_on_seg

            return segments
        elif self.__dim == 3:
            raise Exception("Needs to be defined for 3D element groups.")

    @property
    def edges(self) -> _types.IntArray:
        """array of indices used to form the element edges (for FEM purposes)."""
        segments = self.segments
        idx = np.arange(segments.shape[1])
        order = [0, -1] + idx[1:-1].tolist()
        edges = segments[:, order]
        return edges

    @property
    @abstractmethod
    def surfaces(self) -> _types.IntArray:
        """array of indices used to form the contour of the surfaces that make up the element (for display purposes).

        WARNING
        -------
        When adding new 3D elements, ensure that the resulting surface normals point outward from the element.
        """

    @property
    @abstractmethod
    def faces(self) -> _types.IntArray:
        """array of indices used to form the element faces (for FEM purposes)."""

    @abstractmethod
    def get_local_coords(self) -> _types.FloatArray:
        """Get local ξ, η, ζ coordinates as a (npe, dim) numpy array"""

    def get_ref_distance(self, xi_n: _types.FloatArray) -> _types.FloatArray:
        """How far each ξ (nn, dim) is inside the reference element: > 0 inside, 0 on a side, < 0 outside, nan if ξ is not finite."""

        topology = self.topology
        with np.errstate(invalid="ignore"):
            if topology == "POINT":
                ref_distance_n = np.zeros(xi_n.shape[0])
            elif topology in ("TRI", "TETRA"):
                # ξ_i ≥ 0 and Σ ξ_i ≤ 1
                ref_distance_n = np.minimum(xi_n.min(1), 1 - xi_n.sum(1))
            elif topology == "PRISM":
                # triangle in (ξ, η), [-1, 1] in ζ
                tri_n = xi_n[:, :2]
                ref_distance_n = np.minimum.reduce(
                    [tri_n.min(1), 1 - tri_n.sum(1), 1 - np.abs(xi_n[:, 2])]
                )
            elif topology in ("SEG", "QUAD", "HEXA"):  # [-1, 1]^dim
                ref_distance_n = 1 - np.abs(xi_n).max(1)
            else:
                raise ValueError(f"refDistance not implemented for {topology}.")

        return ref_distance_n

    # --------------------------------------------------------------------------------------------
    # Quadrature
    # --------------------------------------------------------------------------------------------

    def _get_order(self, matrix_type: MatrixType) -> int:
        """Integration order of matrix_type on this element."""
        if matrix_type in self._reduced_orders:
            return self._reduced_orders[matrix_type]
        if isinstance(matrix_type, str):
            matrix_type = MatrixType(matrix_type)
        return matrix_type._get_order(self.order, self.topology)

    def get_quadrature(self, matrix_type: MatrixType) -> Quadrature:
        """Returns integration points according to the matrix type."""
        return Quadrature(self.elem_type, matrix_type)

    def get_quadrature_weights(self, matrix_type: MatrixType) -> _types.FloatArray:
        """Returns integration point weights according to the matrix type."""
        return Quadrature(self.elem_type, matrix_type).weights

    # --------------------------------------------------------------------------------------------
    # Shape functions
    # --------------------------------------------------------------------------------------------

    @staticmethod
    def _eval_functions(
        functions: _types.FloatArray, quadrature_points: _types.FloatArray
    ) -> _types.FloatArray:
        """Evaluates ``functions`` (npe, dim) at ``quadrature_points`` (nq, dim), giving (nq, dim, npe)."""

        nq = quadrature_points.shape[0]
        npe = functions.shape[0]
        n_f = functions.shape[1]

        eval_functions = np.zeros((nq, n_f, npe))

        # each function at every point at once, constants broadcast
        for n, function_n in enumerate(functions):
            for f in range(n_f):
                eval_functions[:, f, n] = function_n[f](*quadrature_points.T)  # type: ignore [index]

        return eval_functions

    def _init_functions(self, order: int) -> _types.FloatArray:
        """Initializes functions to be evaluated at quadrature points."""
        if self.dim == 1 and self.order < order:
            functions = np.array([lambda x: 0] * self.num_nodes_per_element)
        elif self.dim == 2 and self.order < order:
            functions = np.array(
                [lambda xi, η: 0, lambda xi, η: 0] * self.num_nodes_per_element
            )
        elif self.dim == 3 and self.order < order:
            functions = np.array(
                [lambda x, y, z: 0, lambda x, y, z: 0, lambda x, y, z: 0]
                * self.num_nodes_per_element
            )
        else:
            raise TypeError("unknwown dim")
        functions = np.reshape(functions, (self.num_nodes_per_element, -1))
        return functions

    def __eval_at_quadrature(
        self, functions: _types.FloatArray, matrix_type: MatrixType
    ) -> _types.FloatArray:
        """functions at the quadrature points of matrix_type (nq, dim, npe), None on a point."""
        if self.dim == 0:
            return None  # type: ignore [return-value]
        return _ReferenceElement._eval_functions(
            functions, self.get_quadrature(matrix_type).coord
        )

    @abstractmethod
    def _get_shape_functions(self) -> _types.FloatArray:
        """Shape functions in (ξ, η, ζ) reference coordinates.

        ```
        [ N₁ ]
        [ ⋮  ]
        [ Nₙ ]
        ```
        Shape: ``(npe, 1)``.
        """

    @cache_computed_values
    def get_shape_functions(self, matrix_type: MatrixType) -> _types.FloatArray:
        """`_get_shape_functions` at the quadrature points (nq, 1, npe), read-only."""
        return self.__eval_at_quadrature(self._get_shape_functions(), matrix_type)

    @abstractmethod
    def _get_shape_derivatives_1(self) -> _types.FloatArray:
        """First derivatives of the shape functions in (ξ, η, ζ).

        ```
        [ N₁,ξ  N₁,η  N₁,ζ ]
        [  ⋮     ⋮     ⋮   ]
        [ Nₙ,ξ  Nₙ,η  Nₙ,ζ ]
        ```
        Shape: ``(npe, dim)``.
        """
        return self._init_functions(1)

    @abstractmethod
    def _get_shape_derivatives_2(self) -> _types.FloatArray:
        """Second derivatives of the shape functions in (ξ, η, ζ): ``N,ξξ  N,ηη  N,ζζ``, ``(npe, dim)``."""
        return self._init_functions(2)

    @abstractmethod
    def _get_shape_derivatives_3(self) -> _types.FloatArray:
        """Third derivatives of the shape functions in (ξ, η, ζ): ``N,ξξξ  N,ηηη  N,ζζζ``, ``(npe, dim)``."""
        return self._init_functions(3)

    @abstractmethod
    def _get_shape_derivatives_4(self) -> _types.FloatArray:
        """Fourth derivatives of the shape functions in (ξ, η, ζ): ``N,ξξξξ  N,ηηηη  N,ζζζζ``, ``(npe, dim)``."""
        return self._init_functions(4)

    def _get_shape_derivatives(self, order: int) -> _types.FloatArray:
        """Derivatives of the shape functions of ``order`` (1 to 4) in (ξ, η, ζ), pure ones only: row ``n`` is ``[ Nₙ,ξ…ξ  Nₙ,η…η  Nₙ,ζ…ζ ]``, ``(npe, dim)``. Each element writes them out in ``_get_shape_derivatives_1`` to ``_get_shape_derivatives_4``."""
        derivatives = {
            1: self._get_shape_derivatives_1,
            2: self._get_shape_derivatives_2,
            3: self._get_shape_derivatives_3,
            4: self._get_shape_derivatives_4,
        }
        if order not in derivatives:
            raise ValueError(f"order must be 1, 2, 3 or 4, not {order!r}.")
        return derivatives[order]()

    def get_reference_shape_derivatives(
        self, matrix_type: MatrixType, order: int
    ) -> _types.FloatArray:
        """`_get_shape_derivatives(order)` at the quadrature points (nq, dim, npe), read-only; ``order`` from 1 to 4."""
        if order not in (1, 2, 3, 4):
            raise ValueError(f"order must be 1, 2, 3 or 4, not {order!r}.")
        return self.__get_tabulated_derivatives(matrix_type, order)

    @cache_computed_values
    def __get_tabulated_derivatives(
        self, matrix_type: MatrixType, order: int
    ) -> _types.FloatArray:
        return self.__eval_at_quadrature(
            self._get_shape_derivatives(order), matrix_type
        )
