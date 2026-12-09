# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module containing the Field class used to construct arbitrary finite element field."""

import copy
import numpy as np
from typing import Callable

# from fem
from . import FeArray, _GroupElem, MatrixType, Mesh
from ..utilities import _types


class Field:
    """Field class."""

    _is_fe_field = True
    """marks the class for :mod:`._fearray`, which cannot import it without a cycle"""
    __mesh: Mesh
    __array_ufunc__ = None
    """numpy operands defer to the reflected operators (``A @ field``)"""

    def __init__(
        self,
        group_elem: _GroupElem,
        num_dofs_per_node: int,
        matrix_type: MatrixType = MatrixType.MASS,
    ):
        """
        Initialize a new field.

        Parameters
        ----------
        group_elem : _GroupElem
            The group of elements to associate with this instance.
        num_dofs_per_node : int
            Degree of freedom number, must be between 1 and the dimension of the group_elem.
        matrix_type : MatrixType, optional
            Determines the number of integration points, by default MatrixType.MASS
        """

        assert isinstance(group_elem, _GroupElem)
        self.__group_elem = group_elem

        assert 1 <= num_dofs_per_node <= group_elem.in_dim
        self.__num_dofs_per_node = num_dofs_per_node

        num_dofs = group_elem.num_nodes * num_dofs_per_node
        self._set_dofs_values(np.zeros(num_dofs, dtype=float))

        self._set_current_active_node(0)
        self._set_current_active_dof(0)

        self.__matrix_type = matrix_type
        self.__is_currently_evaluated = False
        """Indicates that the object is currently being evaluated."""

    @property
    def group_elem(self) -> _GroupElem:
        """Group of elements."""
        return self.__group_elem

    def __get_group_elem_as_mesh(self) -> Mesh:
        try:
            return self.__mesh
        except AttributeError:
            group_elem = self.group_elem
            self.__mesh = Mesh({group_elem.elem_type: group_elem})
            return self.__mesh

    @property
    def num_dofs_per_node(self) -> int:
        """degrees of freedom per node."""
        return self.__num_dofs_per_node

    @property
    def matrix_type(self) -> MatrixType:
        return self.__matrix_type

    def get_coords(self, concatenate=False):
        """Returns integration point coordinates (x,y,z) for each element."""

        coords = self.group_elem.get_quadrature_coordinates(self.__matrix_type)
        if concatenate:
            return coords
        else:
            return coords[..., 0], coords[..., 1], coords[..., 2]

    def copy(self) -> "Field":
        return copy.deepcopy(self)

    def _get_current_active_node(self) -> int:
        """Returns current active node."""
        return self.__node

    def _set_current_active_node(self, node: int):
        """Sets current active node."""
        assert 0 <= node < self.group_elem.num_nodes_per_element
        self.__node = node

    def _get_current_active_dof(self) -> int:
        """Returns current active dof."""
        return self.__dof

    def _set_current_active_dof(self, dof: int):
        """Sets current active node."""
        assert 0 <= dof < self.__num_dofs_per_node
        self.__dof = dof

    def _get_dofs_values(self) -> _types.FloatArray:
        return self.__dofs_values

    def _set_dofs_values(self, values: _types.FloatArray):
        num_dofs = self.group_elem.num_nodes * self.__num_dofs_per_node
        assert values.ndim == 1 and values.size == num_dofs, (
            f"must be a ({num_dofs},) array but is a {values.shape} array."
        )
        self.__dofs_values = values

    def __mul__(self, other) -> FeArray:
        return self() * other

    def __rmul__(self, other) -> FeArray:
        return other * self()

    def __matmul__(self, other) -> FeArray:
        return self() @ other

    def __rmatmul__(self, other) -> FeArray:
        return other @ self()

    def __add__(self, other) -> FeArray:
        return self() + other

    def __radd__(self, other) -> FeArray:
        return other + self()

    def __sub__(self, other) -> FeArray:
        return self() - other

    def __rsub__(self, other) -> FeArray:
        return other - self()

    def __truediv__(self, other) -> FeArray:
        return self() / other

    def __rtruediv__(self, other) -> FeArray:
        return other / self()

    def __call__(self) -> FeArray:
        """(ne, nq, dpn) FeArray: the active shape function, or the interpolated values while evaluated."""
        if self.__is_currently_evaluated:
            return self.interpolate(self._get_dofs_values())

        node = self._get_current_active_node()
        N_q = self.group_elem.get_shape_functions_ref(self.__matrix_type)
        N_e_q = FeArray.from_quadrature_values(
            N_q[..., node], self.group_elem.num_elements
        )

        if self.__num_dofs_per_node == 1:
            return N_e_q

        ne, nq = N_e_q.shape[:2]
        values = FeArray.zeros(ne, nq, self.__num_dofs_per_node, dtype=float)
        values[..., self._get_current_active_dof()] = N_e_q[..., 0]
        return values

    def dot(self, other):
        return self().dot(other)

    def ddot(self, other):
        return self().ddot(other)

    @property
    def grad(self) -> FeArray:
        """Returns the gradient of the field."""

        dpn = self.__num_dofs_per_node

        if self.__is_currently_evaluated:
            return self.group_elem.get_gradient(
                self._get_dofs_values(), self.matrix_type
            )[..., :dpn, :dpn]

        node = self._get_current_active_node()
        dof = self._get_current_active_dof()

        # get gem matrices
        dN_e_q = self.group_elem.get_shape_derivatives(self.__matrix_type, 1)
        ne, nq, dim, _ = dN_e_q.shape

        array = dN_e_q[..., node]

        if dpn == 1:
            return array
        else:
            new_array = FeArray.zeros(ne, nq, dim, dpn, dtype=float)
            new_array[..., :, dof] = array
            return new_array

    def evaluate_at_elements(
        self,
        function: Callable[["Field"], FeArray],
        dofs_values: np.ndarray,
        return_mean_values: bool = True,
    ) -> np.ndarray:
        """Evaluates the given function for the provided field over the elements.

        ``function`` is evaluated at the quadrature points of every element, giving an ``(ne, nq, ...)`` FeArray; by default those values are averaged over the quadrature points of each element.

        Parameters
        ----------
        function : Callable[[Field], FeArray]
            A function that takes a `Field` as input and returns a `FeArray` of shape ``(ne, nq, ...)``.
        dofs_values : np.ndarray
            Array of shape (nn * field.num_dofs_per_node,) containing the degrees of freedom values.
        return_mean_values : bool, optional
            If True, returns the mean over the quadrature points of each element, of shape ``(ne, ...)``. If False, returns the values at every quadrature point, of shape ``(ne, nq, ...)``. Default is True.
        """

        # set dofs_values
        self._set_dofs_values(np.asarray(dofs_values, dtype=float).ravel())

        self.__is_currently_evaluated = True
        values_e_q = function(self)
        assert isinstance(values_e_q, FeArray), "must be a FeArray"
        self.__is_currently_evaluated = False

        if return_mean_values:
            return values_e_q.mean(1)
        else:
            return values_e_q

    def evaluate_at_nodes(
        self, function: Callable[["Field"], FeArray], dofs_values: np.ndarray
    ) -> np.ndarray:
        """Evaluates the given function for the provided field over the nodes.

        The function is evaluated per element as in :meth:`evaluate_at_elements` (mean over the quadrature points), then those element values are transferred to the nodes with :meth:`Mesh.get_node_values`.

        Parameters
        ----------
        function : Callable[[Field], FeArray]
            A function that takes a `Field` as input and returns a `FeArray`.
        dofs_values : np.ndarray
            Array of shape (nn * field.num_dofs_per_node,) containing the degrees of freedom values.
        """

        values_e = self.evaluate_at_elements(
            function, dofs_values, return_mean_values=True
        )

        mesh = self.__get_group_elem_as_mesh()

        return mesh.get_node_values(values_e)

    def interpolate(self, dofs_values: np.ndarray) -> FeArray:
        """Interpolates degrees of freedom values at each integration point for every element.

        Parameters
        ----------
        dofs_values : np.ndarray
            Array of shape (nn * dpn,) containing the degrees of freedom values.

        Returns
        -------
        FeArray
            The (ne, nq, dpn) finite element array.
        """

        # get mesh data
        group_elem = self.group_elem
        ne = group_elem.num_elements
        nn = group_elem.num_nodes
        npe = group_elem.num_nodes_per_element

        # get dpn
        dofs_values = np.asarray(dofs_values).ravel()
        assert dofs_values.size % nn == 0, "Must be a (nn * dpn) array"
        dpn = dofs_values.size // nn

        # get (ne, npe, dpn) values
        dofs_values_e = group_elem.locate_sol(dofs_values, dpn).reshape(ne, npe, dpn)

        # get (ne, nq, dpn) interpolated values
        N_q = group_elem.get_shape_functions_ref(self.matrix_type)
        values_e_q = np.einsum("end,qin->eqd", dofs_values_e, N_q, optimize="optimal")

        return FeArray.asfearray(values_e_q)


def sym_grad(u: Field) -> FeArray:
    grad = u.grad
    return 0.5 * (grad.T + grad)
