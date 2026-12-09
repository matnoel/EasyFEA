# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module containing the BiLinearForm and LinearForm classes used to construct arbitrary fem matrices."""

from abc import ABC, abstractmethod
import importlib
import sys
from typing import Callable, TYPE_CHECKING
import numpy as np
from scipy.sparse import csr_matrix

# from fem
from ._fearray import FeArray

if TYPE_CHECKING:
    from ._field import Field


class _Form(ABC):
    """Form class from which BilinearForm and LinearForm are derived."""

    def __init__(self, form: Callable[..., FeArray.FeArrayALike]):
        self._form = form

    def __call__(self, *args, **kwds):
        return self._form(*args, **kwds)

    def __reduce_ex__(self, protocol):
        # a decorated form: its function's name holds the form, so pickle the form by that name
        module, name = self._form.__module__, self._form.__qualname__
        if getattr(sys.modules.get(module), name, None) is self:
            return _get_named, (module, name)
        return super().__reduce_ex__(protocol)

    @abstractmethod
    def integrate_over_elements(self, field: "Field") -> np.ndarray:
        """Integrates the form with the field on elements: its integrand is weighted by the Jacobian at the quadrature points and summed per element.

        Parameters
        ----------
        field : Field
            field

        Returns
        -------
        np.ndarray
            the integrated (ne, ...) numpy array
        """

    @abstractmethod
    def assemble(self, field: "Field") -> csr_matrix:
        pass


def _get_named(module: str, name: str) -> _Form:
    """The form named `name` in `module`."""
    return getattr(importlib.import_module(module), name)


class BiLinearForm(_Form):
    """Bilinear form."""

    def integrate_over_elements(self, field):

        # get field data
        dpn = field.num_dofs_per_node
        group_elem = field.group_elem
        npe = group_elem.num_nodes_per_element

        # init data array
        data = np.zeros((group_elem.num_elements, npe * dpn, npe * dpn), dtype=float)

        # get form function
        form = self._form

        # set u and v field
        u = field
        v = field.copy()

        # get dofs and nodes
        dofs = np.arange(npe * dpn)
        nodes = np.arange(npe).reshape(npe, 1).repeat(dpn, axis=1).ravel()

        # get dX to integrate
        dX_e_q = group_elem.get_weighted_jacobian(field.matrix_type)

        # loop over u dofs
        for i in dofs:
            # activate node and dof for u
            u._set_current_active_node(nodes[i])
            u._set_current_active_dof(i % dpn)

            # loop over v dofs
            for j in dofs:
                # activate node and dof for v
                v._set_current_active_node(nodes[j])
                v._set_current_active_dof(j % dpn)

                # get (ne, nq) array
                values_e_q = form(u, v)

                # sum on quadrature points
                values_e = (values_e_q * dX_e_q).integrate()

                # rows are test functions (v), columns trial functions (u)
                data[:, j, i] = values_e

        return data

    def assemble(self, field) -> csr_matrix:
        """Assemble de form with the field.

        Parameters
        ----------
        field : Field
            field

        Returns
        -------
        csr_matrix
            the assembled (nn * dpn, nn * dpn) sparse matrix.
        """

        # get field data
        dpn = field.num_dofs_per_node
        group_elem = field.group_elem

        # get values
        values = self.integrate_over_elements(field=field).ravel()
        rows = group_elem.get_rows(dpn).ravel()
        columns = group_elem.get_columns(dpn).ravel()

        # get shape
        num_dofs = group_elem.num_nodes * dpn
        shape = (num_dofs, num_dofs)

        assert values.size == rows.size, f"Not enough data to fill a {shape} matrix."
        matrix = csr_matrix((values.ravel(), (rows, columns)), shape=shape)

        return matrix


class LinearForm(_Form):
    """Linear form."""

    def integrate_over_elements(self, field):

        # get field data
        dpn = field.num_dofs_per_node
        group_elem = field.group_elem
        npe = group_elem.num_nodes_per_element

        data = np.zeros((group_elem.num_elements, npe * dpn), dtype=float)

        # get form function
        form = self._form

        # get v field
        v = field

        # get dofs and nodes
        dofs = np.arange(npe * dpn)
        nodes = np.arange(npe).reshape(npe, 1).repeat(dpn, axis=1).ravel()

        # get dX to integrate
        dX_e_q = group_elem.get_weighted_jacobian(field.matrix_type)

        # loop over u dofs
        for i in dofs:
            # activate node and dof for v
            v._set_current_active_node(nodes[i])
            v._set_current_active_dof(i % dpn)

            # get (ne, nq) array
            values_e_q = form(v)

            # sum on quadrature points
            values_e = (values_e_q * dX_e_q).integrate()

            # add data
            data[:, i] = values_e.reshape(-1)

        return data

    def assemble(self, field) -> csr_matrix:
        """Assemble de form with the field.

        Parameters
        ----------
        field : Field
            field

        Returns
        -------
        csr_matrix
            the assembled (nn * dpn, 1) sparse vector.
        """

        # get field data
        dpn = field.num_dofs_per_node
        group_elem = field.group_elem

        # get values
        values = self.integrate_over_elements(field=field).ravel()
        rows = group_elem.get_assembly(dpn).ravel()
        columns = np.zeros_like(rows)

        # get shape
        num_dofs = group_elem.num_nodes * dpn
        shape = (num_dofs, 1)

        assert values.size == rows.size, f"Not enough data to fill a {shape} vector."
        matrix = csr_matrix((values.ravel(), (rows, columns)), shape=shape)

        return matrix
