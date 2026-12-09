# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Linear algebra functions."""

import numpy as np
from functools import lru_cache
from typing import TYPE_CHECKING, Union
from ..utilities import _types


def _evaluate(operand):
    """A Field evaluates to its finite element array; anything else is passed through."""
    return operand() if getattr(operand, "_is_fe_field", False) else operand


def _get_base(operand):
    """Drops the FeArray view, so numpy's own machinery handles the operand."""
    if isinstance(operand, FeArray):
        return operand.view(np.ndarray)
    elif isinstance(operand, (list, tuple)):
        return type(operand)(_get_base(item) for item in operand)
    else:
        return operand


def _is_keeping_fe_axes(axis, ndim: int) -> bool:
    """True when a reduction consumes tensor axes only, so the (ne, nq) axes survive."""
    if axis is None:
        return False
    axes = axis if isinstance(axis, tuple) else (axis,)
    return all(a >= 2 if a >= 0 else a >= 2 - ndim for a in axes)


_REDUCERS = frozenset(
    {
        np.sum,
        np.prod,
        np.mean,
        np.std,
        np.var,
        np.median,
        np.average,
        np.max,
        np.min,
        np.amax,
        np.amin,
        np.all,
        np.any,
        np.argmax,
        np.argmin,
    }
)


def _get_fe_shape(operands) -> tuple:
    """The (ne, nq) an operation runs at: the broadcast of its FeArray operands'."""
    shapes = set()
    stack = list(operands)
    while stack:
        operand = stack.pop()
        if isinstance(operand, FeArray):
            shapes.add(operand.shape[:2])
        elif isinstance(operand, (list, tuple)):
            stack.extend(operand)
    if len(shapes) == 1:
        return shapes.pop()
    return np.broadcast_shapes(*shapes) if shapes else ()


class FeArray(np.ndarray):
    """Finite Element array.\n

    FeArray is a Python class designed to optimize finite element simulations by leveraging NumPy arrays with a shape of `(ne, nq, ...)`. This structure enables vectorized operations, eliminating the need for slow loops over elements and integration points. By using np.einsum, it efficiently handles tensor computations, significantly improving performance and code clarity for finite element analyses.

    Two rules govern how it mixes with other arrays:

    - **Rank.** A FeArray's tensor rank is ``ndim - 2`` and a plain array's is its own ``ndim``
      -- always, with no exception and nothing inferred from a shape coincidence. So a
      ``(ne, nq)`` FeArray is a scalar field even where ``ne`` and ``nq`` match a tensor's
      dimensions, and a plain array is a constant tensor held at every quadrature point. Fields are
      padded to the widest rank, then broadcast once. A plain array that is really a field must
      say so with :meth:`broadcast`, or it multiplies out as a constant tensor.
    - **Type.** An operation stays a FeArray exactly when the ``(ne, nq)`` axes come out
      unchanged. ``np.einsum``, ``np.where`` and ``np.linalg.solve`` keep them; ``reshape``,
      ``ravel`` and a sum over elements do not.
    """

    # Union, not `|`: the class is not defined yet, and `|` cannot take its name as a string
    FeArrayALike = Union["FeArray", _types.AnyArray]  # noqa: UP007

    def __new__(cls, input_array):
        obj = np.asarray(input_array).view(cls)
        if obj.ndim < 2:
            raise ValueError("The input array must have at least 2 dimensions.")
        return obj

    def __array_finalize__(self, obj: _types.AnyArray | None):
        # This method is automatically called when new instances are created.
        # It can be used to initialize additional attributes if necessary.
        if obj is None:
            return

    def __check_fe_dims(self) -> None:
        """A FeArray must keep its leading (ne, nq) axes.

        ``__new__`` enforces that, but indexing and reshaping do not go through it: ``fe[0]``
        returns a FeArray of one dimension, whose finite element rank would be -1. Nothing
        downstream expects that, so it is caught here rather than surfacing later as a
        confusing shape error.
        """
        if self.ndim < 2:
            raise ValueError(
                f"this FeArray has shape {self.shape}, which has lost the leading "
                "(ne, nq) axes -- indexing or reshaping dropped them. Use np.asarray(...) "
                "if plain array semantics are what is wanted here."
            )

    def __getitem__(self, key):
        res = super().__getitem__(key)
        if isinstance(res, FeArray) and FeArray.__is_consuming_fe_axis(key, self.ndim):
            return res.view(np.ndarray)
        return res

    @staticmethod
    def __is_consuming_fe_axis(key, ndim: int) -> bool:
        """True when ``key`` takes axis 0 or 1 with an integer, merges them with a mask, or inserts an axis before them."""
        key = key if isinstance(key, tuple) else (key,)
        widths = [
            (
                0
                if k is None or k is Ellipsis
                else k.ndim
                if isinstance(k, np.ndarray) and k.dtype.kind == "b"
                else 1
            )
            for k in key
        ]
        axis = 0
        for k, width in zip(key, widths):
            if axis >= 2:
                return False
            elif k is Ellipsis:
                axis += ndim - sum(widths)
            elif k is None:
                return True
            elif width > 1 or (np.ndim(k) == 0 and isinstance(k, (int, np.integer))):
                return True
            else:
                axis += width
        return False

    @property
    def _shape(self) -> tuple:
        """finite element shape"""
        self.__check_fe_dims()
        return self.shape[2:]

    @property
    def _ndim(self) -> int:
        """finite element ndim"""
        self.__check_fe_dims()
        return self.ndim - 2

    @staticmethod
    def _align(operands: tuple) -> tuple:
        """Pads each field's tensor rank up to the widest, so one numpy broadcast is correct.

        The finite element axes then line up on the left and the tensor axes on the right,
        which is numpy's own rule.
        """
        # by far the commonest case: all fields of the same shape, nothing to line up
        shape = operands[0].shape if isinstance(operands[0], FeArray) else None
        for op in operands:
            if not isinstance(op, FeArray) or op.shape != shape:
                break
        else:
            return operands

        operands = tuple(_evaluate(op) for op in operands)
        ranks = [
            op.ndim - 2 if isinstance(op, FeArray) else np.ndim(op) for op in operands
        ]
        nt = max(ranks)
        return tuple(
            (
                op[(slice(None), slice(None)) + (None,) * (nt - rank)]
                if isinstance(op, FeArray) and rank < nt
                else op
            )
            for op, rank in zip(operands, ranks)
        )

    @staticmethod
    def _lift_plain(operands: tuple) -> tuple | None:
        """The plain arrays among ``operands`` broadcast as constant tensors; ``None`` when there is none to lift."""
        fe = next((op for op in operands if isinstance(op, FeArray)), None)
        if fe is None or all(
            isinstance(op, FeArray) or np.ndim(op) == 0 for op in operands
        ):
            return None
        ne, nq = fe.shape[:2]
        return tuple(
            (
                op
                if isinstance(op, FeArray) or np.ndim(op) == 0
                else FeArray.broadcast(op, ne, nq, tensor_shape=np.shape(op))
            )
            for op in operands
        )

    @staticmethod
    def __wrap(res, fe_shape: tuple):
        """A result is a field exactly when it came out on the operation's (ne, nq) axes."""
        if not isinstance(res, np.ndarray):
            return res
        elif res.ndim >= 2 and res.shape[:2] == fe_shape:
            return res.view(FeArray)
        else:
            return np.asarray(res)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        # numpy asks that a subclass put all its override logic here rather than also defining
        # __add__ and friends, so that the type hierarchy is decided in one place
        elementwise = method == "__call__" and ufunc.signature is None

        # two fields of the same shape need no alignment and no rewrapping decision; this is
        # the overwhelming majority of calls, and it is what keeps small arrays cheap
        if elementwise and not kwargs and len(inputs) == 2:
            left, right = inputs
            if (
                type(left) is FeArray
                and type(right) is FeArray
                and left.shape == right.shape
            ):
                return ufunc(left.view(np.ndarray), right.view(np.ndarray)).view(
                    FeArray
                )

        if elementwise:
            inputs = FeArray._align(inputs)
        elif ufunc is np.matmul and method == "__call__" and not kwargs:
            # a plain operand is a constant tensor: numpy's own matmul would read the
            # FeArray's quadrature points as matrix rows
            lifted = FeArray._lift_plain(inputs)
            if lifted is not None:
                left, right = lifted
                return left.__matmul__(right)

        # ndarray refuses to run a ufunc on a subclass that overrides __array_ufunc__, so hand
        # it plain views -- of the `out` and `where` operands too, or the call comes straight
        # back here -- and put the type back afterwards
        out = kwargs.pop("out", None) if kwargs else None
        if kwargs:
            kwargs = {key: _get_base(value) for key, value in kwargs.items()}
        if out is not None:
            kwargs["out"] = _get_base(out)

        args = [_get_base(array) for array in inputs]
        res = (
            ufunc(*args, **kwargs)
            if elementwise
            else getattr(ufunc, method)(*args, **kwargs)
        )

        if out is not None:
            return out[0] if len(out) == 1 else out
        elif elementwise and type(res) is np.ndarray:
            # broadcasting against a FeArray always keeps the (ne, nq) axes
            return res.view(FeArray)
        fe_shape = _get_fe_shape(inputs)
        if isinstance(res, tuple):
            return tuple(FeArray.__wrap(array, fe_shape) for array in res)
        return FeArray.__wrap(res, fe_shape)

    def __array_function__(self, func, types, args, kwargs):
        # numpy's own implementations broadcast the plain way and must keep doing so: einsum
        # with optimize= reaches for np.multiply internally, which would otherwise come back
        # through __array_ufunc__ and be aligned a second time
        fe_shape = _get_fe_shape(args) or _get_fe_shape(kwargs.values())
        # numpy calls a dispatched reduction on the stripped array, so the method wrapper never
        # sees it and the axis has to be read here instead
        if func in _REDUCERS:
            axis = kwargs.get("axis", args[1] if len(args) > 1 else None)
            if not _is_keeping_fe_axes(axis, np.ndim(args[0])):
                fe_shape = ()
        args = tuple(_get_base(arg) for arg in args)
        kwargs = {key: _get_base(value) for key, value in kwargs.items()}
        res = super().__array_function__(func, types, args, kwargs)
        return FeArray.__wrap(res, fe_shape)

    @property
    def T(self) -> "FeArray":  # type: ignore [override]
        if self._ndim == 2:
            # swapaxes returns a view — no allocation
            return FeArray.asfearray(np.swapaxes(np.asarray(self), -1, -2))
        elif self._ndim > 2:
            # np.transpose returns a view — no allocation
            n = self.ndim
            axes = tuple(range(2)) + tuple(range(n - 1, 1, -1))
            return FeArray.asfearray(np.asarray(self).transpose(axes))
        else:
            return FeArray.asfearray(self)

    def __matmul__(self, other) -> "FeArray":
        ndim1 = self._ndim

        if isinstance(other, FeArray):
            ndim2 = other._ndim
        elif isinstance(other, np.ndarray):
            ndim2 = other.ndim
        elif getattr(other, "_is_fe_field", False):
            other: FeArray = other()  # type: ignore [no-redef]
            ndim2 = other._ndim
        else:
            raise TypeError("`other` must be either a FeArray, NDArray or a Field.")

        if ndim1 == ndim2 == 1:
            return self.dot(other)
        elif ndim1 == ndim2 == 2:
            return super().__matmul__(other)
        elif ndim1 == 1 and ndim2 == 2:
            return FeArray.asfearray(np.einsum("...i,...ij->...j", self, other))
        elif ndim1 == 2 and ndim2 == 1:
            return FeArray.asfearray(np.einsum("...ij,...j->...i", self, other))
        else:
            return self.dot(other)

    if TYPE_CHECKING:
        # Elementwise operators: numpy's stubs type them as ndarray, but ``__array_ufunc__`` keeps
        # the FeArray. Declared for the type checker only, so no Python call wraps each operation.
        def __mul__(self, other) -> "FeArray": ...  # type: ignore [override]
        def __rmul__(self, other) -> "FeArray": ...  # type: ignore [override]
        def __add__(self, other) -> "FeArray": ...  # type: ignore [override]
        def __radd__(self, other) -> "FeArray": ...  # type: ignore [override]
        def __sub__(self, other) -> "FeArray": ...  # type: ignore [override]
        def __rsub__(self, other) -> "FeArray": ...  # type: ignore [override]
        def __truediv__(self, other) -> "FeArray": ...  # type: ignore [override]
        def __rtruediv__(self, other) -> "FeArray": ...  # type: ignore [override]
        def __pow__(self, other, mod=None) -> "FeArray": ...  # type: ignore [override]
        def __neg__(self) -> "FeArray": ...

    @staticmethod
    @lru_cache(maxsize=16)
    def _get_dot_subscript(ndim1: int, ndim2: int) -> str:
        """Build and cache the einsum subscript for dot(ndim1, ndim2)."""
        _idx = {0: "", 1: "i", 2: "ij", 4: "ijkl"}
        idx1 = _idx[ndim1]
        idx2 = "".join(chr(ord(v) + ndim1 - 1) for v in _idx[ndim2])
        end = (idx1 + idx2).replace(idx1[-1], "")
        return f"...{idx1},...{idx2}->...{end}"

    @staticmethod
    @lru_cache(maxsize=16)
    def _get_ddot_subscript(ndim1: int, ndim2: int) -> str:
        """Build and cache the einsum subscript for ddot(ndim1, ndim2)."""
        _idx = {0: "", 1: "i", 2: "ij", 4: "ijkl"}
        idx1 = _idx[ndim1]
        idx2 = "".join(chr(ord(v) + ndim1 - 2) for v in _idx[ndim2])
        end = (idx1 + idx2).replace(idx1[-1], "").replace(idx1[-2], "")
        return f"...{idx1},...{idx2}->...{end}"

    def dot(self, other) -> "FeArray":  # type: ignore [override]
        ndim1 = self._ndim
        if ndim1 == 0:
            raise ValueError("Must be at least a finite element vector (ne, nq, i).")

        if isinstance(other, FeArray):
            ndim2 = other._ndim
        elif isinstance(other, np.ndarray):
            ndim2 = other.ndim
        elif getattr(other, "_is_fe_field", False):
            other: FeArray = other()  # type: ignore [no-redef]
            ndim2 = other._ndim
        else:
            raise TypeError("`other` must be either a FeArray, NDArray or a Field.")

        if ndim2 == 0:
            raise ValueError(
                "`other` must be at least a finite element vector (ne, nq, i)."
            )

        result = np.einsum(self._get_dot_subscript(ndim1, ndim2), self, other)

        return FeArray.asfearray(result)

    def ddot(self, other) -> "FeArray":
        ndim1 = self._ndim
        if ndim1 < 2:
            raise ValueError("Must be at least a finite element matrix (ne, nq, i, j).")

        if isinstance(other, FeArray):
            ndim2 = other._ndim
        elif isinstance(other, np.ndarray):
            ndim2 = other.ndim
        elif getattr(other, "_is_fe_field", False):
            other: FeArray = other()  # type: ignore [no-redef]
            ndim2 = other._ndim
        else:
            raise TypeError("`other` must be either a FeArray, NDArray or a Field.")

        if ndim2 < 2:
            raise ValueError(
                "`other` must be at least a finite element matrix (ne, nq, i, j)."
            )

        result = np.einsum(self._get_ddot_subscript(ndim1, ndim2), self, other)

        return result.view(FeArray)

    # A reduction over a tensor axis is still a field; one over elements or quadrature points is
    # not. Which axes were consumed is read from `axis`, never guessed from the result shape.
    @staticmethod
    def _make_reducer(_name: str):
        _parent = getattr(np.ndarray, _name)

        def _reducer(self, *args, **kwargs):
            res = _parent(self, *args, **kwargs)
            axis = kwargs.get("axis", args[0] if args else None)
            if _is_keeping_fe_axes(axis, self.ndim) and getattr(res, "ndim", 0) >= 2:
                return res.view(FeArray)
            return np.asarray(res)

        _reducer.__name__ = _name
        _reducer.__qualname__ = f"FeArray.{_name}"
        _reducer.__doc__ = (
            f"``np.{_name}()`` wrapper — ``ndarray`` unless (ne, nq) survives."
        )
        return _reducer

    for _name in (
        "sum",
        "prod",
        "mean",
        "std",
        "var",
        "max",
        "min",
        "argmax",
        "argmin",
        "all",
        "any",
        "ravel",
    ):
        locals()[_name] = _make_reducer(_name)
    del _name, _make_reducer

    def reshape(self, *args, **kwargs):
        new = super().reshape(*args, **kwargs)
        if self.ndim >= 2 and new.shape[:2] == self.shape[:2]:
            return new
        return np.asarray(new)

    def integrate(self) -> np.ndarray:
        """Integrate over the quadrature-point axis (axis 1). Returns ``(ne, ...)`` ndarray."""
        return np.asarray(super().sum(axis=1))

    def _get_idx(self, *arrays) -> list[_types.AnyArray]:
        ndim = len(arrays) + 2

        ne, nq = self.shape[:2]

        def get_shape(i: int, array: _types.AnyArray):
            shape = np.ones(ndim, dtype=int)
            shape[i] = array.size
            return np.reshape(array, shape)

        idx = [
            get_shape(i, val)
            for i, val in enumerate([np.arange(ne), np.arange(nq), *arrays])
        ]

        return idx

    def _assemble(self, *arrays, value: FeArrayALike):
        idx = self._get_idx(*arrays)

        self[tuple(idx)] = value

    @staticmethod
    def asfearray(array) -> "FeArray":
        """Views ``array`` as a FeArray: its axes 0 and 1 already are ``(ne, nq)``, the caller's responsibility; lift anything else with :meth:`broadcast`."""
        if not isinstance(array, np.ndarray):
            array = np.asarray(array)
        if array.ndim < 2:
            raise ValueError(
                f"cannot view a {array.shape} array as a FeArray: it has no (ne, nq) axes. "
                "Lift it with FeArray.broadcast, or keep it a plain array."
            )
        return array.view(FeArray)

    @staticmethod
    def from_quadrature_values(value_q, num_elements: int) -> "FeArray":
        """Reference values ``(nq, ...)`` repeated over ``num_elements`` elements, as a read-only view."""
        return FeArray.asfearray(
            np.broadcast_to(value_q, (num_elements, *np.shape(value_q)))
        )

    @staticmethod
    def from_element_values(value_e, num_quadrature_points: int) -> "FeArray":
        """Per-element values ``(ne, ...)`` repeated over ``num_quadrature_points`` quadrature points, as a read-only view."""
        value_e = np.asarray(value_e)
        return FeArray.asfearray(
            np.broadcast_to(
                value_e[:, None],
                (value_e.shape[0], num_quadrature_points, *value_e.shape[1:]),
            )
        )

    @staticmethod
    def broadcast(
        value,
        num_elements: int,
        num_quadrature_points: int,
        *,
        tensor_shape: tuple[int, ...],
    ) -> "FeArray":
        """``value`` as ``(num_elements, num_quadrature_points, *tensor_shape)``: its tail must be ``tensor_shape`` and its lead ``()``, ``(num_elements,)`` or ``(num_elements, num_quadrature_points)``, else raise; nothing is guessed from shape.

        A constant comes back as a read-only view (consume, never mutate in place); see :meth:`broadcast_coef` for a scalar field that may stay a float.
        """
        tensor_shape = tuple(tensor_shape)
        if isinstance(value, FeArray):
            if value.shape != (num_elements, num_quadrature_points, *tensor_shape):
                raise ValueError(
                    f"a FeArray of shape {value.shape} cannot be held at "
                    f"(ne, nq, *tensor_shape) = {(num_elements, num_quadrature_points, *tensor_shape)}."
                )
            return value
        arr = np.asarray(value)
        nt = len(tensor_shape)
        lead, tail = arr.shape[: arr.ndim - nt], arr.shape[arr.ndim - nt :]
        if arr.ndim < nt or tail != tensor_shape:
            raise ValueError(
                f"a value of shape {arr.shape} must end with tensor_shape {tensor_shape}."
            )
        if lead == (num_elements, num_quadrature_points):
            return FeArray.asfearray(arr)
        elif lead == (num_elements,):
            return FeArray.asfearray(
                np.broadcast_to(
                    arr[:, None], (num_elements, num_quadrature_points, *tail)
                )
            )
        elif lead == ():
            return FeArray.asfearray(
                np.broadcast_to(arr, (num_elements, num_quadrature_points, *tail))
            )
        raise ValueError(
            f"a value of shape {arr.shape} has leading axes {lead}: expected (), "
            f"(ne,) = ({num_elements},) or (ne, nq) = ({num_elements}, {num_quadrature_points})."
        )

    @staticmethod
    def broadcast_coef(
        value, num_elements: int, num_quadrature_points: int
    ) -> "FeArray | float":
        """A scalar coefficient field: a 0-d ``value`` stays a float, uniform over the elements and quadrature points, else :meth:`broadcast` with ``tensor_shape=()``."""
        if np.ndim(value) == 0:
            return float(value)
        return FeArray.broadcast(
            value, num_elements, num_quadrature_points, tensor_shape=()
        )

    @staticmethod
    def __normalize_shape(shape: tuple) -> tuple:
        """Accepts both ``zeros(ne, nq, 6)`` and ``zeros((ne, nq, 6))``."""
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            return tuple(shape[0])
        return shape

    @staticmethod
    def zeros(*shape, dtype=None) -> "FeArray":
        return FeArray.asfearray(
            np.zeros(FeArray.__normalize_shape(shape), dtype=dtype)
        )

    @staticmethod
    def ones(*shape, dtype=None) -> "FeArray":
        return FeArray.asfearray(np.ones(FeArray.__normalize_shape(shape), dtype=dtype))


def __check_mat(mat: FeArray.FeArrayALike) -> None:
    assert (
        isinstance(mat, np.ndarray) and mat.ndim >= 2 and mat.shape[-2] == mat.shape[-1]
    ), "must be a (..., dim, dim) array"
    dim = mat.shape[-1]
    assert dim > 0


def transpose(mat: FeArray.FeArrayALike) -> FeArray.FeArrayALike:
    """Computes transpose(mat)"""
    assert isinstance(mat, np.ndarray) and mat.ndim >= 2
    res: FeArray.FeArrayALike = np.swapaxes(mat, -1, -2)

    if isinstance(mat, FeArray):
        res = FeArray.asfearray(res)

    return res


def trace(mat: FeArray.FeArrayALike) -> FeArray.FeArrayALike:
    """Computes trace(mat)"""
    __check_mat(mat)
    # same as np.trace(A, axis1=-2, axis2=-1)
    res: FeArray.FeArrayALike = np.einsum("...ii->...", mat)

    if isinstance(mat, FeArray):
        res = FeArray.asfearray(res)

    return res


def det(mat: FeArray.FeArrayALike) -> FeArray.FeArrayALike:
    """Computes det(mat)"""
    __check_mat(mat)

    dim = mat.shape[-1]

    if dim == 1:
        det = mat[..., 0, 0]

    elif dim == 2:
        a = mat[..., 0, 0]
        b = mat[..., 0, 1]
        c = mat[..., 1, 0]
        d = mat[..., 1, 1]

        det = (a * d) - (c * b)

    elif dim == 3:
        a11 = mat[..., 0, 0]
        a12 = mat[..., 0, 1]
        a13 = mat[..., 0, 2]
        a21 = mat[..., 1, 0]
        a22 = mat[..., 1, 1]
        a23 = mat[..., 1, 2]
        a31 = mat[..., 2, 0]
        a32 = mat[..., 2, 1]
        a33 = mat[..., 2, 2]

        det = (
            a11 * ((a22 * a33) - (a32 * a23))
            - a12 * ((a21 * a33) - (a31 * a23))
            + a13 * ((a21 * a32) - (a31 * a22))
        )

    else:
        det = np.linalg.det(mat)

    if isinstance(mat, FeArray):
        det = FeArray.asfearray(det)

    return det


def inv(mat: FeArray.FeArrayALike):
    """Computes inv(mat)"""
    __check_mat(mat)

    dim = mat.shape[-1]

    if dim == 1:
        inv = 1 / mat

    elif dim == 2:
        # mat = [alpha, beta          inv(mat) = 1/det_mat * [b, -beta
        #        a    , b   ]                            -a,  alpha]

        inv = np.zeros_like(mat, dtype=float)

        det_mat = det(mat)

        alpha = mat[..., 0, 0]
        beta = mat[..., 0, 1]
        a = mat[..., 1, 0]
        b = mat[..., 1, 1]

        adj = np.zeros_like(mat)

        adj[..., 0, 0] = b
        adj[..., 0, 1] = -beta
        adj[..., 1, 0] = -a
        adj[..., 1, 1] = alpha

        inv = np.einsum("...,...ij->...ij", 1 / det_mat, adj)

    elif dim == 3:
        # optimized such that invmat = 1/det_mat * Adj(mat)
        # https://fr.wikihow.com/calculer-l'inverse-d'une-matrice-3x3

        det_mat = det(mat)

        mat_t = transpose(mat)

        a00 = mat_t[..., 0, 0]
        a01 = mat_t[..., 0, 1]
        a02 = mat_t[..., 0, 2]
        a10 = mat_t[..., 1, 0]
        a11 = mat_t[..., 1, 1]
        a12 = mat_t[..., 1, 2]
        a20 = mat_t[..., 2, 0]
        a21 = mat_t[..., 2, 1]
        a22 = mat_t[..., 2, 2]

        det00 = (a11 * a22) - (a21 * a12)
        det01 = (a10 * a22) - (a20 * a12)
        det02 = (a10 * a21) - (a20 * a11)
        det10 = (a01 * a22) - (a21 * a02)
        det11 = (a00 * a22) - (a20 * a02)
        det12 = (a00 * a21) - (a20 * a01)
        det20 = (a01 * a12) - (a11 * a02)
        det21 = (a00 * a12) - (a10 * a02)
        det22 = (a00 * a11) - (a10 * a01)

        adj = np.zeros_like(mat)

        # Don't forget the - or + !!!
        adj[..., 0, 0] = det00
        adj[..., 0, 1] = -det01
        adj[..., 0, 2] = det02
        adj[..., 1, 0] = -det10
        adj[..., 1, 1] = det11
        adj[..., 1, 2] = -det12
        adj[..., 2, 0] = det20
        adj[..., 2, 1] = -det21
        adj[..., 2, 2] = det22

        inv = np.einsum("...,...ij->...ij", 1 / det_mat, adj)

    else:
        inv = np.linalg.inv(mat)

    if isinstance(mat, FeArray):
        inv = FeArray.asfearray(inv)

    return inv


def tensor_prod(
    A: FeArray.FeArrayALike,
    B: FeArray.FeArrayALike,
    symmetric=False,
    ndim: int | None = None,
) -> FeArray:
    """Computes tensor product.

    Parameters
    ----------
    A : FeArray.FeArrayALike
        array A
    B : FeArray.FeArrayALike
        array B
    symmetric : bool, optional
        do symmetric product, by default False
    ndim : int, optional
        ndim=1 -> vect or ndim=2 -> matrix, by default None

    Returns
    -------
    FeArray.FeArrayALike:
        the calculated tensor product
    """

    assert isinstance(A, np.ndarray)
    assert isinstance(B, np.ndarray)

    use_fe_array = isinstance(A, FeArray) or isinstance(B, FeArray)
    if use_fe_array:
        A, B = FeArray._lift_plain((A, B)) or (A, B)

    if ndim is None:
        ndim = A._ndim if isinstance(A, FeArray) else A.ndim

    assert ndim in [1, 2], "A and B must be vectors (i) or matrices (ij)"

    error = "A and B must have the same dimensions"
    if use_fe_array:
        ndim1 = A._ndim if isinstance(A, FeArray) else A.ndim
        ndim2 = B._ndim if isinstance(B, FeArray) else B.ndim
        assert ndim1 == ndim2, error
    else:
        assert A.size == B.size, error

    if ndim == 1:
        # vectors
        # Ai Bj
        res = np.einsum("...i,...j->...ij", A, B)

    elif ndim == 2:
        # matrices
        if symmetric:
            # 1/2 * (Aik Bjl + Ail Bjk) = 1/2 (p1 + p2)
            p1 = np.einsum("...ik,...jl->...ijkl", A, B)
            p2 = np.einsum("...il,...jk->...ijkl", A, B)
            res = 1 / 2 * (p1 + p2)
        else:
            # Aij Bkl
            res = np.einsum("...ij,...kl->...ijkl", A, B)

    else:
        raise Exception("Not implemented")

    if use_fe_array:
        res = FeArray.asfearray(res)

    return res


def norm(array: FeArray.FeArrayALike, **kwargs) -> FeArray.FeArrayALike:
    """`np.linalg.norm()` wrapper; without ``axis``, a FeArray's is taken over its tensor axes (Frobenius for any rank).\n
    see https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html"""

    if isinstance(array, FeArray) and "axis" not in kwargs:
        if array._ndim == 0:
            return np.abs(array)
        elif "ord" in kwargs:
            kwargs["axis"] = -1 if array._ndim == 1 else (-2, -1)
        else:
            axes = tuple(range(2, array.ndim))
            return np.sqrt((np.asarray(array) ** 2).sum(axis=axes)).view(FeArray)

    res: FeArray.FeArrayALike = np.linalg.norm(array, **kwargs)

    if isinstance(array, FeArray):
        res = FeArray.asfearray(res)

    return res


def normalize(array: FeArray.FeArrayALike, axis: int = -1) -> FeArray.FeArrayALike:
    """Unit-normalize ``array`` along ``axis``.

    Each slice is divided by its Euclidean length. Zero-norm slices are left
    unchanged (no division by zero), so a zero vector stays zero. Returns a
    ``FeArray`` when given one.

    Parameters
    ----------
    array : FeArray.FeArrayALike
        Values to normalize, e.g. a direction field ``(ne, nq, 3)``.
    axis : int, optional
        Axis along which the norm is taken, by default ``-1``.
    """
    arr = np.asarray(array)
    norm = np.linalg.norm(arr, axis=axis, keepdims=True)
    # leave zero-norm slices untouched (avoid 0/0): divide by 1 there
    norm = np.where(norm == 0.0, 1.0, norm)
    res: FeArray.FeArrayALike = arr / norm

    if isinstance(array, FeArray):
        res = FeArray.asfearray(res)

    return res
