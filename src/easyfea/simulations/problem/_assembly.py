# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Assembly of one problem's contributions into A and b."""

from typing import TYPE_CHECKING, Callable

import numpy as np
from scipy import sparse
from scipy.sparse import _sparsetools

from ...fem._function_space import _FunctionSpace
from ...utilities import _types
from ._dof_layout import DofLayout
from ._problem_type import ProblemType
from ._terms import _MATRICES, _Contribution

if TYPE_CHECKING:
    from ...fem import _GroupElem


class Assembly:
    """What one problem's contributions sum to (A, b, products) on its fixed `dof_layout`, with their CSR maps; Lagrange rows excluded."""

    def __init__(self, dof_layout: DofLayout) -> None:
        self.dof_layout = dof_layout
        self.__maps: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}
        """`{contributing: csr map}`"""
        self.__dict_dofs_e: dict[tuple[str, _GroupElem], _types.IntArray] = {}
        """`{(field, group): dofs_e}`"""

    @property
    def num_dofs(self) -> int:
        """Number of dofs."""
        return self.dof_layout.num_dofs

    def assemble_matrix(
        self,
        list_contribution: list[_Contribution],
        coefs: tuple[float, float, float],
    ) -> sparse.csr_matrix:
        """`coef_k·K + coef_c·C + coef_m·M` from the contributions, on the map of every group it fills; read-only."""
        matrices = [
            contribution
            for contribution in list_contribution
            if contribution.slot in _MATRICES
        ]
        A = _sum(matrices, coefs, self.num_dofs, self.__get_map)
        A.data.flags.writeable = False
        return A

    def __compute_csr_map(
        self, contributing: tuple
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """`(inv, indices, indptr, nnz)`: `inv[k]` the CSR-data slot element entry `k` feeds, the rest scipy's canonical pattern; `inv` int32, slots bounded by nnz < 2^31."""
        dof_layout = self.dof_layout
        num_dofs = dof_layout.num_dofs
        list_rows, list_cols = [], []
        for (r, c), groups in contributing:
            for group_elem in groups:
                rows_e = dof_layout.get_dofs(r, group_elem)
                cols_e = dof_layout.get_dofs(c, group_elem)
                list_rows.append(
                    _FunctionSpace._get_rows(rows_e, cols_e.shape[1]).ravel()
                )
                list_cols.append(
                    _FunctionSpace._get_columns(cols_e, rows_e.shape[1]).ravel()
                )
        rows = np.concatenate(list_rows)
        cols = np.concatenate(list_cols)

        # two stable counting sorts (column, then row) sort each row without a per-row sort
        size = rows.size
        if size == 0:
            return (
                np.empty(0, np.int32),
                np.empty(0, np.int32),
                np.zeros(num_dofs + 1, np.int32),
                0,
            )
        if size >= np.iinfo(np.int32).max:
            raise OverflowError(f"{size} element entries exceed the int32 CSR map.")
        dtype = np.int32
        rows = rows.astype(dtype)
        cols = cols.astype(dtype)
        ranks_by_col = np.empty(size, dtype)
        rows_by_col = np.empty(size, dtype)
        indptr = np.empty(num_dofs + 1, dtype)
        _sparsetools.coo_tocsr(
            num_dofs, num_dofs, size, cols, rows, np.arange(size, dtype=dtype),
            indptr, rows_by_col, ranks_by_col,
        )  # fmt: skip
        cols_by_col = np.repeat(np.arange(num_dofs, dtype=dtype), np.diff(indptr))
        indices = np.empty(size, dtype)
        ranks = np.empty(size, dtype)
        _sparsetools.coo_tocsr(
            num_dofs, num_dofs, size, rows_by_col, cols_by_col, ranks_by_col,
            indptr, indices, ranks,
        )  # fmt: skip
        is_new = np.empty(size, bool)
        is_new[0] = True
        np.not_equal(indices[1:], indices[:-1], out=is_new[1:])
        is_new[indptr[1:-1][indptr[1:-1] < size]] = True
        starts = np.flatnonzero(is_new)
        nnz = starts.size
        inv = np.empty(size, np.int32)
        inv[ranks] = np.repeat(
            np.arange(nnz, dtype=np.int32), np.diff(starts, append=size)
        )
        return (
            inv,
            indices[starts].astype(np.int32),
            np.searchsorted(starts, indptr).astype(np.int32),
            nnz,
        )

    def __get_map(
        self, contributing: tuple
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """The CSR map of the contributing blocks, kept per `contributing`."""
        csr_map = self.__maps.get(contributing)
        if csr_map is None:
            csr_map = self.__compute_csr_map(contributing)
            self.__maps[contributing] = csr_map
        return csr_map

    def get_operator(
        self, list_contribution: list[_Contribution], slot: str
    ) -> sparse.csr_matrix:
        """The contributions' K, C or M alone, a new matrix on A's map."""
        matrices = [
            contribution
            for contribution in list_contribution
            if contribution.slot in _MATRICES
        ]
        coef_k, coef_c, coef_m = (float(s == slot) for s in _MATRICES)
        return _sum(matrices, (coef_k, coef_c, coef_m), self.num_dofs, self.__get_map)

    def get_load(self, list_contribution: list[_Contribution]) -> _types.FloatArray:
        """The F contributions, summed: the load the terms declare."""
        pieces = [
            (contribution, contribution.get_scaled())
            for contribution in list_contribution
            if contribution.slot == "F"
        ]
        return self.__assemble_vector(pieces)

    def assemble_vector(
        self,
        list_contribution: list[_Contribution],
        load: _types.FloatArray,
        fields: tuple[_types.FloatArray | None, ...],
    ) -> _types.FloatArray:
        """`load − Σ coef·R − Σ coef·X_e·field` over the contributions, X_e of the terms declaring no R; a None field is skipped."""
        return load + self.__assemble_vector(
            self.__compute_element_vectors(list_contribution, fields, True)
        )

    def get_product(
        self,
        list_contribution: list[_Contribution],
        fields: tuple[_types.FloatArray | None, ...],
    ) -> _types.FloatArray:
        """`Σ coef·X_e·field` over the contributions' K, C and M, each slot on its field; a None field is skipped."""
        return self.__assemble_vector(
            self.__compute_element_vectors(list_contribution, fields, False)
        )

    def __compute_element_vectors(
        self,
        list_contribution: list[_Contribution],
        fields: tuple[_types.FloatArray | None, ...],
        for_b: bool,
    ) -> list[tuple[_Contribution, np.ndarray]]:
        """Element vectors of `coef·X_e·field`, or of b's `−coef·R` and `−coef·X_e·field` over the linear terms."""
        # contributions sharing one array (a term and its scaled copies) take one matmul on their summed fields
        shared: dict[tuple, list] = {}
        pieces = []
        for contribution in list_contribution:
            if contribution.slot == "R":
                if for_b:
                    pieces.append((contribution, contribution.get_scaled()))
            elif contribution.slot in _MATRICES and not (
                for_b and contribution.has_residual
            ):
                field = fields[_MATRICES.index(contribution.slot)]
                if field is None:
                    continue
                coef = -contribution.coef if for_b else contribution.coef
                key = (id(contribution.array), contribution.block, contribution.group)
                if key in shared:
                    shared[key][1] += coef * field
                else:
                    shared[key] = [contribution, coef * field]
        for contribution, field in shared.values():
            x_e = field[self.get_dofs(contribution.block[1], contribution.group)]
            pieces.append(
                (contribution, np.matmul(contribution.array, x_e[..., None])[..., 0])
            )
        return pieces

    def get_dofs(
        self, problem_type: ProblemType, group: "_GroupElem"
    ) -> _types.IntArray:
        """`problem_type`'s dofs on each element of `group`, in the problem's vector; kept."""
        dofs_e = self.__dict_dofs_e.get((problem_type, group))
        if dofs_e is None:
            dofs_e = self.dof_layout.get_dofs(problem_type, group)
            dofs_e.flags.writeable = False
            self.__dict_dofs_e[problem_type, group] = dofs_e
        return dofs_e

    def __assemble_vector(
        self, pieces: list[tuple[_Contribution, np.ndarray]]
    ) -> _types.FloatArray:
        """Element vectors summed into a vector of `num_dofs`, each into its contribution's rows."""
        if not pieces:
            return np.zeros(self.num_dofs)
        rows = np.concatenate(
            [
                self.get_dofs(contribution.block[0], contribution.group).ravel()
                for contribution, _ in pieces
            ]
        )
        data = np.concatenate([vector.ravel() for _, vector in pieces])
        if np.iscomplexobj(data):
            raise TypeError("Complex systems are not supported.")
        return np.bincount(rows, weights=data, minlength=self.num_dofs)


def _get_sizes(list_contribution: list[_Contribution]) -> dict:
    """`{block: {group: entries}}` of every block `list_contribution` fills, the order of its map."""
    sizes: dict = {}
    for contribution in list_contribution:
        sizes.setdefault(contribution.block, {}).setdefault(
            contribution.group, contribution.array.size
        )
    return sizes


def _sum(
    list_contribution: list[_Contribution],
    coefs: tuple[float, float, float],
    num_dofs: int,
    get_map: Callable[[tuple], tuple[np.ndarray, np.ndarray, np.ndarray, int]],
) -> sparse.csr_matrix:
    """`Σ coef_slot·coef·X_e` over `list_contribution`'s K, C, M on their union map: a zero-coef slot in the pattern, not in the values."""
    sizes = _get_sizes(list_contribution)
    # each (block, group)'s element entries, end to end in the map's order
    spans = {}
    size = 0
    for block, groups in sizes.items():
        for group, n in groups.items():
            spans[block, group] = size
            size += n
    active = [c for c in list_contribution if coefs[_MATRICES.index(c.slot)] != 0]
    if any(np.iscomplexobj(c.array) for c in active):
        raise TypeError("Complex systems are not supported.")
    # an MPI rank may own no element of any contributing group
    if size == 0:
        A = sparse.csr_matrix((num_dofs, num_dofs))
    else:
        contributing = tuple((block, tuple(groups)) for block, groups in sizes.items())
        inv, indices, indptr, nnz = get_map(contributing)
        assert size == inv.size, "A's map does not match its contributions."
        # each contribution scatters on its span of the map, scaled after the sum
        data = np.zeros(nnz)
        for contribution in active:
            weight = coefs[_MATRICES.index(contribution.slot)] * contribution.coef
            start = spans[contribution.block, contribution.group]
            values = np.ascontiguousarray(contribution.array, dtype=float).ravel()
            piece = np.zeros(nnz)
            # coo_matvec as a scatter-add on int32 slots (bincount widens them)
            _sparsetools.coo_matvec(
                values.size,
                inv[start : start + values.size],
                np.zeros(values.size, np.int32),
                values,
                np.ones(1),
                piece,
            )
            data += piece if weight == 1.0 else weight * piece
        A = sparse.csr_matrix((data, indices, indptr), shape=(num_dofs, num_dofs))
    # canonical by construction: no sort before the backends
    A.has_canonical_format = True
    return A
