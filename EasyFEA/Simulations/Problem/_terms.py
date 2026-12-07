# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

r"""Declarative description of a simulation's local matrix system: a list of :class:`Term`, integrated into a flat list of :class:`_Contribution` by :func:`Integrate_terms`."""

import copy
import functools
import inspect
from dataclasses import dataclass
from enum import Enum
from numbers import Number
from typing import Any, Callable, Iterator, TYPE_CHECKING

import numpy as np

from ...utilities._cache import cached_computed_values

if TYPE_CHECKING:
    from typing import Concatenate

    from ...fem import _GroupElem
    from .._simu import _Simu
    from ._problem_type import ProblemType

    # what a checker enforces: the first positional argument is the element group, the rest are the term's kwargs
    _Operator = Callable[Concatenate[_GroupElem, ...], Any]
else:
    # Concatenate reached typing in 3.10
    _Operator = Callable[..., Any]

_Block = tuple["ProblemType", "ProblemType"]
"""``(rows, cols)``: the problem type a contribution tests, and the one it is differentiated by."""

_SLOTS = "KCMFR"
"""Slot letters: ``K``/``C``/``M`` matrices, ``F`` an external load, ``R`` an internal force (the residual of ``A·Δu = -R(u)``) reaching ``F`` negated."""

_MATRICES = "KCM"
"""Slots taking an ``(Ne, n, n)`` matrix, in the ``K, C, M`` order callers unpack; ``F``/``R`` take an ``(Ne, n)`` vector."""

_SCALARS = (type(None), str, Number, np.generic, Enum)
"""Types a ``constant=True`` argument may hold, alone or in a tuple: compared by value, never by address."""


@dataclass(frozen=True, slots=True, eq=False)
class _Contribution:
    """One unsummed array a term evaluated to, for one slot on one group."""

    slot: str
    """one of ``KCMFR``"""
    block: _Block
    """``(rows, cols)``; a vector's cols are its rows"""
    group: "_GroupElem"
    array: np.ndarray
    """the operator's own, a cached one by reference: never written into"""
    coef: float
    """thickness·scale, applied by the reader"""
    hasResidual: bool
    """its term also returns an ``R``, so ``b`` reads that residual, not ``X_e·field``"""

    def Scaled(self) -> np.ndarray:
        """``coef·array``, negated for an ``R``: an internal force opposes the load. Always a new array."""
        return (-self.coef if self.slot == "R" else self.coef) * self.array


def _Fn_name(fn: Callable) -> str:
    """`fn`'s name for an error message, its repr when it has none (a callable object)."""
    return getattr(fn, "__name__", repr(fn))


def _Check_comparable(fn: Callable, name: str, value: Any) -> None:
    """Refuses a ``constant=True`` argument other than an array, a scalar or a tuple of scalars."""
    if isinstance(value, np.ndarray):
        isData = value.dtype != object
    else:
        items = value if isinstance(value, tuple) else (value,)
        isData = all(isinstance(item, _SCALARS) for item in items)
    if not isData:
        raise TypeError(
            f"{_Fn_name(fn)}: argument {name!r} ({type(value).__name__}) cannot be "
            "constant=True: only arrays, scalars and tuples of scalars are compared. "
            "Pass the values the operator reads instead."
        )


def _Same(a: Any, b: Any) -> bool:
    """Whether a ``constant=True`` argument is unchanged since the contribution was built: same type, same values, NaN equal to NaN."""
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and np.array_equal(
            a, b, equal_nan=a.dtype.kind in "fc"
        )
    if isinstance(a, tuple):
        return len(a) == len(b) and all(_Same(x, y) for x, y in zip(a, b))
    return bool(a == b) or (a != a and b != b)


class Term:
    r"""One operator, declared: where its arrays go, what it integrates over, what it is called with.

    Evaluating a term on one element group yields one **contribution** per slot — the arrays :func:`Integrate_terms` lists, the local form of :math:`\Krm \, \mathrm{u} + \Crm \, \vrm + \Mrm \, \arm = \Frm`.

    ``slots`` names where the returned arrays go — one letter of ``KCMFR`` per array, in order, so an operator returning two arrays takes exactly two letters. Slots *route* arrays; they never copy one into several, so ``"KC"`` on an operator returning a single matrix is an error, not a request to damp with the stiffness::

        Term("K", bilinear.linearized_elasticity, C=material.C)
        Term("KR", self.__Stress)                # R is an *internal* force: F -= R

    ``fn`` is called as ``fn(groupElem, **kwargs)``, so any operator whose first positional argument is a ``_GroupElem`` can be named directly. Anything needing per-group work — a hyperelastic state, a contact projection — is a named method of the simulation with the same shape.

    ``problemTypes`` places each array in a block of a system over several problem types, one entry per slot: a ``(rows, cols)`` pair for a matrix, the rows alone for a vector, None for the integrated problem's own diagonal (the default)::

        Term("KRKKR", self.__MixedIncompressibility, problemTypes=((u, u), u, (u, p), (p, u), p))

    A term spanning several problem types is handed one group per problem type, in the order its blocks name them.

    The operator gets exactly the kwargs given here, plus ``elements`` when ``tag`` is set: the iterate it reads is passed explicitly, e.g. ``Term("KR", self.__Stress, u=u)`` with ``u`` the node values from :py:meth:`_Simu.Get_u_v_a`.
    """

    def __init__(
        self,
        slots: str,
        fn: _Operator,
        /,
        *,
        dim: int | None = None,
        tag: str | None = None,
        groupElem: "_GroupElem | None" = None,
        constant: bool = False,
        problemTypes: tuple["_Block | ProblemType | None", ...] | None = None,
        **kwargs,
    ):
        """Declares one term.

        Parameters
        ----------
        slots : str
            Where ``fn``'s returned arrays go, one letter of ``KCMFR`` per returned array — see :py:data:`_SLOTS`.
        fn : Callable
            The operator, called as ``fn(groupElem, **kwargs)``, so its first positional parameter must be a :py:class:`~EasyFEA.fem._GroupElem`.
        dim : int, optional
            Dimension of the element groups this term integrates over, `groupElem`'s or ``mesh.dim`` by default.
        tag : str, optional
            Restricts the term to a tagged element subset; groups without the tag are skipped.
        groupElem : _GroupElem, optional
            Restricts the term to this element group of the simulation's mesh, so a mixed mesh can carry one model per group.
        constant : bool, optional
            Declares the contribution independent of the solution, so it is built once and reused across Newton iterations and time steps while its arguments are unchanged. `fn` must then read nothing but its arguments, so it cannot be a bound method, and `kwargs` must be arrays, scalars or tuples of scalars. Defaults to False.
        problemTypes : tuple, optional
            Block of each returned array, one entry per slot: ``(rows, cols)`` for a matrix, ``rows`` for a vector, None for the integrated problem's diagonal. Defaults to the diagonal for every slot.
        **kwargs
            Passed on to ``fn`` as given; ``elements`` is added when `tag` is set.
        """

        self.__Set_slots(slots, problemTypes)

        if tag is not None and "elements" not in inspect.signature(fn).parameters:
            raise ValueError(
                f"{_Fn_name(fn)} takes no `elements` argument, so tag={tag!r} would be "
                "silently ignored on the elements it selects."
            )

        if groupElem is not None and dim not in (None, groupElem.dim):
            raise ValueError(
                f"dim={dim} contradicts groupElem={groupElem.elem_type}, of dimension {groupElem.dim}."
            )

        if constant:
            if inspect.ismethod(fn):
                raise TypeError(
                    f"{fn.__name__} is a bound method: it can read state no argument carries, "
                    "so constant=True could not see it change. Pass what it reads as arguments "
                    "of a plain function, or drop constant=True."
                )
            if (
                isinstance(fn, functools.partial)
                or "<locals>" in getattr(fn, "__qualname__", "")
                or getattr(fn, "__name__", "") == "<lambda>"
            ):
                raise TypeError(
                    f"{_Fn_name(fn)} is a lambda, a nested function or a partial: a new object "
                    "at each Get_terms, it would key a new cache entry every assembly, and what "
                    "it captures no argument carries. Pass that as arguments of a module-level "
                    "function, or drop constant=True."
                )
            try:
                hash(fn)
            except TypeError:
                raise TypeError(
                    f"{_Fn_name(fn)} is not hashable, so constant=True cannot key its cache "
                    "entry. Give its class a __hash__, or drop constant=True."
                ) from None
            for n, v in kwargs.items():
                _Check_comparable(fn, n, v)

        self.__fn = fn
        self.__kwargs: dict[str, Any] = kwargs
        self.__scale: float = 1.0
        self.__dim = groupElem.dim if dim is None and groupElem is not None else dim
        self.__tag = tag
        self.__groupElem = groupElem
        self.__constant = constant
        # set once: a Scaled copy, re-slotted or not, keeps it and so shares the cache entry
        self.__declaration = (
            fn,
            self.__slots,
            self.__dim,
            tag,
            groupElem,
            self.__problemTypes,
            tuple(sorted(kwargs)),
        )

    def __Set_slots(
        self, slots: str, problemTypes: tuple["_Block | ProblemType | None", ...] | None
    ) -> None:
        """Validates and sets the slots and their blocks; a None block stays the integrated problem's diagonal."""
        if not slots or not set(slots) <= set(_SLOTS):
            raise ValueError(
                f"slots must be one or more letters of '{_SLOTS}', got {slots!r}."
            )
        if problemTypes is None:
            problemTypes = (None,) * len(slots)
        if len(problemTypes) != len(slots):
            raise ValueError(
                f"problemTypes must give one per slot: {len(slots)} for {slots!r}, got "
                f"{len(problemTypes)}."
            )
        blocks: list[_Block | None] = []
        for slot, block in zip(slots, problemTypes):
            if block is not None:
                if not isinstance(block, tuple):
                    block = (block, block)
                if slot not in _MATRICES and block[0] != block[1]:
                    raise ValueError(
                        f"slot {slot!r} takes a vector: give it its rows' problem type, "
                        f"not the pair {block}."
                    )
            blocks.append(block)
        self.__slots = tuple(slots)
        self.__problemTypes = tuple(blocks)

    def __repr__(self) -> str:
        tag = "" if self.__tag is None else f", tag={self.__tag!r}"
        group = (
            ""
            if self.__groupElem is None
            else f", groupElem={self.__groupElem.elem_type}"
        )
        blocks = (
            ""
            if all(b is None for b in self.__problemTypes)
            else f", problemTypes={self.__problemTypes}"
        )
        return f"Term({''.join(self.__slots)!r}, {_Fn_name(self.__fn)}{tag}{group}{blocks})"

    @property
    def slots(self) -> tuple[str, ...]:
        """Where each array the operator returns belongs, one letter of ``KCMFR`` each. Read-only: the integration routes on it."""
        return self.__slots

    @property
    def constant(self) -> bool:
        """Whether the contribution is built once and reused across Newton iterations and time steps."""
        return self.__constant

    @property
    def scale(self) -> float:
        """Multiplies every array the operator returns, set by :py:meth:`Scaled`."""
        return self.__scale

    def Scaled(self, coef: float, slots: str | None = None) -> "Term":
        """A copy of this term with its arrays multiplied by `coef`, routed to `slots` if given. Applied outside the cache, so a constant term and its scaled copies integrate once."""
        term = copy.copy(self)
        term.__kwargs = dict(self.__kwargs)
        term.__scale = self.__scale * coef
        if slots:
            term.__Set_slots(slots, self.__problemTypes)
        return term

    # ----------------------------------------------
    # Reuse across the per-assembly rebuild of the list
    # ----------------------------------------------

    def _Cached(
        self,
        simu: "_Simu",
        groupElem: "_GroupElem",
        spaceGroups: list["_GroupElem"],
    ) -> Any:
        """Unscaled arrays of a ``constant=True`` term on one group, kept in `simu`'s cached computed values (so a mesh change drops them) and reused by any term declared the same, its Scaled copies included, while its argument values are unchanged; `spaceGroups` tell apart the problem types a None block resolves to."""
        kwargs = self.__kwargs
        key = (self.__declaration, groupElem, tuple(spaceGroups))
        cache = cached_computed_values(simu)
        saved, arrays = cache.get(key, (None, None))
        if saved is None or not all(_Same(saved[n], v) for n, v in kwargs.items()):
            saved = copy.deepcopy(kwargs)
            arrays = self._Evaluate(groupElem, spaceGroups)
            cache[key] = (saved, arrays)
        return arrays

    # ----------------------------------------------
    # Evaluation
    # ----------------------------------------------

    def _Get_problemTypes_groups(
        self, simu: "_Simu", problemTypes: tuple["ProblemType", ...]
    ) -> list[tuple["_GroupElem", ...]]:
        """Each mesh group this term integrates over (its group, its tag), followed by the group of each of `problemTypes` on its elements."""
        list_groupElem = simu.mesh.get_list_group_elem(self.__dim)
        if self.__groupElem is not None and not any(
            groupElem is self.__groupElem for groupElem in list_groupElem
        ):
            raise ValueError(
                f"{self!r}: its {self.__groupElem.elem_type} group is not a group of the "
                f"simulation's mesh in dimension {self.__dim}, e.g. a group of another mesh "
                "or of a mesh replaced since."
            )
        # matched by position: a space has no lookup from a mesh group to its own
        lists = [
            simu._Get_FunctionSpace(problemType).get_list_group_elem(self.__dim)
            for problemType in problemTypes
        ]
        return [
            (groupElem, *spaceGroups)
            for groupElem, *spaceGroups in zip(list_groupElem, *lists)
            if (self.__groupElem is None or groupElem is self.__groupElem)
            and (self.__tag is None or self.__tag in groupElem.element_tags)
        ]

    def _Get_problemType_blocks(self, problemType: "ProblemType") -> tuple[_Block, ...]:
        """``(rows, cols)`` of each slot in `problemType`'s contributions, a vector's cols being its rows."""
        return tuple(
            (problemType, problemType) if block is None else block
            for block in self.__problemTypes
        )

    def _Evaluate(
        self,
        groupElem: "_GroupElem",
        spaceGroups: list["_GroupElem"],
    ) -> Any:
        """Calls the operator on `spaceGroups`, the group of each problem type on `groupElem`'s elements, with its kwargs and, when tagged, ``elements``."""
        kwargs = self.__kwargs
        if self.__tag is not None:
            kwargs = {**kwargs, "elements": groupElem.get_elements_tag(self.__tag)}
        return self.__fn(*spaceGroups, **kwargs)


def Integrate_terms(
    simu: "_Simu",
    terms: list[Term],
    problemType: "ProblemType | None" = None,
) -> list[_Contribution]:
    r"""Every contribution of `terms`, unsummed, in term then group then slot order; filter it by slot, block or group.

    Each carries :py:attr:`_Simu.thickness` times the term's scale as its ``coef``, so operators stay free of simulation-level geometry; a vector's block is ``(rows, rows)``.
    """

    if problemType is None:
        problemType = simu.problemType

    thickness = simu.thickness
    out: list[_Contribution] = []

    for term in terms:
        blocks = term._Get_problemType_blocks(problemType)
        problemTypes = tuple(
            dict.fromkeys(
                blockProblemType for block in blocks for blockProblemType in block
            )
        )
        coef = thickness * term.scale
        hasResidual = "R" in term.slots

        # operators see each problem type's own group: P2 u on TETRA4 integrates on TETRA10
        for groupElem, *spaceGroups in term._Get_problemTypes_groups(
            simu, problemTypes
        ):
            if term.constant:
                arrays = term._Cached(simu, groupElem, spaceGroups)
            else:
                arrays = term._Evaluate(groupElem, spaceGroups)
            if not isinstance(arrays, tuple):
                arrays = (arrays,)
            if len(arrays) != len(term.slots):
                raise ValueError(
                    f"{term!r} declares {len(term.slots)} slot(s) but the operator returned "
                    f"{len(arrays)} array(s). One slot per returned array — slots route "
                    "arrays, they do not copy one into several."
                )

            for slot, block, array in zip(term.slots, blocks, arrays):
                if array is None:
                    continue
                _Check_shape(term, slot, block, array, groupElem, simu)
                out.append(
                    _Contribution(slot, block, groupElem, array, coef, hasResidual)
                )

    return out


def _Slot_blocks(
    terms: dict["ProblemType", list[Term]],
) -> Iterator[tuple[Term, str, "ProblemType", "ProblemType"]]:
    """`(term, slot, rows, cols)` of each array the terms declare, a vector's `cols` its rows."""
    for problemType, problemTypeTerms in terms.items():
        for term in problemTypeTerms:
            for slot, (rows, cols) in zip(
                term.slots, term._Get_problemType_blocks(problemType)
            ):
                yield term, slot, rows, cols


def _Check_shape(
    term: Term,
    slot: str,
    block: _Block,
    contribution: Any,
    groupElem: "_GroupElem",
    simu: "_Simu",
) -> None:
    """Rejects a contribution not shaped by its block's spaces on `groupElem`: ``(Ne, n_rows, n_cols)`` for a matrix, ``(Ne, n_rows)`` for a vector."""
    isMatrix = slot in _MATRICES
    if np.ndim(contribution) != (3 if isMatrix else 2):
        raise ValueError(
            f"{term!r} sent a {np.ndim(contribution)}-D {np.shape(contribution)} array to "
            f"slot {slot!r}, which takes a {'matrix' if isMatrix else 'vector'}. Slot "
            "letters are positional — one per returned array, in the order the operator "
            "returns them."
        )
    shape = (
        groupElem.num_elements,
        *(
            simu._Get_FunctionSpace(problemType).get_connect(groupElem).shape[1]
            * simu.Get_dof_n(problemType)
            for problemType in (block if isMatrix else block[:1])
        ),
    )
    if np.shape(contribution) == shape:
        return
    raise ValueError(
        f"{term!r} sent a {np.shape(contribution)} array to slot {slot!r} of block "
        f"{block}, which takes {shape}: rows from {block[0]}'s space, columns from "
        f"{block[1]}'s."
    )
