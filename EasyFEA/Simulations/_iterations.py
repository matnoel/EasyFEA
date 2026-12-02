# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Iteration store: a simulation's saved iterations, a list of :data:`Entry`, each the local `SimuState.Saved` of a rank's mesh."""

import copy
import os
import pickle
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import numpy as np

from ..FEM import ElemType, _GroupElem
from ..FEM._function_space import _FunctionSpace
from ..Utilities import Folder, _types
from ..Utilities._mpi import MPI_RANK, Allgather, Bcast, Owned
from ._state import SimuState
from .Problem._problem_type import ProblemType


class Entry(NamedTuple):
    """A saved iteration: its state on the rank's mesh, in memory or written to a results file, and its scalars."""

    folder: str
    """The simulation folder the results file was written in, ``""`` in memory."""
    file: "str | SimuState"
    """The results file in ``folder/Results/`` (``folder/Rank{r}/Results/`` when saved over the ranks), or the saved state itself in memory."""
    ranks: int | None
    """The ranks the iteration was saved over, each its own state; None when saved whole."""
    scalars: dict[str, Any] | None
    """The iteration's scalars, held by rank 0's entries only."""


class Sizes(NamedTuple):
    """The rows a saved state holds on a mesh."""

    dofs: dict[ProblemType, int]
    """The dof values of each problem type."""
    elements: dict[ElemType, int]
    """The internal variables of each group."""
    nodes: int
    """The external variables."""


class DofRows(NamedTuple):
    """A dof field's owned rows on a rank."""

    rows: _types.IntArray
    """The owned rows of its nodes."""
    dof_n: int
    space: _FunctionSpace
    nodes: _types.IntArray
    """The owned nodes, in the space's node ids."""


@dataclass(frozen=True)
class Layout:
    """The rows of a rank's mesh it owns, those placed when a state is assembled whole; every row of a mesh held whole."""

    rank: int
    comm: Any
    dofs: dict[ProblemType, DofRows]
    nodes: _types.IntArray
    """The owned mesh nodes, the rows of the external variables."""
    nodeSpace: _FunctionSpace
    """The space of the mesh nodes."""
    groups: dict[ElemType, tuple[_GroupElem, ElemType]]
    """By the key of the internal variables: their group and the type of its mesh group, its key in a rank's mesh file."""
    meshGroups: dict[ElemType, _GroupElem]
    """The main-dimension mesh groups, whose elements hold the dof nodes."""


class Anchors(NamedTuple):
    """An element holding each of some nodes of a space, by which they are found on another mesh of the same elements whatever its node numbering."""

    elemTypes: tuple[ElemType, ...]
    groups: _types.IntArray
    """The position of each node's mesh group in `elemTypes`."""
    elements: _types.IntArray
    """The global id of its element."""
    columns: _types.IntArray
    """Its column in the element's connect."""


class Rows(NamedTuple):
    """Rows of a saved state: dof-node rows by problem type, mesh nodes, elements by group."""

    dofs: dict[ProblemType, Any]
    nodes: Any
    elements: dict[ElemType, Any]


class Share(NamedTuple):
    """The rows a rank owns of its state and where they go in the whole mesh: a dof node by an element holding it, a mesh node and an element by global id."""

    owned: Rows
    """The owned rows in the rank's arrays."""
    dofs: dict[ProblemType, Anchors]
    nodes: _types.IntArray
    elements: dict[ElemType, _types.IntArray]


class Placing(NamedTuple):
    """A rank's owned rows of its state and the rows of the whole mesh they go to, in the same order."""

    owned: Rows
    whole: Rows


class Pieces(NamedTuple):
    """The whole mesh of a run saved over the ranks, and where each rank's rows go in it: how an iteration saved over the ranks reads whole."""

    whole: Layout
    placings: list[Placing]


def Share_of(layout: Layout) -> Share:
    """The rows `layout` owns and where they go in the whole mesh."""
    groups = layout.meshGroups
    anchors: dict[int, Anchors] = {}
    for d in layout.dofs.values():
        if id(d.space) not in anchors:
            anchors[id(d.space)] = _Anchors(d.space, groups, d.nodes)
    owned = {
        elemType: Owned(group._elementOwners, group.rank)
        for elemType, (group, _) in layout.groups.items()
    }
    return Share(
        Rows(
            {problemType: d.rows for problemType, d in layout.dofs.items()},
            layout.nodes,
            owned,
        ),
        {problemType: anchors[id(d.space)] for problemType, d in layout.dofs.items()},
        layout.nodeSpace.globalNodes[layout.nodes],
        {
            elemType: layout.groups[elemType][0]._globalElements[rows]
            for elemType, rows in owned.items()
        },
    )


def Placing_in(share: Share, whole: Layout) -> Placing:
    """Where the rows of `share` go in `whole`, a whole mesh."""
    return Placing(
        share.owned,
        Rows(
            {
                problemType: whole.dofs[problemType].space.Get_dofs(
                    _Anchored(anchors, whole.dofs[problemType].space, whole.meshGroups),
                    1,
                )
                for problemType, anchors in share.dofs.items()
            },
            share.nodes,
            share.elements,
        ),
    )


def Placed(parts: list[tuple[str, Placing, SimuState]], whole: Layout) -> SimuState:
    """The state on `whole`, a whole mesh, from every rank's owned rows of its own, each labelled for the error raised when its rows are not the rank's: dof values, internal, external and next external variables."""

    def place(kind: str, size: int, values: list) -> Any:
        placed = None
        for label, ids, values_r in values:
            if placed is None:
                placed = _Zeros(values_r, size)
            _Check_rows(label, kind, values_r.shape[0], ids.size)
            placed[ids] = values_r
        return placed

    first = parts[0][2]
    dict_dofsValues = {
        role: {
            problemType: place(
                f"{role} of {problemType}",
                whole.dofs[problemType].space.Nn,
                [
                    (
                        label,
                        placing.whole.dofs[problemType],
                        state.dict_dofsValues[role][problemType].reshape(
                            -1, whole.dofs[problemType].dof_n
                        )[placing.owned.dofs[problemType]],
                    )
                    for label, placing, state in parts
                ],
            ).ravel()
            for problemType in fields
        }
        for role, fields in first.dict_dofsValues.items()
    }

    def nodal(attribute: str) -> dict[str, Any]:
        return {
            name: place(
                f"external variable {name}",
                whole.nodeSpace.Nn,
                [
                    (
                        label,
                        placing.whole.nodes,
                        getattr(state, attribute)[name][placing.owned.nodes],
                    )
                    for label, placing, state in parts
                ],
            )
            for name in getattr(first, attribute)
        }

    dict_internals = {
        elemType: {
            name: place(
                f"internal variable {elemType.value}/{name}",
                whole.groups[elemType][0].Ne,
                [
                    (
                        label,
                        placing.whole.elements[elemType],
                        state.dict_internals[elemType][name][
                            placing.owned.elements[elemType]
                        ],
                    )
                    for label, placing, state in parts
                ],
            )
            for name in fields
        }
        for elemType, fields in first.dict_internals.items()
    }
    return SimuState(
        dict_dofsValues,
        dict_internals=dict_internals,
        dict_externals=nodal("dict_externals"),
        dict_nextExternals=nodal("dict_nextExternals"),
    )


def _Zeros(like: np.ndarray, size: int) -> np.ndarray:
    """`size` rows of zeros like those of `like`, of its type: `np.zeros_like` unwraps a FeArray whose (Ne, nPg) changes."""
    return np.zeros((size, *like.shape[1:]), like.dtype).view(type(like))


def _Anchors(
    space: _FunctionSpace, groups: dict[ElemType, _GroupElem], nodes: _types.IntArray
) -> Anchors:
    group, element, column = (np.full(space.Ncoords, -1) for _ in range(3))
    for g, groupElem in enumerate(groups.values()):
        connect = space.Get_connect(groupElem)
        group[connect] = g
        element[connect] = groupElem._globalElements[:, None]
        column[connect] = np.arange(connect.shape[1])
    assert (group[nodes] >= 0).all(), "A dof node lies on no main-dimension element."
    return Anchors(tuple(groups), group[nodes], element[nodes], column[nodes])


def _Anchored(
    anchors: Anchors, space: _FunctionSpace, groups: dict[ElemType, _GroupElem]
) -> _types.IntArray:
    """The node ids of `space` on the whole mesh of `groups` that `anchors` point at."""
    nodes = np.empty(anchors.groups.size, dtype=int)
    for g, elemType in enumerate(anchors.elemTypes):
        isIn = anchors.groups == g
        connect = space.Get_connect(groups[elemType])
        nodes[isIn] = connect[anchors.elements[isIn], anchors.columns[isIn]]
    return nodes


def Append(
    entries: list[Entry],
    saved: SimuState,
    scalars: dict[str, Any],
    folder: str,
    comm,
) -> None:
    """Stores `saved` in memory if `folder` is empty, else in a pickle there, `scalars` kept in rank 0's entry; over the ranks of `comm`, each rank's own in ``Rank{r}/``, collective."""
    scalars = copy.deepcopy(scalars)
    if folder == "":
        entries.append(_Entry_of(folder, saved, comm, scalars))
        return
    file = f"results{len(entries)}.pickle"
    _Write(saved, folder, file, comm)
    entries.append(_Entry_of(folder, file, comm, scalars))


def Write_memory(entries: list[Entry], folder: str, comm) -> None:
    """Writes the iterations kept in memory to `folder` as `Append` would have; collective on `comm`."""
    for index in range(len(entries)):
        entry = _Entry_at(entries, index)
        if not isinstance(entry.file, SimuState):
            continue
        file = f"results{index}.pickle"
        _Write(entry.file, folder, file, comm)
        entries[index] = entry._replace(folder=folder, file=file)


def Ranks(entries: list[Entry], index: int) -> int | None:
    """The ranks the iteration at `index` was saved over, None when saved whole."""
    return _Entry_at(entries, index).ranks


def Get_local(
    entries: list[Entry], index: int, folder: str, comm, sizes: Sizes
) -> SimuState:
    """A copy of the state saved at `index` on the rank's mesh, of `sizes`, from memory or its own file: from the folder it was written in, else from `folder` for a moved run. Over the ranks of `comm`, every rank raises if one failed."""
    entry = _Entry_at(entries, index)
    size = None if comm is None else comm.Get_size()
    if entry.ranks != size:
        raise ValueError(
            f"Iteration {index} was saved over {entry.ranks or 1} rank(s) and reads on as many or serially, here {size or 1}."
        )

    def read() -> SimuState:
        if isinstance(entry.file, SimuState):
            where, saved = f"Iteration {index}", copy.deepcopy(entry.file)
        else:
            where = _Own_path(entry.folder, entry.file, comm)
            if not Folder.Exists(where):
                where = _Own_path(folder, entry.file, comm)
            saved = _Load(where)
        _Check_sizes(where, saved, sizes)
        return saved

    return read() if comm is None else _Collectively(comm, read)


def Get_whole(
    entries: list[Entry], index: int, folder: str, pieces: Pieces | None
) -> SimuState:
    """The state saved at `index` over the ranks, placed whole from `pieces`."""
    entry = _Entry_at(entries, index)
    if pieces is None or len(pieces.placings) != entry.ranks:
        raise ValueError(
            f"Iteration {index} was saved over {entry.ranks} ranks, whose meshes this simulation lacks: gather or load it again."
        )
    assert isinstance(entry.file, str), (
        f"Iteration {index} holds a rank's state in memory."
    )
    own = Folder.Join(_Rank_dir(entry.folder, 0), "Results", entry.file)
    written = entry.folder if Folder.Exists(own) else folder
    return _Read_pieces(written, entry.file, pieces)


def Place_memory(
    entries: list[Entry],
    states: list[dict[int, SimuState]],
    pieces_of: Callable[[int], Pieces],
) -> None:
    """Rank 0's entries kept in memory, each set whole from every rank's state."""
    for index in states[0]:
        entry = _Entry_at(entries, index)
        assert entry.scalars is not None
        pieces = pieces_of(entry.scalars["indexMesh"])
        parts = [
            (f"rank {r}", placing, part[index])
            for r, (placing, part) in enumerate(zip(pieces.placings, states))
        ]
        entries[index] = Entry("", Placed(parts, pieces.whole), None, entry.scalars)


def Memory(entries: list[Entry]) -> dict[int, SimuState]:
    """The states kept in memory over the ranks, by index."""
    return {
        index: entry.file
        for index, entry in enumerate(map(_Entry, entries))
        if isinstance(entry.file, SimuState) and entry.ranks is not None
    }


def _Read_pieces(folder: str, file: str, pieces: Pieces) -> SimuState:
    """The state written to ``folder/Rank{r}/Results/file`` by every rank, placed whole."""
    parts = []
    for r, placing in enumerate(pieces.placings):
        path = Folder.Join(_Rank_dir(folder, r), "Results", file)
        parts.append((path, placing, _Load(path)))
    return Placed(parts, pieces.whole)


def Get_scalars(entries: list[Entry], index: int, comm) -> dict[str, Any]:
    """A copy of the scalars of the iteration at `index`, from memory: rank 0's on every rank of `comm`, collective; refused on another rank when `comm` is None."""
    scalars = Bcast(_Entry_at(entries, index).scalars, comm)
    if scalars is None:
        raise ValueError("A saved iteration's scalars are held by rank 0 only.")
    return copy.deepcopy(scalars)


def _Entry_of(
    folder: str, file: "str | SimuState", comm, scalars: dict[str, Any]
) -> Entry:
    if comm is None:
        return Entry(folder, file, None, scalars)
    isRoot = comm.Get_rank() == 0
    return Entry(folder, file, comm.Get_size(), scalars if isRoot else None)


def _Write(saved: SimuState, folder: str, file: str, comm) -> None:
    """Pickles `saved` to ``folder/Results/file``; over the ranks of `comm`, to ``folder/Rank{r}/Results/file``, then waits for every rank, raising on all if one failed."""
    if comm is None:
        _Dump(saved, _Results_path(folder, file, mkdir=True))
        return
    path = _Results_path(_Rank_dir(folder, comm.Get_rank()), file, mkdir=True)
    _Collectively(comm, _Dump, saved, path)


def _Own_path(folder: str, file: str, comm) -> str:
    """The results file of the rank, in ``Rank{r}/`` over the ranks of `comm`."""
    return _Results_path(
        folder if comm is None else _Rank_dir(folder, comm.Get_rank()), file
    )


def _Check_sizes(where: str, saved: SimuState, sizes: Sizes) -> None:
    """Raises unless `saved` holds the rows of `sizes`."""
    for role, fields in saved.dict_dofsValues.items():
        for problemType, values in fields.items():
            _Check_rows(
                where, f"{role} of {problemType}", values.size, sizes.dofs[problemType]
            )
    for elemType, fields in saved.dict_internals.items():
        for name, values in fields.items():
            _Check_rows(
                where,
                f"internal variable {elemType.value}/{name}",
                values.shape[0],
                sizes.elements[elemType],
            )
    for name, values in saved.dict_externals.items():
        _Check_rows(where, f"external variable {name}", values.shape[0], sizes.nodes)


def _Collectively(comm, function: Callable, *args) -> Any:
    """`function(*args)` on every rank of `comm`, each raising the first rank's error if one failed, never leaving the others waiting."""
    try:
        result, error = function(*args), None
    except (OSError, KeyError, ValueError, pickle.UnpicklingError) as e:
        result, error = None, f"Rank {comm.Get_rank()}: {type(e).__name__}: {e}"
    errors = [e for e in Allgather(error, comm) if e is not None]
    if errors:
        raise ValueError(errors[0])
    return result


def _Check_rows(path: str, kind: str, rows: int, owned: int) -> None:
    if rows != owned:
        raise ValueError(
            f"{path} holds {rows} rows of the {kind} where the rank has {owned}: saved over another partition."
        )


def _Entry_at(entries: list[Entry], index: int) -> Entry:
    index = int(index)
    Niter = len(entries)
    if index < 0:
        index += Niter
    assert 0 <= index < Niter, f"`iter` must be in [0, {Niter})"
    return _Entry(entries[index])


def _Entry(entry: "Entry | tuple") -> Entry:
    """`entry`, or an older run's ``(scalars, folder, file)``."""
    if isinstance(entry, Entry):
        return entry
    scalars, folder, file = entry
    return Entry(folder, file, None, scalars)


def _Results_path(folder: str, file: str, mkdir: bool = False) -> str:
    return Folder.Join(folder, "Results", file, mkdir=mkdir)


def _Rank_dir(folder: str, rank: int) -> str:
    return Folder.Join(folder, f"Rank{rank}")


def _Dump(obj: Any, path: str) -> None:
    """Pickles `obj` to `path` through a temporary file replaced at once, so that a reader never sees a file half written."""
    tmp = f"{path}.tmp{MPI_RANK}"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def _Load(path: str) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)
