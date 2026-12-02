# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Iteration store: a simulation's saved iterations, a list of :data:`Entry`, each the local `SimuState.Saved` of a rank's mesh."""

import copy
import os
import pickle
from typing import Any, Callable, NamedTuple

from ..FEM import ElemType
from ..Utilities import Folder
from ..Utilities._mpi import MPI_RANK, Allgather, Bcast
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


def Get_rankStates(entries: list[Entry], index: int, folder: str) -> list[SimuState]:
    """Every rank's state saved at `index` over the ranks, read serially."""
    entry = _Entry_at(entries, index)
    if not isinstance(entry.file, str) or entry.ranks is None:
        raise ValueError(
            f"Iteration {index} holds this rank's state only: gather the simulation."
        )
    return [
        _Load(path)
        for path in Rank_paths(
            entries, index, folder, Folder.Join("Results", entry.file)
        )
    ]


def Rank_paths(entries: list[Entry], index: int, folder: str, path: str) -> list[str]:
    """``Rank{r}/path`` of every rank the iteration at `index` was saved over, each in the folder it was written in, else in `folder` for a moved run."""
    entry = _Entry_at(entries, index)
    assert entry.ranks is not None
    paths = []
    for r in range(entry.ranks):
        written = Folder.Join(_Rank_dir(entry.folder, r), path)
        paths.append(
            written
            if Folder.Exists(written)
            else Folder.Join(_Rank_dir(folder, r), path)
        )
    return paths


def Memory(entries: list[Entry]) -> list[int]:
    """The indices of the iterations kept in memory over the ranks."""
    return [
        index
        for index, entry in enumerate(map(_Entry, entries))
        if isinstance(entry.file, SimuState) and entry.ranks is not None
    ]


def Get_memory(entries: list[Entry], index: int) -> SimuState:
    """The rank's state kept in memory at `index`."""
    file = _Entry_at(entries, index).file
    assert isinstance(file, SimuState), f"Iteration {index} is not in memory."
    return file


def Set_whole(entries: list[Entry], index: int, saved: SimuState) -> None:
    """Keeps `saved`, a state on the whole mesh, in memory as the iteration at `index`."""
    entry = _Entry_at(entries, index)
    entries[index] = Entry("", saved, None, entry.scalars)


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
    for name, values in saved.dict_solvedExternals.items():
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
