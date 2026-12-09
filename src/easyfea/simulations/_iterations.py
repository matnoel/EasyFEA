# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Iteration store: a simulation's saved iterations, a list of :data:`Entry`, each the local `_SimuState.saved` of a rank's mesh."""

import copy
import os
import pickle
from typing import Any, Callable, NamedTuple

from ..fem import ElemType
from ..utilities import paths
from ..utilities import mpi
from ._state import _SimuState
from .problem._problem_type import ProblemType


class Entry(NamedTuple):
    """A saved iteration: its state on the rank's mesh, in memory or written to a results file, and its scalars."""

    folder: str
    """The simulation folder the results file was written in, ``""`` in memory."""
    file: "str | _SimuState"
    """The results file in ``folder/Results/`` (``folder/Rank{r}/Results/`` when saved over the ranks), or the saved state itself in memory."""
    ranks: int | None
    """The ranks the iteration was saved over, each its own state; None when saved whole."""
    scalars: dict[str, Any] | None
    """The iteration's scalars, held by rank 0's entries only."""


class Sizes(NamedTuple):
    """The rows a saved state holds on a mesh."""

    dict_dofs_values_sizes: dict[ProblemType, int]
    """The number of dof values of each problem type."""
    dict_elements_sizes: dict[ElemType, int]
    """The number of elements of each group, the rows of its internal variables."""
    nodes: int
    """The external variables."""


def append(
    entries: list[Entry],
    saved: _SimuState,
    scalars: dict[str, Any],
    folder: str,
    comm,
) -> None:
    """Stores `saved` in memory if `folder` is empty, else in a pickle there, `scalars` kept in rank 0's entry; over the ranks of `comm`, each rank's own in ``Rank{r}/``, collective."""
    scalars = copy.deepcopy(scalars)
    if folder == "":
        entries.append(__get_entry_of(folder, saved, comm, scalars))
        return
    file = f"results{len(entries)}.pickle"
    __write(saved, folder, file, comm)
    entries.append(__get_entry_of(folder, file, comm, scalars))


def write_memory(entries: list[Entry], folder: str, comm) -> None:
    """Writes the iterations kept in memory to `folder` as `Append` would have; collective on `comm`."""
    for index in range(len(entries)):
        entry = __get_entry_at(entries, index)
        if not isinstance(entry.file, _SimuState):
            continue
        file = f"results{index}.pickle"
        __write(entry.file, folder, file, comm)
        entries[index] = entry._replace(folder=folder, file=file)


def get_ranks(entries: list[Entry], index: int) -> int | None:
    """The ranks the iteration at `index` was saved over, None when saved whole."""
    return __get_entry_at(entries, index).ranks


def get_local(
    entries: list[Entry], index: int, folder: str, comm, sizes: Sizes
) -> _SimuState:
    """A copy of the state saved at `index` on the rank's mesh, of `sizes`, from memory or its own file: from the folder it was written in, else from `folder` for a moved run. Over the ranks of `comm`, every rank raises if one failed."""
    entry = __get_entry_at(entries, index)
    size = None if comm is None else comm.Get_size()
    if entry.ranks != size:
        raise ValueError(
            f"Iteration {index} was saved over {entry.ranks or 1} rank(s) and reads on as many or serially, here {size or 1}."
        )

    def read() -> _SimuState:
        if isinstance(entry.file, _SimuState):
            where, saved = f"Iteration {index}", copy.deepcopy(entry.file)
        else:
            where = __own_path(entry.folder, entry.file, comm)
            if not paths.exists(where):
                where = __own_path(folder, entry.file, comm)
            saved = __load(where)
        __check_sizes(where, saved, sizes)
        return saved

    return read() if comm is None else _run_on_all_ranks(comm, read)


def get_rank_states(entries: list[Entry], index: int, folder: str) -> list[_SimuState]:
    """Every rank's state saved at `index` over the ranks, read serially."""
    entry = __get_entry_at(entries, index)
    if not isinstance(entry.file, str) or entry.ranks is None:
        raise ValueError(
            f"Iteration {index} holds this rank's state only: gather the simulation."
        )
    return [
        __load(path)
        for path in get_rank_paths(
            entries, index, folder, paths.join("Results", entry.file)
        )
    ]


def get_rank_paths(
    entries: list[Entry], index: int, folder: str, path: str
) -> list[str]:
    """``Rank{r}/path`` of every rank the iteration at `index` was saved over, each in the folder it was written in, else in `folder` for a moved run."""
    entry = __get_entry_at(entries, index)
    assert entry.ranks is not None
    rank_paths = []
    for r in range(entry.ranks):
        written = paths.join(__get_rank_dir(entry.folder, r), path)
        rank_paths.append(
            written
            if paths.exists(written)
            else paths.join(__get_rank_dir(folder, r), path)
        )
    return rank_paths


def get_memory_indices(entries: list[Entry]) -> list[int]:
    """The indices of the iterations kept in memory over the ranks."""
    return [
        index
        for index, entry in enumerate(map(__get_entry, entries))
        if isinstance(entry.file, _SimuState) and entry.ranks is not None
    ]


def get_memory(entries: list[Entry], index: int) -> _SimuState:
    """The rank's state kept in memory at `index`."""
    file = __get_entry_at(entries, index).file
    assert isinstance(file, _SimuState), f"Iteration {index} is not in memory."
    return file


def set_whole(entries: list[Entry], index: int, saved: _SimuState) -> None:
    """Keeps `saved`, a state on the whole mesh, in memory as the iteration at `index`."""
    entry = __get_entry_at(entries, index)
    entries[index] = Entry("", saved, None, entry.scalars)


def get_scalars(entries: list[Entry], index: int, comm) -> dict[str, Any]:
    """A copy of the scalars of the iteration at `index`, from memory: rank 0's on every rank of `comm`, collective; refused on another rank when `comm` is None."""
    scalars = mpi.bcast(__get_entry_at(entries, index).scalars, comm)
    if scalars is None:
        raise ValueError("A saved iteration's scalars are held by rank 0 only.")
    return copy.deepcopy(scalars)


def __get_entry_of(
    folder: str, file: "str | _SimuState", comm, scalars: dict[str, Any]
) -> Entry:
    if comm is None:
        return Entry(folder, file, None, scalars)
    is_root = comm.Get_rank() == 0
    return Entry(folder, file, comm.Get_size(), scalars if is_root else None)


def __write(saved: _SimuState, folder: str, file: str, comm) -> None:
    """Pickles `saved` to ``folder/Results/file``; over the ranks of `comm`, to ``folder/Rank{r}/Results/file``, then waits for every rank, raising on all if one failed."""
    if comm is None:
        __dump(saved, __get_results_path(folder, file, mkdir=True))
        return
    path = __get_results_path(__get_rank_dir(folder, comm.Get_rank()), file, mkdir=True)
    _run_on_all_ranks(comm, __dump, saved, path)


def __own_path(folder: str, file: str, comm) -> str:
    """The results file of the rank, in ``Rank{r}/`` over the ranks of `comm`."""
    return __get_results_path(
        folder if comm is None else __get_rank_dir(folder, comm.Get_rank()), file
    )


def __check_sizes(where: str, saved: _SimuState, sizes: Sizes) -> None:
    """Raises unless `saved` holds the rows of `sizes`."""
    for role, fields in saved.dict_dofs_values.items():
        for problem_type, values in fields.items():
            __check_rows(
                where,
                f"{role} of {problem_type}",
                values.size,
                sizes.dict_dofs_values_sizes[problem_type],
            )
    for elem_type, fields in saved.dict_internals.items():
        for name, values in fields.items():
            __check_rows(
                where,
                f"internal variable {elem_type.value}/{name}",
                values.shape[0],
                sizes.dict_elements_sizes[elem_type],
            )
    for name, values in saved.dict_solved_externals.items():
        __check_rows(where, f"external variable {name}", values.shape[0], sizes.nodes)


def _run_on_all_ranks(comm, function: Callable, *args) -> Any:
    """`function(*args)` on every rank of `comm`, each raising the first rank's error if one failed, never leaving the others waiting."""
    try:
        result, error = function(*args), None
    except (OSError, KeyError, ValueError, pickle.UnpicklingError) as e:
        result, error = None, f"Rank {comm.Get_rank()}: {type(e).__name__}: {e}"
    errors = [e for e in mpi.allgather(error, comm) if e is not None]
    if errors:
        raise ValueError(errors[0])
    return result


def __check_rows(path: str, kind: str, rows: int, owned: int) -> None:
    if rows != owned:
        raise ValueError(
            f"{path} holds {rows} rows of the {kind} where the rank has {owned}: saved over another partition."
        )


def __get_entry_at(entries: list[Entry], index: int) -> Entry:
    index = int(index)
    num_iterations = len(entries)
    if index < 0:
        index += num_iterations
    assert 0 <= index < num_iterations, f"`iter` must be in [0, {num_iterations})"
    return __get_entry(entries[index])


def __get_entry(entry: "Entry | tuple") -> Entry:
    """`entry`, or an older run's ``(scalars, folder, file)``."""
    if isinstance(entry, Entry):
        return entry
    scalars, folder, file = entry
    return Entry(folder, file, None, scalars)


def __get_results_path(folder: str, file: str, mkdir: bool = False) -> str:
    return paths.join(folder, "Results", file, mkdir=mkdir)


def __get_rank_dir(folder: str, rank: int) -> str:
    return paths.join(folder, f"Rank{rank}")


def __dump(obj: Any, path: str) -> None:
    """Pickles `obj` to `path` through a temporary file replaced at once, so that a reader never sees a file half written."""
    tmp = f"{path}.tmp{mpi.RANK}"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def __load(path: str) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)
