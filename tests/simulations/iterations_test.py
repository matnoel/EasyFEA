# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The iteration store: saved states in memory or pickled in a folder, their scalars, sizes checked on read."""

import numpy as np
import pytest

from easyfea import ElemType, simulations
from easyfea.simulations import _iterations
from easyfea.simulations._state import _SimuState

U = simulations.Elastic.problem_type
SIZES = _iterations.Sizes({U: 4}, {}, 2)


def state(value: float = 1.0, size: int = 4) -> _SimuState:
    saved = _SimuState.create_initial({U: size}, {})
    saved.dict_dofs_values["u"][U][:] = value
    return saved


def append(entries, folder="", value=1.0, **scalars):
    _iterations.append(entries, state(value), scalars, folder, None)


def test_iterations_append_in_memory_keeps_a_state_and_its_scalars():
    entries = []

    append(entries, a=1)

    assert entries[0].folder == ""
    assert isinstance(entries[0].file, _SimuState)
    assert entries[0].ranks is None
    assert _iterations.get_scalars(entries, 0, None) == {"a": 1}


def test_iterations_append_copies_the_scalars():
    entries, scalars = [], {"a": [1]}
    _iterations.append(entries, state(), scalars, "", None)

    scalars["a"].append(2)

    assert _iterations.get_scalars(entries, 0, None) == {"a": [1]}


def test_iterations_get_scalars_returns_a_copy():
    entries = []
    append(entries, a=[1])

    _iterations.get_scalars(entries, 0, None)["a"].append(2)

    assert _iterations.get_scalars(entries, 0, None) == {"a": [1]}


def test_iterations_append_in_a_folder_pickles_each_iteration(tmp_path):
    entries = []

    append(entries, str(tmp_path), 1.0)
    append(entries, str(tmp_path), 2.0)

    assert [e.file for e in entries] == ["results0.pickle", "results1.pickle"]
    assert (tmp_path / "Results" / "results1.pickle").is_file()
    got = _iterations.get_local(entries, 1, "", None, SIZES)
    assert np.all(got.dict_dofs_values["u"][U] == 2.0)


def test_iterations_get_local_returns_a_copy_of_a_state_in_memory():
    entries = []
    append(entries)

    got = _iterations.get_local(entries, 0, "", None, SIZES)
    got.dict_dofs_values["u"][U][:] = 9.0

    assert np.all(entries[0].file.dict_dofs_values["u"][U] == 1.0)


def test_iterations_get_local_reads_a_moved_run_from_the_given_folder(tmp_path):
    entries = []
    append(entries, str(tmp_path / "before"))

    (tmp_path / "before").rename(tmp_path / "after")
    got = _iterations.get_local(entries, 0, str(tmp_path / "after"), None, SIZES)

    assert np.all(got.dict_dofs_values["u"][U] == 1.0)


def test_iterations_get_local_rejects_a_state_of_another_partition():
    entries = []
    _iterations.append(entries, state(size=6), {}, "", None)

    with pytest.raises(ValueError, match="another partition"):
        _iterations.get_local(entries, 0, "", None, SIZES)


def test_iterations_get_local_rejects_a_state_saved_over_ranks_when_read_serially():
    entries = [_iterations.Entry("", state(), 3, None)]

    with pytest.raises(ValueError, match="3 rank"):
        _iterations.get_local(entries, 0, "", None, SIZES)


def test_iterations_write_memory_moves_the_states_to_a_folder(tmp_path):
    entries = []
    append(entries, a=1)
    append(entries, a=2)

    _iterations.write_memory(entries, str(tmp_path), None)

    assert [e.file for e in entries] == ["results0.pickle", "results1.pickle"]
    assert all(e.folder == str(tmp_path) for e in entries)
    assert _iterations.get_scalars(entries, 1, None) == {"a": 2}
    got = _iterations.get_local(entries, 0, "", None, SIZES)
    assert np.all(got.dict_dofs_values["u"][U] == 1.0)


def test_iterations_index_counts_from_the_end_and_is_bounded():
    entries = []
    append(entries, a=0)
    append(entries, a=1)

    assert _iterations.get_scalars(entries, -1, None) == {"a": 1}
    with pytest.raises(AssertionError, match="must be in"):
        _iterations.get_scalars(entries, 2, None)


def test_iterations_ranks_is_none_when_saved_whole():
    entries = []
    append(entries)

    assert _iterations.ranks(entries, 0) is None


def test_iterations_memory_lists_only_the_states_in_memory_over_ranks():
    entries = [
        _iterations.Entry("", state(), None, {}),
        _iterations.Entry("", state(), 2, {}),
        _iterations.Entry("f", "results0.pickle", 2, {}),
    ]

    assert _iterations.memory(entries) == [1]


def test_iterations_get_memory_returns_the_kept_state_and_refuses_a_file():
    saved = state()
    entries = [
        _iterations.Entry("", saved, None, {}),
        _iterations.Entry("f", "results0.pickle", None, {}),
    ]

    assert _iterations.get_memory(entries, 0) is saved
    with pytest.raises(AssertionError, match="not in memory"):
        _iterations.get_memory(entries, 1)


def test_iterations_set_whole_replaces_the_state_and_keeps_the_scalars():
    entries = [_iterations.Entry("", state(), 2, {"a": 1})]
    whole = state(7.0)

    _iterations.set_whole(entries, 0, whole)

    assert entries[0] == _iterations.Entry("", whole, None, {"a": 1})


def test_iterations_get_rank_states_refuses_a_state_in_memory():
    entries = []
    append(entries)

    with pytest.raises(ValueError, match="gather"):
        _iterations.get_rank_states(entries, 0, "")


def test_iterations_reads_an_older_runs_tuple_entry(tmp_path):
    saved = state(3.0)
    entries = []
    append(entries, str(tmp_path), 3.0, a=1)
    folder, file = entries[0].folder, entries[0].file
    old = [({"a": 1}, folder, file)]

    got = _iterations.get_local(old, 0, "", None, SIZES)

    assert np.all(got.dict_dofs_values["u"][U] == 3.0)
    assert _iterations.get_scalars(old, 0, None) == {"a": 1}
    assert saved is not got


def test_iterations_sizes_hold_the_rows_of_a_state():
    sizes = _iterations.Sizes({U: 4}, {ElemType.TRI3: 2}, 5)

    assert sizes.nodes == 5
    assert sizes.dict_elements_sizes[ElemType.TRI3] == 2
