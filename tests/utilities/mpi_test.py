# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Serial tests run under plain `pytest`; `mpi` tests under `make test-mpi` (2 ranks)."""

import numpy as np
import pytest

from easyfea.utilities import mpi


@mpi.rank0_only
def _answer() -> int:
    return 42


def test_rank0_only_runs_the_function_in_serial():
    assert _answer() == 42


@pytest.mark.mpi
def test_rank0_only_returns_none_off_rank_0():
    assert _answer() == (42 if mpi.RANK == 0 else None)


def test_reduce_sum_without_comm_is_the_identity():
    array = np.array([1.0, 2.0])
    assert mpi.reduce_sum(3.0, None) == 3.0
    assert mpi.reduce_sum(array, None) is array


@pytest.mark.mpi
def test_reduce_sum_sums_over_the_ranks_of_comm():
    assert mpi.reduce_sum(mpi.RANK + 1, mpi.COMM) == mpi.SIZE * (mpi.SIZE + 1) // 2
    np.testing.assert_array_equal(
        mpi.reduce_sum(np.array([1.0, mpi.RANK]), mpi.COMM),
        [mpi.SIZE, mpi.SIZE * (mpi.SIZE - 1) / 2],
    )


@pytest.mark.mpi
def test_reduce_sum_without_comm_reduces_nothing_under_mpirun():
    assert mpi.reduce_sum(mpi.RANK + 1, None) == mpi.RANK + 1


def test_reduce_min_without_comm_is_the_identity():
    assert mpi.reduce_min(-2.0, None) == -2.0


@pytest.mark.mpi
def test_reduce_min_ignores_a_rank_with_nothing_to_contribute():
    assert mpi.reduce_min(np.inf if mpi.RANK == 0 else float(mpi.RANK), mpi.COMM) == 1.0


def test_reduce_max_without_comm_is_the_identity():
    assert mpi.reduce_max(-2.0, None) == -2.0


@pytest.mark.mpi
def test_reduce_max_returns_the_largest_over_the_ranks():
    assert mpi.reduce_max(float(mpi.RANK), mpi.COMM) == mpi.SIZE - 1


def test_allgather_without_comm_wraps_the_value():
    assert mpi.allgather("a", None) == ["a"]


@pytest.mark.mpi
def test_allgather_returns_every_rank_value_in_rank_order():
    assert mpi.allgather(mpi.RANK, mpi.COMM) == list(range(mpi.SIZE))


def test_exscan_sum_without_comm_is_zero():
    assert mpi.exscan_sum(5, None) == 0


@pytest.mark.mpi
def test_exscan_sum_sums_the_ranks_before():
    assert mpi.exscan_sum(mpi.RANK + 1, mpi.COMM) == mpi.RANK * (mpi.RANK + 1) // 2
