# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""cache_computed_values: keyed by call, read-only arrays, clearing."""

import numpy as np

from easyfea.utilities._cache import (
    cache_computed_values,
    cached_computed_values,
    clear_cached_computed_values,
)


class _Counter:
    def __init__(self) -> None:
        self.calls = 0

    @cache_computed_values
    def twice(self, x, scale=1):
        self.calls += 1
        return np.full(2, x * scale, dtype=float)


def test_cache_computes_once_per_arguments():
    counter = _Counter()
    counter.twice(1)
    counter.twice(1)
    assert counter.calls == 1
    counter.twice(2)
    counter.twice(1, scale=3)
    assert counter.calls == 3


def test_cache_returns_the_same_read_only_array():
    counter = _Counter()
    first = counter.twice(1)
    assert counter.twice(1) is first
    assert not first.flags.writeable


def test_cache_clear_recomputes():
    counter = _Counter()
    counter.twice(1)
    clear_cached_computed_values(counter)
    assert cached_computed_values(counter) == {}
    counter.twice(1)
    assert counter.calls == 2


def test_cache_clear_leaves_a_shallow_copy_untouched():
    import copy

    counter = _Counter()
    counter.twice(1)
    other = copy.copy(counter)
    clear_cached_computed_values(other)
    assert len(cached_computed_values(counter)) == 1
