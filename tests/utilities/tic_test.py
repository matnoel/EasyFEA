# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import time

import pytest

from easyfea import Tic


@pytest.fixture(autouse=True)
def empty_history():
    Tic.clear()
    yield
    Tic.clear()


def test_tic_times_from_its_construction():
    tic = Tic()
    # not time.sleep: on Windows it may return before perf_counter has advanced by as much
    start = time.perf_counter()
    while time.perf_counter() - start < 0.01:
        pass
    assert tic.tac() >= 0.01


def test_tic_get_time_unity_at_unit_boundaries(subtests):
    for seconds, (value_ref, unity_ref) in [
        (5e-4, (500.0, "µs")),
        (1e-3, (1.0, "ms")),
        (1.0, (1.0, "s")),
        (60.0, (1.0, "m")),
        (3600.0, (1.0, "h")),
        (86400.0, (1.0, "j")),
    ]:
        with subtests.test(seconds=seconds):
            value, unity = Tic.get_time_unity(seconds)
            assert unity == unity_ref
            assert value == pytest.approx(value_ref)


def test_tic_get_remaining_time_is_empty_at_the_first_step():
    assert Tic.get_remaining_time(0, 10, 1.0) == ""


def test_tic_get_remaining_time_extrapolates_the_step_time():
    assert Tic.get_remaining_time(5, 10, 2.0) == "(50.00 %) 10.00 s"


def test_tic_tac_accumulates_the_history_per_category_and_text():
    tic = Tic()
    first = tic.tac("Solve", "K")
    second = tic.tac("Solve", "K")
    tic.tac("Mesh", "gmsh")
    history = Tic.get_history()
    assert history["Solve"]["K"] == [pytest.approx(first + second), 2]
    assert history["Mesh"]["gmsh"][1] == 1


def test_tic_tac_restarts_the_timer():
    tic = Tic()
    time.sleep(0.02)
    first = tic.tac()
    assert tic.tac() < first


def test_tic_tac_prints_the_text_with_the_time_when_verbose(capsys):
    Tic().tac("Solve", "K", verbosity=True)
    assert capsys.readouterr().out.startswith("K (")


def test_tic_clear_empties_the_history():
    Tic().tac("Solve", "K")
    Tic.clear()
    assert Tic.get_history() == {}


def test_tic_n_tic_counts_the_categories():
    tic = Tic()
    tic.tac("Solve", "K")
    tic.tac("Solve", "F")
    tic.tac("Mesh", "gmsh")
    assert Tic.get_n_tic() == 2


def test_tic_resume_is_empty_without_history():
    assert Tic.get_summary() == ""


def test_tic_resume_lists_one_line_per_category(capsys):
    tic = Tic()
    tic.tac("Solve", "K")
    tic.tac("Mesh", "gmsh")
    resume = Tic.get_summary(verbosity=True)
    lines = resume.split("\n")[1:]
    assert [line.split(":")[0] for line in lines] == ["Solve", "Mesh"]
    assert capsys.readouterr().out.split("\n")[:-1] == lines


def test_tic_get_history_maps_category_and_text_to_total_time_and_count():
    elapsed = Tic().tac("Solve", "K")
    assert Tic.get_history() == {"Solve": {"K": [pytest.approx(elapsed), 1]}}
