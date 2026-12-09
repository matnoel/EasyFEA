# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import os
import platform
from typing import Any

import pytest

from easyfea import terminal
from easyfea.utilities import mpi

RED, CYAN, RESET = "\033[31m", "\033[36m", "\033[0m"
BOLD, ITALIC, UNDERLINE = "\033[1m", "\033[3m", "\033[4m"


def test_my_print_prints_and_returns_the_colored_text(capsys):
    text = terminal.print_color("hello", "red")
    assert text == RED + "hello" + RESET
    assert capsys.readouterr().out == text


def test_my_print_defaults_to_cyan():
    assert terminal.print_color("hello") == CYAN + "hello" + RESET


def test_my_print_prefixes_the_style(subtests):
    for style, code in [("bold", BOLD), ("italic", ITALIC), ("under_line", UNDERLINE)]:
        with subtests.test(style=style):
            kwargs: dict[str, Any] = {style: True}
            assert (
                terminal.print_color("hello", **kwargs) == code + CYAN + "hello" + RESET
            )


def test_my_print_reports_an_unknown_color_in_red():
    text = terminal.print_color("hello", "pink")
    assert text.startswith(RED + "Color must be in")


def test_my_print_appends_the_end_argument(capsys):
    terminal.print_color("hello", end="\n")
    assert capsys.readouterr().out.endswith(RESET + "\n")


@pytest.mark.mpi
def test_my_print_prints_on_rank_0_only(capsys):
    text = terminal.print_color("hello")
    assert (text is not None) == (mpi.RANK == 0)
    assert (capsys.readouterr().out != "") == (mpi.RANK == 0)


@pytest.mark.mpi
def test_my_print_ends_a_carriage_return_line_under_mpirun(capsys):
    terminal.print_color("50 %", end="\r")
    if mpi.RANK == 0:
        assert capsys.readouterr().out.endswith(RESET + "\n\033[F")


def test_my_print_error_prints_in_red():
    assert terminal.print_error("error") == RED + "error" + RESET


def test_section_centers_the_text_between_edges(capsys):
    section = terminal.print_section("Solve")
    assert section == f"\n\n{'=' * 20} Solve {'=' * 20}\n"
    assert section in capsys.readouterr().out


def test_section_prints_nothing_without_verbosity(capsys):
    terminal.print_section("Solve", verbosity=False)
    assert capsys.readouterr().out == ""


@pytest.fixture
def commands(monkeypatch) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(os, "system", calls.append)
    monkeypatch.delenv("EASYFEA_BUILDING_GALLERY", raising=False)
    return calls


def test_clear_runs_the_system_clear_command(monkeypatch, commands, subtests):
    for system, command in [
        ("Linux", "clear"),
        ("Darwin", "clear"),
        ("Windows", "cls"),
    ]:
        with subtests.test(system=system):
            commands.clear()
            monkeypatch.setattr(platform, "system", lambda: system)
            terminal.clear()
            assert commands == [command]


def test_clear_does_nothing_while_building_the_gallery(monkeypatch, commands):
    monkeypatch.setenv("EASYFEA_BUILDING_GALLERY", "1")
    terminal.clear()
    assert commands == []
