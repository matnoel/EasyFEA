# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Terminal/console output helpers: colored text, section headers and screen clearing."""

import os
import platform
from enum import Enum

from . import mpi
from .paths import _is_building_gallery


class __Colors(str, Enum):
    blue = "\033[34m"
    cyan = "\033[36m"
    white = "\033[37m"
    green = "\033[32m"
    black = "\033[30m"
    red = "\033[31m"
    yellow = "\033[33m"
    magenta = "\033[35m"


class __Styles(str, Enum):
    BOLD = "\033[1m"
    ITALIC = "\033[3m"
    UNDERLINE = "\033[4m"
    RESET = "\33[0m"


@mpi.rank0_only
def print_color(
    text: str,
    color="cyan",
    bold=False,
    italic=False,
    under_line=False,
    end: str = "",
) -> str | None:
    dct = dict(map(lambda item: (item.name, item.value), __Colors))

    if color not in dct:
        return print_color(f"Color must be in {dct.keys()}", "red")

    else:
        formatted_text = ""

        if bold:
            formatted_text += __Styles.BOLD
        if italic:
            formatted_text += __Styles.ITALIC
        if under_line:
            formatted_text += __Styles.UNDERLINE

        formatted_text += dct[color] + str(text)

        formatted_text += __Styles.RESET

        if end == "\r" and mpi._UNDER_MPIRUN:
            # mpirun only forwards whole lines, so end one and step back onto it
            formatted_text, end = "\033[2K" + formatted_text, "\n\033[F"

        print(formatted_text, end=end)
        return formatted_text


def print_error(text: str) -> str | None:
    return print_color(text, "red")


def print_section(text: str, verbosity=True) -> str:
    """Creates a new section in the terminal."""
    edges = "======================="

    length_text = len(text)

    length_tot = 45

    edges = "=" * int((length_tot - length_text) / 2)

    section = f"\n\n{edges} {text} {edges}\n"

    if verbosity:
        print_color(section)

    return section


def clear() -> None:
    """Clears the terminal."""
    if not _is_building_gallery():
        syst = platform.system()
        if syst in ["Linux", "Darwin"]:
            os.system("clear")
        elif syst == "Windows":
            os.system("cls")
