# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module containing the Tic class for timing tasks (code profiling)."""

from __future__ import annotations
import time

from . import mpi

if mpi.CAN_USE_MPI:
    from mpi4py import MPI


class Tic:
    __get_time = MPI.Wtime if mpi.CAN_USE_MPI else time.perf_counter

    def __init__(self):
        self.__start = Tic.__get_time()

    @staticmethod
    def get_time_unity(time: float) -> tuple[float, str]:
        """Returns time with unity"""
        if time >= 86400:
            unite, coef = "j", 1 / 86400
        elif time >= 3600:
            unite, coef = "h", 1 / 3600
        elif time >= 60:
            unite, coef = "m", 1 / 60
        elif time >= 1:
            unite, coef = "s", 1.0
        elif time >= 1e-3:
            unite, coef = "ms", 1e3
        else:
            unite, coef = "µs", 1e6

        return time * coef, unite

    @staticmethod
    def get_remaining_time(i: int, n: int, time: float) -> str:
        """Returns remaining time asssuming that time is in s."""

        if i == 0:
            return ""
        else:
            time_left = (n - i) * time
            time_left, unit = Tic.get_time_unity(time_left)
            return f"({i / n * 100:3.2f} %) {time_left:3.2f} {unit}"

    def tac(self, category="", text="", verbosity=False) -> float:
        """Returns the time elapsed since the last `Tic` or `Tac`."""

        tf = Tic.__get_time() - self.__start

        tf_coef, unite = Tic.get_time_unity(tf)

        text_with_time = f"{text} ({tf_coef:.3f} {unite})"

        if category not in Tic.__History:
            Tic.__History[category] = {}
        cat = Tic.__History[category]
        if text not in cat:
            cat[text] = [0.0, 0]
        cat[text][0] += tf
        cat[text][1] += 1

        self.__start = Tic.__get_time()

        if verbosity and mpi.RANK == 0:
            print(text_with_time)

        return tf

    @staticmethod
    def clear() -> None:
        """Deletes history."""
        Tic.__History = {}

    __History: dict[str, dict[str, list]] = {}
    """history = { category: { text: [total_time, count] } }"""

    @staticmethod
    def n_tic() -> int:
        return len(Tic.__History)

    @staticmethod
    def resume(verbosity=True) -> str:
        """Returns the TicTac summary"""

        if Tic.__History == {}:
            return ""

        resume = ""

        for category in Tic.__History:
            times_category = float(sum(v[0] for v in Tic.__History[category].values()))
            times_category, unite = Tic.get_time_unity(times_category)
            resume_category = f"{category}: {times_category:.3f} {unite}"
            if verbosity and mpi.RANK == 0:
                print(resume_category)
            resume += "\n" + resume_category

        return resume

    @staticmethod
    def get_history() -> dict[str, dict[str, list]]:
        """Returns the history as `{category: {text: [total_time, count]}}`."""
        return Tic.__History
