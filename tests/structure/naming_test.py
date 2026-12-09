# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The ruff `N` configuration: math symbols pass as public names, other mixedCase and `Foo_bar` names do not."""

import shutil
import subprocess
from pathlib import Path

import pytest

PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"

pytestmark = [
    pytest.mark.structure,
    pytest.mark.skipif(shutil.which("ruff") is None, reason="needs ruff"),
]


def _flagged(tmp_path: Path, code: str) -> set[str]:
    """Names ruff `N` flags in `code`, with the project configuration."""
    file = tmp_path / "snippet.py"
    file.write_text(code)
    run = subprocess.run(
        [
            "ruff",
            "check",
            "--config",
            str(PYPROJECT),
            "--select",
            "N",
            "--ignore",
            "N806,E701,E702",
            "--output-format",
            "concise",
            str(file),
        ],
        capture_output=True,
        text=True,
    )
    return {line.split("`")[1] for line in run.stdout.splitlines() if "`" in line}


def test_math_symbols_are_public_names_ruff_accepts(tmp_path):
    code = (
        "def f(A, K_e, C_X, Gc, dWdI1, d2WdIiIj, EI, G12, wj_e_q): ...\n"
        "class Model:\n"
        "    def Iy(self): ...\n"
        "    def dWde_e_q(self): ...\n"
    )
    assert _flagged(tmp_path, code) == set()


def test_other_mixed_case_public_names_are_flagged(tmp_path):
    code = (
        "def f(dFoo, meshSize, Foo_bar, dIx, Sigma_e_q): ...\n"
        "class Model:\n"
        "    def Foo_bar(self): ...\n"
        "mixedCase = 1\n"
    )
    assert _flagged(tmp_path, code) == {
        "dFoo",
        "meshSize",
        "Foo_bar",
        "dIx",
        "Sigma_e_q",
        "mixedCase",
    }


def test_function_locals_are_free(tmp_path):
    assert (
        _flagged(
            tmp_path,
            "def f():\n    dFoo = 1\n    MixedCase = 2\n    return dFoo, MixedCase\n",
        )
        == set()
    )
