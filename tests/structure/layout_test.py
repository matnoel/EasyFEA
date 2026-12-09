# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The tests follow the source: `src/easyfea/<pkg>/_x.py` is tested by `tests/<pkg>/x_test.py`, and every test file tests a module."""

from pathlib import Path

import pytest

pytestmark = pytest.mark.structure

ROOT = Path(__file__).parents[2]
SRC = ROOT / "src" / "easyfea"
TESTS = ROOT / "tests"


def _expected_test(module: Path) -> Path:
    """`fem/_mesh.py` -> `fem/mesh_test.py`, `__init__.py` -> `root_test.py`."""
    if module.name == "__init__.py":
        return module.parent / "root_test.py"
    return module.parent / f"{module.stem.strip('_')}_test.py"


def _modules(src: Path) -> list[Path]:
    """Source modules relative to `src`; the package `__init__` files only re-export, except the root."""
    return sorted(
        file.relative_to(src)
        for file in src.rglob("*.py")
        if "__pycache__" not in file.parts
        and (file.name != "__init__.py" or file.parent == src)
    )


def _issues(src: Path, tests: Path) -> list[str]:
    """One line per missing or orphan test file."""
    modules = _modules(src)
    expected = {_expected_test(m) for m in modules}
    issues = []
    for module in modules:
        test = _expected_test(module)
        if not (tests / test).exists():
            issues.append(
                f"MISSING tests/{test.as_posix()}  for src/easyfea/{module.as_posix()}"
            )
    for file in sorted(tests.rglob("*_test.py")):
        relative = file.relative_to(tests)
        if relative.parts[0] == "structure" or relative in expected:
            continue
        issues.append(f"ORPHAN  tests/{relative.as_posix()}  mirrors no module")
    return issues


def test_tests_follow_the_source():
    issues = _issues(SRC, TESTS)
    assert not issues, "\n" + "\n".join(issues)


def test_the_walk_reports_missing_and_orphans(tmp_path):
    src, tests = tmp_path / "src", tmp_path / "tests"
    for path in (
        "src/__init__.py",
        "src/a/__init__.py",
        "src/a/_x.py",
        "src/a/_y.py",
        "src/a/_z.py",
    ):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("")
    for path in (
        "tests/root_test.py",
        "tests/a/x_test.py",
        "tests/a/z_test.py",
        "tests/a/old_test.py",
        "tests/structure/s_test.py",
    ):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("")
    issues = _issues(src, tests)
    assert issues == [
        "MISSING tests/a/y_test.py  for src/easyfea/a/_y.py",
        "ORPHAN  tests/a/old_test.py  mirrors no module",
    ]
