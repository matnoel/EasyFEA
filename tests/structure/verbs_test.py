# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Every function of the library starts with a verb (ADR 0013).

A function that does not start with one is either renamed, or listed here with the reason: `VERBS` grows with a new verb, `EXCEPTIONS` with a name that is not an action.
"""

import ast
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.structure

SRC = Path(__file__).parents[2] / "src" / "easyfea"

# not read: the weak-form operators are named after the math they write (uv, grad_u_grad_v, linearized_elasticity, ...)
SKIPPED_MODULES = (
    "fem/operators/bilinear.py",
    "fem/operators/linear.py",
    "fem/operators/nonlinear.py",
)

# The test reads the first word only. These are nouns as well as verbs, so a name that starts with one passes whichever the author meant: read them twice in a review.
#   average, filter, format, group, list, order, record, sum
VERBS = frozenset(
    """
    add align allgather annotate describe differentiate eval fillet iter lift notify number solve synchronize vmap allreduce append apply as assemble assign average begin bcast
    broadcast build cache calculate call check clear close collect commit compose compute concatenate
    contains convert copy count create declare define delete derive detect determine dispatch
    drop dump enable encloses ensure estimate evaluate exscan exists expand export extract
    extrude fill filter find finish fit flatten forget fork format free from gather generate
    get group handle has import init initialize insert integrate interpolate invert is iterate
    join keep link list load locate lock log make map mark merge mirror move newton normalise
    normalize open optimize order organize own pack parse place plot predict prepare print project push
    raise read reconstruct record reduce refine register release remove rename repeat request
    reset resolve restore restrict resume return revolve rotate run sample save scale scatter
    select set shift show sort split start stop sum sync take to toggle train translate
    transpose unlock unpack update validate wait warn with wrap write
    """.split()
)

# not actions: what they are, then which of them
EXCEPTIONS = {
    # the math and the models' hooks, named after what they compute
    "trace": "math",
    "dot": "math",
    "ddot": "math",
    "det": "math",
    "norm": "math",
    "stress": "Behavior hook: the stress law",
    "creep": "Behavior hook: the creep law",
    "tensor_prod": "math",
    "inv": "math",
    "sym_grad": "math, the weak-form operator on a Field",
    # numpy look-alikes
    "zeros": "numpy",
    "ones": "numpy",
    "reshape": "numpy",
    "asfearray": "numpy asarray",
    # os.path look-alikes
    "dirname": "os.path",
    # MPI collectives and their wrappers
    "barrier": "MPI",
    "alltoall": "MPI",
    "wtime": "MPI",
    "exscan_sum": "MPI",
    "sum_owned": "MPI reduction",
    "rank0_only": "decorator",
    # decorators
    "cache_computed_values": "decorator",
    "cached_computed_values": "decorator",
    # predicates written as a verb phrase
    "encloses": "geometry predicate",
    # the paired timer, shorter than record
    "tac": "Tic.tic/tac",
}

# constructors and converters named by what they come from or go to
EXCEPTION_PATTERNS = (r"from_\w+", r"\w+_to_\w+", r"with_\w+", r"as_\w+")


def _is_property(node: ast.FunctionDef) -> bool:
    for decorator in node.decorator_list:
        name = getattr(decorator, "attr", getattr(decorator, "id", ""))
        if name in ("property", "cached_property", "setter", "getter", "deleter"):
            return True
    return False


def _definitions(tree: ast.AST):
    """Functions and methods, not those nested in a function."""
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node
        elif isinstance(node, ast.ClassDef):
            yield from _definitions(node)


def _first_word(name: str) -> str:
    return name.lstrip("_").split("_")[0]


def _is_exception(name: str) -> bool:
    name = name.lstrip("_")
    return name in EXCEPTIONS or any(re.fullmatch(p, name) for p in EXCEPTION_PATTERNS)


def _offenders(root: Path, skipped: tuple[str, ...] = ()) -> list[str]:
    """``file:line name`` of every function under ``root`` that does not start with a verb."""
    offenders = []
    for file in sorted(root.rglob("*.py")):
        relative = file.relative_to(root).as_posix()
        if relative in skipped:
            continue
        for node in _definitions(ast.parse(file.read_text())):
            name = node.name
            if _is_property(node) or not name.strip("_") or name.endswith("__"):
                continue
            if _first_word(name) in VERBS or _is_exception(name):
                continue
            offenders.append(f"{relative}:{node.lineno} {name}")
    return offenders


def test_every_function_starts_with_a_verb():
    offenders = _offenders(SRC, SKIPPED_MODULES)
    assert not offenders, (
        "Start these with a verb, or add the verb to VERBS / the name to EXCEPTIONS with a reason:\n"
        + "\n".join(offenders)
    )


@pytest.mark.parametrize("name", ["get_x", "_create_y", "__set_z", "from_voigt"])
def test_a_verb_first_name_passes(name):
    assert _first_word(name) in VERBS or any(
        re.fullmatch(p, name.lstrip("_")) for p in EXCEPTION_PATTERNS
    )


def test_a_noun_first_name_is_read_as_one():
    assert _first_word("_surfaces") not in VERBS


def test_the_walk_reports_exactly_the_non_verb_functions(tmp_path):
    (tmp_path / "mod.py").write_text(
        "def get_x(): ...\n"
        "def surfaces(): ...\n"
        "def _create_y(): ...\n"
        "def __surfaces(): ...\n"
        "def from_voigt(): ...\n"
        "class A:\n"
        "    @property\n"
        "    def area(self): ...\n"
        "    def mesh(self): ...\n"
        "    def __init__(self): ...\n"
        "    def get_z(self):\n"
        "        def helper(): ...\n"
    )
    names = {line.split()[1] for line in _offenders(tmp_path)}
    assert names == {"surfaces", "__surfaces", "mesh"}


def test_a_skipped_module_is_not_read(tmp_path):
    (tmp_path / "mod.py").write_text("def surfaces(): ...\n")
    assert _offenders(tmp_path, skipped=("mod.py",)) == []
