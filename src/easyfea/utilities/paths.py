# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module containing functions used to facilitate folder and file creation using (os)."""

import os
import inspect
from pathlib import Path

from . import mpi


def dirname(path: str = None, n: int = 1) -> str:
    """Returns the directory located n parent levels above the given path."""

    if path is None:
        path = __get_python_script()

    assert isinstance(path, str), "path must be str"
    assert isinstance(n, int) and n > 0, "n must be a positive integer"

    norm_path = os.path.normpath(path)

    directory = os.path.dirname(norm_path)
    for _ in range(n - 1):
        directory = os.path.dirname(directory)

    return directory


EASYFEA_DIR = dirname(__file__, 4)


def join(*args: str, mkdir=False) -> str:
    """Joins two or more pathname components and create (or not) the path."""

    path = os.path.join(*args)

    if not exists(path) and mkdir:
        if "." in path:
            directory = dirname(path)
            os.makedirs(directory, exist_ok=True)
        else:
            os.makedirs(path, exist_ok=True)

    return path


def _is_building_gallery() -> bool:
    """True while sphinx-gallery builds the docs: `docs/conf.py` sets `EASYFEA_BUILDING_GALLERY`."""
    return os.environ.get("EASYFEA_BUILDING_GALLERY", "").lower() in ("1", "true")


def __get_python_script():
    stack = inspect.stack()
    if _is_building_gallery():
        # In Sphinx Gallery, Python scripts are parsed with `py_source_parser.py`
        # See: https://github.com/sphinx-gallery/sphinx-gallery/blob/master/sphinx_gallery/py_source_parser.py
        # The parsed code is executed by the `execute_code_block` function
        # See: https://github.com/sphinx-gallery/sphinx-gallery/blob/fc649a70dbbc23e0229adeaa5a60422ec592333b/sphinx_gallery/gen_rst.py#L977C5-L1097
        # This function is itself called in the `execute_script` function.
        # See: https://github.com/sphinx-gallery/sphinx-gallery/blob/fc649a70dbbc23e0229adeaa5a60422ec592333b/sphinx_gallery/gen_rst.py#L1127-L1222

        # Look for the `execute_code_block` function in the stack
        python_script = None
        for frame in stack:
            function = frame.function
            if function == "execute_code_block":
                # get local variables
                f_locals = frame[0].f_locals
                try:
                    python_script = f_locals["script_vars"]["src_file"]
                except KeyError as err:
                    raise Exception(
                        "sphinx_gallery may change over time; look out for `execute_script` or `execute_code_block` functions."
                    ) from err
        # make sure that the file is detected
        assert python_script is not None, (
            "`execute_code_block` function was not detected"
        )

    else:
        python_script = stack[2].filename

    return python_script


def get_results_dir() -> str:
    """Provides the directory path where results should be stored, relative to the calling Python script: `<script_directory>/results/<script_name>`.

    WARNING
    -------
    This function does not work in a Jupyter notebook!
    """
    python_script = __get_python_script()

    # get python_script as a path
    path = Path(python_script)
    assert path.exists(), f"{python_script} does not exist."
    assert path.is_file(), f"{python_script} must be a file."
    assert join(EASYFEA_DIR, "src", "easyfea") not in python_script, (
        "You cannot write results in the src directory; therefore, you should not use this function in the src files."
    )

    return join(dirname(python_script), "results", path.stem)


def exists(path: str) -> bool:
    """Test whether a path exists. Returns False for broken symbolic links"""
    return os.path.exists(path)


def _get_rank_dir(path: str) -> str:
    if mpi.SIZE > 1:
        return os.path.join(path, f"Rank{mpi.RANK}")
    else:
        return path
