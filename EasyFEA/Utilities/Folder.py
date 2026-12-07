# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module containing functions used to facilitate folder and file creation using (os)."""

import os
import inspect
from pathlib import Path

from ._mpi import MPI_SIZE, MPI_RANK


def Dir(path: str = None, n: int = 1) -> str:
    """Returns the directory located n parent levels above the given path."""

    if path is None:
        path = __Get_pythonScript()

    assert isinstance(path, str), "path must be str"
    assert isinstance(n, int) and n > 0, "n must be a positive integer"

    normPath = os.path.normpath(path)

    dir = os.path.dirname(normPath)
    for _ in range(n - 1):
        dir = os.path.dirname(dir)

    return dir


EASYFEA_DIR = Dir(__file__, 3)


def Join(*args: str, mkdir=False) -> str:
    """Joins two or more pathname components and create (or not) the path."""

    path = os.path.join(*args)

    if not Exists(path) and mkdir:
        if "." in path:
            dir = Dir(path)
            os.makedirs(dir, exist_ok=True)
        else:
            os.makedirs(path, exist_ok=True)

    return path


def _Is_building_gallery() -> bool:
    """True while sphinx-gallery builds the docs: `docs/conf.py` sets `EASYFEA_BUILDING_GALLERY`."""
    return os.environ.get("EASYFEA_BUILDING_GALLERY", "").lower() in ("1", "true")


def __Get_pythonScript():
    stack = inspect.stack()
    if _Is_building_gallery():
        # In Sphinx Gallery, Python scripts are parsed with `py_source_parser.py`
        # See: https://github.com/sphinx-gallery/sphinx-gallery/blob/master/sphinx_gallery/py_source_parser.py
        # The parsed code is executed by the `execute_code_block` function
        # See: https://github.com/sphinx-gallery/sphinx-gallery/blob/fc649a70dbbc23e0229adeaa5a60422ec592333b/sphinx_gallery/gen_rst.py#L977C5-L1097
        # This function is itself called in the `execute_script` function.
        # See: https://github.com/sphinx-gallery/sphinx-gallery/blob/fc649a70dbbc23e0229adeaa5a60422ec592333b/sphinx_gallery/gen_rst.py#L1127-L1222

        # Look for the `execute_code_block` function in the stack
        pythonScript = None
        for frame in stack:
            function = frame.function
            if function == "execute_code_block":
                # get local variables
                f_locals = frame[0].f_locals
                try:
                    pythonScript = f_locals["script_vars"]["src_file"]
                except KeyError as err:
                    raise Exception(
                        "sphinx_gallery may change over time; look out for `execute_script` or `execute_code_block` functions."
                    ) from err
        # make sure that the file is detected
        assert pythonScript is not None, (
            "`execute_code_block` function was not detected"
        )

    else:
        pythonScript = stack[2].filename

    return pythonScript


def Results_Dir() -> str:
    """Provides the directory path where results should be stored, relative to the calling Python script: `<script_directory>/results/<script_name>`.

    WARNING
    -------
    This function does not work in a Jupyter notebook!
    """
    pythonScript = __Get_pythonScript()

    # get pythonScript as a path
    path = Path(pythonScript)
    assert path.exists(), f"{pythonScript} does not exist."
    assert path.is_file(), f"{pythonScript} must be a file."
    assert Join(EASYFEA_DIR, "EasyFEA") not in pythonScript, (
        "You cannot write results in the src directory; therefore, you should not use this function in the src files."
    )

    return Join(Dir(pythonScript), "results", path.stem)


def Exists(path: str) -> bool:
    """Test whether a path exists. Returns False for broken symbolic links"""
    return os.path.exists(path)


def Rank_Dir(path: str) -> str:
    if MPI_SIZE > 1:
        return os.path.join(path, f"Rank{MPI_RANK}")
    else:
        return path
