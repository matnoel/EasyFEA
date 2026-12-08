# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Medit meshes (.mesh, .meshb)."""

from ..utilities import paths, terminal
from ..fem._mesh import Mesh
from ._meshio import requires_meshio, _easyfea_to_meshio, _meshio_to_easyfea


@requires_meshio
def save_mesh(
    mesh: Mesh,
    folder: str,
    name: str,
    *,
    use_binary: bool | None = None,
    dict_tags_converter: dict[str, int] | None = None,
) -> str:
    """Converts EasyFEA mesh to Medit format.

    Parameters
    ----------
    mesh : Mesh
        EasyFEA mesh object.
    folder : str
        Directory to save the Medit file.
    name : str
        The name of the Medit file, without the extension.
    use_binary : bool, optional
        Whether to save as binary (.meshb), by default None (text, .mesh).
    dict_tags_converter : dict[str, int], optional
        Dictionary converting string tags to integers, by default None.

    Returns
    -------
    str
        Path to the saved Medit file.

    Examples
    --------
    >>> from easyfea import io
    >>> io.medit.save_mesh(mesh, folder="results", name="my_mesh")
    """

    import meshio

    assert isinstance(mesh, Mesh), "mesh must be a EasyFEA mesh!"

    meshio_mesh = _easyfea_to_meshio(mesh, dict_tags_converter or {})

    extension = "meshb" if use_binary else "mesh"
    filename = paths.join(folder, f"{name}.{extension}", mkdir=True)

    terminal.print_color(f"\nCreation of: {filename}\n", "green")
    meshio.medit.write(filename, meshio_mesh)

    return filename


@requires_meshio
def load_mesh(path: str) -> Mesh:
    """Converts Medit mesh to EasyFEA format.

    Parameters
    ----------
    path : str
        Path to the Medit mesh file.

    Returns
    -------
    Mesh
        Converted EasyFEA mesh object.

    Examples
    --------
    >>> from easyfea import io
    >>> mesh = io.medit.load_mesh("mesh.mesh")
    """

    import meshio

    meshio_mesh = meshio.medit.read(path)
    # Please note that your python's meshio must come from https://github.com/matnoel/meshio/tree/medit_higher_order_elements

    if len(meshio_mesh.cells) == 0:
        terminal.print_error(
            f"The medit mesh:\n {path}\n does not contain any elements!"
        )
        return None  # type: ignore [return-value]

    mesh = _meshio_to_easyfea(meshio_mesh)

    return mesh
