# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module providing an interface with Graphics Library Transmission Format (GLTF) using pygltflib (https://pypi.org/project/pygltflib/)."""

# https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#geometry

from __future__ import annotations
import os
from typing import TYPE_CHECKING, Sequence
from enum import Enum
import struct
import textwrap
from pathlib import Path
import http.server
import threading
import webbrowser

import numpy as np

from ..utilities._requires import create_requires_decorator
from ..utilities import mpi
from ._utils import _check_gathered, _init_obj, _get_sampled_iterations
from ._colors import _get_colors_for_values, _save_colorbar
from .pyvista import reconstruct_surface as _reconstruct_surface

from ..utilities import paths, terminal

if TYPE_CHECKING:
    import pygltflib
    from ..fem._mesh import Mesh
    from ..simulations import _Simu


class Type(str, Enum):
    # https://github.com/KhronosGroup/glTF/blob/main/specification/2.0/Specification.adoc#3622-accessor-data-types
    SCALAR = "SCALAR"
    VEC2 = "VEC2"
    VEC3 = "VEC3"
    VEC4 = "VEC4"
    MAT2 = "MAT2"
    MAT3 = "MAT3"
    MAT4 = "MAT4"


class Component(int, Enum):
    # https://github.com/KhronosGroup/glTF/blob/main/specification/2.0/Specification.adoc#3622-accessor-data-types
    SIGNED_BYTE = 5120
    UNSIGNED_BYTE = 5121
    SIGNED_SHORT = 5122
    UNSIGNED_SHORT = 5123
    UNSIGNED_INT = 5125
    FLOAT = 5126


class StructFormat(str, Enum):
    # https://docs.python.org/3/library/struct.html#format-characters
    # SIGNED_BYTE = 5120
    # UNSIGNED_BYTE = 5121
    SIGNED_SHORT = "h"
    UNSIGNED_SHORT = "H"
    UNSIGNED_INT = "I"
    FLOAT = "f"


class Target(int, Enum):
    ARRAY_BUFFER = 34962
    ELEMENT_ARRAY_BUFFER = 34963


requires_pygltflib = create_requires_decorator("pygltflib")


# --------------------------------------------
# Utilities for GLTF and USD
# --------------------------------------------


def _get_list_nodes_values(list_nodes_values_n: list[np.ndarray]):

    assert isinstance(list_nodes_values_n, list)
    assert isinstance(list_nodes_values_n[0], np.ndarray)

    ndim = list_nodes_values_n[0].ndim
    if ndim == 1:
        list_nodes_values = list_nodes_values_n
    elif ndim == 2:
        list_nodes_values = [
            np.linalg.norm(nodes_values_n, axis=1)
            for nodes_values_n in list_nodes_values_n
        ]
    else:
        raise NotImplementedError(f"Not implemented for ndim={ndim}.")

    return list_nodes_values


# --------------------------------------------
# Classes and functions
# --------------------------------------------


class Data:
    """Data class used to generate gltf data and save offset, bufferViews and accesors."""

    __offset = 0
    __num_buffer_views = 0
    __num_accessors = 0

    __list_data: list[Data] = []

    def __init__(
        self,
        data: np.ndarray | list[np.ndarray],
        count: int,
        type: Type,
        component: Component,
        target: Target = None,
    ):
        """Generates gltf data.

        Parameters
        ----------
        data : np.ndarray | list[np.ndarray]
            data to save
        count : int
            Count/size of data.
        type : Type
            Data type (e.g. SCALAR, VEC2, VEC3, MAT2, ...)
        component : Component
            Component type (e.g. UNSIGNED_INT, FLOAT, ...)
        target : Target, optional
            target (e.g. ARRAY_BUFFER or ELEMENT_ARRAY_BUFFER), by default None
        """

        import pygltflib

        self._data = data
        self._count = count
        self._type = type
        self._component = component
        self._target = target

        Data.__list_data.append(self)

        # in each case:
        # - get buffer data
        # - get byte length
        # - get buffer views
        # - update offset
        # - get buffer views index

        if isinstance(data, np.ndarray):
            buffer_data = self.__get_buffer_data(data)
            byte_length = len(buffer_data)

            buffer_views = [
                pygltflib.BufferView(
                    buffer=0,
                    byteOffset=Data.__offset,
                    byteLength=byte_length,
                    target=target,
                )
            ]
            Data.__offset += byte_length

            self._buffer_views_index = [Data.__num_buffer_views]

            list_min, list_max = list(map(list, zip(self.__get_list_min_max(data))))

        elif isinstance(data, list):
            buffer_data = b"".join(
                self.__get_buffer_data(np.asarray(value)) for value in data
            )
            byte_length = len(self.__get_buffer_data(np.asarray(data[0])))

            num_data = len(data)

            offsets = [Data.__offset + i * byte_length for i in range(num_data + 1)]

            buffer_views = [
                pygltflib.BufferView(
                    buffer=0,
                    byteOffset=offset,
                    byteLength=byte_length,
                    target=target,
                )
                for offset in offsets[:-1]
            ]
            Data.__offset = offsets[-1]

            self._buffer_views_index = [
                Data.__num_buffer_views + i for i in range(num_data)
            ]

            list_min, list_max = list(
                map(list, zip(*[self.__get_list_min_max(values) for values in data]))
            )

        else:
            raise TypeError

        # update the number of buffer views
        Data.__num_buffer_views = self._buffer_views_index[-1] + 1

        self._buffer_data = buffer_data
        self._buffer_views: list[pygltflib.BufferView] = buffer_views

        # get accessors (linked to buffer views)
        self._accessors: list[pygltflib.Accessor] = [
            pygltflib.Accessor(
                bufferView=buffer_view,
                componentType=self._component.value,
                count=self._count,
                type=self._type.value,
                max=list_max[i],
                min=list_min[i],
            )
            for i, buffer_view in enumerate(self._buffer_views_index)
        ]
        # get accessors index
        self._accessors_index = [
            Data.__num_accessors + i for i in range(len(self._accessors))
        ]
        # update the number of accessors
        Data.__num_accessors = self._accessors_index[-1] + 1

    @classmethod
    def _get_list_data(cls) -> list[Data]:
        """Returns list of Data."""
        return cls.__list_data

    @classmethod
    def _clear_all(cls) -> None:
        """Resets all class data."""
        cls.__offset = 0
        cls.__num_buffer_views = 0
        cls.__num_accessors = 0
        cls.__list_data = []

    def __get_list_min_max(self, data: np.ndarray):
        """Returns list_min, list_max"""

        assert isinstance(data, np.ndarray)

        used_type = float if self._component is Component.FLOAT else int

        if data.ndim == 1:
            list_max = [used_type(data.max(0))]
            list_min = [used_type(data.min(0))]
        elif data.ndim == 2:
            list_max = [used_type(value) for value in data.max(0)]
            list_min = [used_type(value) for value in data.min(0)]
        else:
            raise ValueError

        return list_min, list_max

    def __get_buffer_data(self, data: np.ndarray):
        """Returns buffer data with struct.pack."""

        # return data.tobytes() does not work !
        # return data.reshape(self._count, -1).tobytes() does not work !

        struct_type = getattr(StructFormat, self._component.name).value

        assert isinstance(data, np.ndarray)

        if data.ndim == 1:
            buffer_data = b"".join(struct.pack(struct_type, value) for value in data)
        elif data.ndim == 2:
            types = struct_type * data.shape[1]
            buffer_data = b"".join(struct.pack(types, *value) for value in data)
        else:
            raise ValueError

        return buffer_data


@mpi.rank0_only
@requires_pygltflib
def save_simu(
    simu: _Simu,
    folder: str,
    num_samples: int = 200,
    *,
    results: Sequence[str] = (),
    deform_factor=1.0,
    plot_mesh=False,
    fps: int = 30,
    open_web_browser=False,
) -> str | None:
    """Saves the simulation as glb files, one per result component.

    Parameters
    ----------
    simu : _Simu
        simulation
    folder : str
        folder where you want to save the glb files
    num_samples : int, optional
        Maximal number of iterations displayed, by default 200
    results : Sequence[str], optional
        results that you want to plot, by default ()
    deform_factor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 1.0
    plot_mesh : bool, optional
        displays mesh, by default False
    fps : int, optional
        Frames per second, by default 30
    open_web_browser : bool, optional
        open in the generated files in your web browser, by default False

    Returns
    -------
    str | None
        The folder holding the glb files, None if `simu` is not a simulation.
    """

    simu, mesh, _, _ = _init_obj(simu)  # type: ignore [assignment]

    if simu is None:
        terminal.print_error("Must give a simulation.")
        return None

    _check_gathered(simu, "gltf.save_simu")

    updated_mesh = simu.num_meshes > 1
    reconstruct_surface = len(mesh.get_list_group_elem(2)) == 0
    if not updated_mesh:
        static_mesh = _reconstruct_surface(mesh) if reconstruct_surface else mesh
    num_iterations = simu.num_iterations
    iterations = _get_sampled_iterations(num_iterations, num_samples)

    for result in results:
        # init list
        list_displacement_matrix: list[np.ndarray] = []
        list_nodes_values_n: list[np.ndarray] = []
        list_mesh: list[Mesh] = []

        # get values
        with simu._iter_visit():
            for iter in iterations:
                simu.set_iter(iter)
                if updated_mesh:
                    list_mesh.append(
                        _reconstruct_surface(simu.mesh)
                        if reconstruct_surface
                        else simu.mesh
                    )
                list_displacement_matrix.append(
                    deform_factor * simu.get_results_displacement_matrix()
                )
                list_nodes_values_n.append(
                    simu.get_result(result).reshape(simu.mesh.num_nodes, -1)
                )

        if iterations.size > 1:
            list_displacement_matrix.append(list_displacement_matrix[0])
            list_nodes_values_n.append(list_nodes_values_n[0])
            if updated_mesh:
                list_mesh.append(list_mesh[0])

        dpn = list_nodes_values_n[0].shape[1]

        if dpn == 1:
            unknowns = [""]
        else:
            unknowns = [f"_{d}" for d in range(dpn)]

        # save each dofs
        for d in range(dpn):
            save_mesh(
                list_mesh if updated_mesh else static_mesh,
                folder,
                f"{result}{unknowns[d]}",
                list_displacement_matrix=list_displacement_matrix,
                list_nodes_values_n=[
                    nodes_values_n[:, d] for nodes_values_n in list_nodes_values_n
                ],
                plot_mesh=plot_mesh,
                fps=fps,
            )

        if dpn > 1:
            save_mesh(
                list_mesh if updated_mesh else static_mesh,
                folder,
                f"{result}_norm",
                list_displacement_matrix=list_displacement_matrix,
                list_nodes_values_n=list_nodes_values_n,
                plot_mesh=plot_mesh,
                fps=fps,
            )

    if open_web_browser:
        open_in_browser(folder)

    return folder


@mpi.rank0_only
@requires_pygltflib
def save_mesh(
    mesh: Mesh | list[Mesh],
    folder: str,
    name: str = "mesh",
    *,
    use_binary: bool | None = None,
    list_displacement_matrix: list[np.ndarray] | None = None,
    list_nodes_values_n: list[np.ndarray] | None = None,
    plot_mesh=False,
    cmap="jet",
    fps: int = 30,
) -> str:
    """Saves the mesh as glb file.

    Parameters
    ----------
    mesh : Mesh
        The mesh
    folder : str
        The directory where the results will be saved.
    name : str, optional
        The name of the glb file, without the extension, by default "mesh"
    use_binary : bool, optional
        Only glb is written: False raises ValueError, by default None
    list_displacement_matrix : list[np.ndarray], optional
        List of displacement matrix, by default None
    list_nodes_values_n : list[np.ndarray], optional
        List of node values for colors, by default None
    plot_mesh : bool, optional
        displays mesh, by default False
    cmap: str, optional
        the color map used near the figure, by default "jet" \n
        ["jet", "seismic", "binary", "viridis"] -> https://matplotlib.org/stable/tutorials/colors/colormaps.html
    fps : int, optional
        Frames per second, by default 30

    Returns
    -------
    str
        The path to the created glb file.
    """

    import pygltflib

    if use_binary is False:
        raise ValueError("Only binary glb files are written.")
    list_displacement_matrix = list_displacement_matrix or []
    list_nodes_values_n = list_nodes_values_n or []

    updated_mesh = isinstance(mesh, list)
    list_mesh = mesh if isinstance(mesh, list) else [mesh]
    mesh = list_mesh[0]

    assert mesh.dim >= 2

    # check list length
    num_displacements = len(list_displacement_matrix)
    num_values = len(list_nodes_values_n)
    if num_displacements > 0 and num_values > 0:
        assert num_displacements == num_values, (
            f"list_displacement_matrix and list_nodes_values_n must have the same length. "
            f"Got {num_displacements} and {num_values}"
        )
        if updated_mesh:
            assert num_displacements == len(list_mesh)
    num_iterations = int(np.max([num_displacements, num_values, 1]))

    # get list of nodes values
    if num_values > 0:
        list_nodes_values = _get_list_nodes_values(list_nodes_values_n)
        if updated_mesh:
            v_min = np.min([np.min(node_values) for node_values in list_nodes_values])
            v_max = np.max([np.max(node_values) for node_values in list_nodes_values])
        else:
            v_min, v_max = np.min(list_nodes_values), np.max(list_nodes_values)

        _save_colorbar(
            v_min=v_min,
            v_max=v_max,
            folder=folder,
            filename=f"colorbar_{name}",
            cmap=cmap,
        )

    Data._clear_all()

    # init list of gltf mesh
    list_gltf_meshes: list[pygltflib.Mesh] = [None] * num_iterations

    # animation
    if num_iterations > 1:
        # https://gltf-tutorial.readthedocs.io/en/latest/gltfTutorial_007_Animations/#step
        times = np.array([i / fps for i in range(num_iterations)], dtype=float)
        data_times = Data(times, times.size, Type.SCALAR, Component.FLOAT)
        samplers: list[pygltflib.Sampler] = []
        channels: list[pygltflib.AnimationChannel] = []

    for i in range(num_iterations):
        if updated_mesh:
            mesh = list_mesh[i]

        if updated_mesh or i == 0:
            # get triangles connectivity
            triangles = np.concatenate(
                [
                    group_elem.connect[:, group_elem.triangles].reshape(-1, 3)
                    for group_elem in mesh.get_list_group_elem(2)
                ],
                axis=0,
            )
            data_triangles = Data(
                triangles.ravel(),
                triangles.size,
                Type.SCALAR,
                Component.UNSIGNED_INT,
                Target.ELEMENT_ARRAY_BUFFER,
            )

            # get default colors
            default_colors = (
                np.ones((mesh.num_nodes, 3)) * 0.5
            )  # Default grey (normalized 0-1)
            data_default_colors = Data(
                default_colors,
                mesh.num_nodes,
                Type.VEC3,
                Component.FLOAT,
                Target.ARRAY_BUFFER,
            )

            if plot_mesh:
                # get list_lines
                list_lines: list[np.ndarray] = []
                for group_elem in mesh.get_list_group_elem(2):
                    segments = group_elem.segments
                    if segments.shape[1] > 2:
                        repeats = [2] * segments.shape[1]
                        repeats[0] = 1
                        repeats[-1] = 1
                        segments = np.repeat(segments, repeats, axis=1)
                    lines = group_elem.connect[:, segments].reshape(-1, 2)
                    list_lines.append(lines)

                # get lines
                lines = np.concatenate(list_lines, axis=0)
                data_lines = Data(
                    lines.ravel(),
                    lines.size,
                    Type.SCALAR,
                    Component.UNSIGNED_INT,
                    Target.ELEMENT_ARRAY_BUFFER,
                )

                # get default colors
                black_colors = np.zeros((mesh.num_nodes, 3))
                data_black_colors = Data(
                    black_colors,
                    mesh.num_nodes,
                    Type.VEC3,
                    Component.FLOAT,
                    Target.ARRAY_BUFFER,
                )

        # get mesh coordinates
        coords = mesh.coord
        if num_displacements > 0:
            coords += list_displacement_matrix[i]
        data_coords = Data(
            coords,
            mesh.num_nodes,
            Type.VEC3,
            Component.FLOAT,
            Target.ARRAY_BUFFER,
        )

        # get colors
        if num_values > 0:
            colors = _get_colors_for_values(
                list_nodes_values[i], v_max=v_max, v_min=v_min, cmap=cmap
            )
            data_colors = Data(
                colors, mesh.num_nodes, Type.VEC3, Component.FLOAT, Target.ARRAY_BUFFER
            )
        else:
            data_colors = data_default_colors

        # primitives
        primitives = [
            pygltflib.Primitive(
                attributes={
                    "POSITION": data_coords._accessors_index[0],
                    "COLOR_0": data_colors._accessors_index[0],
                },
                indices=data_triangles._accessors_index[0],
                material=0,
            )
        ]
        if plot_mesh:
            primitives.append(
                pygltflib.Primitive(
                    attributes={
                        "POSITION": data_coords._accessors_index[0],
                        "COLOR_0": data_black_colors._accessors_index[0],
                    },
                    indices=data_lines._accessors_index[0],
                    mode=1,  # line mode
                    material=0,
                )
            )

        # mesh
        gltf_mesh = pygltflib.Mesh(primitives=primitives)
        list_gltf_meshes[i] = gltf_mesh

        # animation
        if num_iterations > 1:
            option = "scale"
            scales = np.zeros((num_iterations, 3), dtype=float)
            scales[i] = 1.0

            # option = "translation"
            # scales = np.ones((num_iterations, 3), dtype=float) * 4
            # scales[i] = 0.0

            data_scales = Data(scales, num_iterations, Type.VEC3, Component.FLOAT)

            # option = "weights" # raise ANIMATION_CHANNEL_TARGET_NODE_WEIGHTS_NO_MORPHS error
            # scales = np.eye(num_iterations)
            # data_scales = Data(scales.ravel(), scales.size, Type.SCALAR, Component.FLOAT)

            samplers.append(
                pygltflib.AnimationSampler(
                    input=data_times._accessors_index[0],
                    output=data_scales._accessors_index[0],
                    interpolation=pygltflib.ANIM_STEP,
                    # interpolation=pygltflib.ANIM_LINEAR,
                    # interpolation=pygltflib.ANIM_CUBICSPLINE,
                )
            )

            channels.append(
                pygltflib.AnimationChannel(
                    sampler=i, target={"node": i, "path": option}
                )
            )

    # create gltf object
    gltf = pygltflib.GLTF2()
    buffer_data = b"".join(data._buffer_data for data in Data._get_list_data())
    gltf.buffers.append(pygltflib.Buffer(byteLength=len(buffer_data)))
    gltf.set_binary_blob(buffer_data)

    # material
    material = pygltflib.Material()
    material.doubleSided = True  # visible surface on both sides
    gltf.materials.append(material)

    # add buffer views and accessors
    for data in Data._get_list_data():
        gltf.bufferViews.extend(data._buffer_views)
        gltf.accessors.extend(data._accessors)

    # add mesh
    gltf.meshes = list_gltf_meshes

    # add nodes + scence
    gltf.nodes.extend([pygltflib.Node(mesh=i) for i in range(num_iterations)])
    gltf.scenes.append(pygltflib.Scene(nodes=list(range(num_iterations))))
    gltf.scene = 0

    # animation
    if num_iterations > 1:
        anim = pygltflib.Animation(samplers=samplers, channels=channels)
        gltf.animations.append(anim)

    # save
    path = paths.join(folder, f"{name}.glb", mkdir=True)
    gltf.save_binary(path)

    return path


def _write_file(file: str, content: str) -> str:
    with open(file, "w", encoding="utf-8") as f:
        f.write(textwrap.dedent(content).strip())
    return file


def _create_model_viewer_folder(
    folder: str,
    use_animation: bool = False,
    use_colorbar: bool = False,
    use_model_selector: bool = False,
):

    assert paths.exists(folder)

    # -------------------- create reset.css --------------------
    _write_file(
        paths.join(folder, "reset.css"),
        """
        :not(:defined) > * {
            display: none;
        }

        html {
            height: 100%;
        }

        body {
            margin: 0;
            padding: 0;
            height: 100vh;
            overflow: hidden;
            background-color: rgb(255, 255, 255);
        }
        """,
    )

    # -------------------- create mode-viewer.css --------------------
    _write_file(
        paths.join(folder, "model-viewer.css"),
        """
        model-viewer {
            width: 100%;
            height: 100%;
            position: relative;
            background-color: rgb(255, 255, 255);
        }

        @keyframes circle {
            from { transform: translateX(-50%) rotate(0deg) translateX(50px) rotate(0deg); }
            to { transform: translateX(-50%) rotate(360deg) translateX(50px) rotate(-360deg); }
        }

        @keyframes elongate {
            from { transform: translateX(100px); }
            to { transform: translateX(-100px); }
        }

        model-viewer > #ar-prompt {
            position: absolute;
            left: 50%;
            bottom: 60px;
            animation: elongate 2s infinite ease-in-out alternate;
            display: none;
        }

        model-viewer[ar-status="session-started"] > #ar-prompt {
            display: block;
        }

        model-viewer > #ar-prompt > img {
            animation: circle 4s linear infinite;
        }
        """,
    )

    if use_animation:
        # -------------------- create animation.css --------------------
        _write_file(
            paths.join(folder, "animation.css"),
            """
            #autoplay-toggle {
                position: fixed;
                bottom: 5%;
                left: 5%;
                z-index: 10000;
                padding: 10px 20px;
                font-size: 16px;
                transform: translateY(-50%);
                cursor: pointer;
                background: rgba(255,255,255,0.9);
                border: 1px solid #ccc;
                border-radius: 5px;
                box-shadow: 0 2px 5px rgba(0,0,0,0.2);
            }

            #animation-slider {
                position: fixed;
                bottom: 5%;
                left: 50%;
                width: 40%;
                transform: translate(-50%, -50%);
                z-index: 10000;
                display: none;
            }
            """,
        )

        # -------------------- create animation.js --------------------
        _write_file(
            paths.join(folder, "animation.js"),
            """
            const modelSelector = document.getElementById('model-selector');
            const viewer = document.getElementById('model-viewer');
            const toggleBtn = document.getElementById('autoplay-toggle');
            const slider = document.getElementById('animation-slider');

            let playing = true;
            let sliderValue = 0;

            // ---------- Control time ----------

            function setCurrentTime()
            {
                if (viewer.duration) {
                    slider.value = sliderValue;
                    viewer.currentTime = sliderValue * viewer.duration;
                }
            }

            function saveCurrentTime()
            {
                if (viewer.duration) {
                    sliderValue =  viewer.currentTime / viewer.duration;
                }
            }

            // ---------- Animation controls ----------
            function setAnimationControls()
            {
                if (viewer.availableAnimations && viewer.availableAnimations.length > 0) {
                    // Animation available
                    if (playing)
                    {
                        viewer.setAttribute('autoplay', '');
                        viewer.removeAttribute('animation-controls');
                        viewer.play();

                        slider.style.display = 'none';
                        toggleBtn.textContent = '⏸';
                    }
                    else
                    {
                        viewer.removeAttribute('autoplay');
                        viewer.setAttribute('animation-controls', '');
                        viewer.pause();

                        slider.style.display = 'block';
                        toggleBtn.textContent = '▶';
                    }
                    setCurrentTime();
                } else {
                    // No animation - hides controls
                    toggleBtn.style.display = 'none';
                    slider.style.display = 'none';
                }
            }

            viewer.addEventListener('load', () => {
                setAnimationControls();
            });

            // ---------- Playing toggle ----------
            toggleBtn.addEventListener('click', () => {
                saveCurrentTime();
                playing = !playing;
                setAnimationControls();
            });

            // ---------- Slider control ----------
            slider.addEventListener('input', (e) => {
                sliderValue = parseFloat(e.target.value);
                if (viewer.duration) {
                    viewer.currentTime = sliderValue * viewer.duration;
                }
            });

            if (modelSelector) {
                modelSelector.addEventListener('change', () => {
                    saveCurrentTime();
                });
            }
            """,
        )

    if use_colorbar:
        # -------------------- create colorbar.css --------------------
        _write_file(
            paths.join(folder, "colorbar.css"),
            """
            .colorbar-overlay {
                position: fixed;
                right: 20px;
                top: 50%;
                transform: translateY(-50%);
                z-index: 9999;
                pointer-events: none;
            }

            .colorbar-overlay img {
                height: 400px;
                width: auto;
                display: block;
                filter: drop-shadow(0 2px 4px rgba(0,0,0,0.3));
            }
            """,
        )

    if use_model_selector:
        # -------------------- create model-selector.css --------------------
        _write_file(
            paths.join(folder, "model-selector.css"),
            """
            #model-selector {
                position: fixed;
                bottom: 5%;
                right: 5%;
                z-index: 10000;
                padding: 10px 20px;
                font-size: 16px;
                transform: translateY(-50%);
                cursor: pointer;
                min-width: 150px;
                background: rgba(255,255,255,0.9);
                border: 1px solid #ccc;
                border-radius: 5px;
                box-shadow: 0 2px 5px rgba(0,0,0,0.2);
            }
            """,
        )

        # -------------------- create model-selector.js --------------------
        _write_file(
            paths.join(folder, "model-selector.js"),
            """
            document.addEventListener('DOMContentLoaded', function() {
                const modelSelector = document.getElementById('model-selector');
                const modelViewer = document.getElementById('model-viewer');
                const colorbarImg = document.getElementById('colorbar');

                modelSelector.addEventListener('change', function(event) {
                    const selectedOption = event.target.options[event.target.selectedIndex];

                    modelViewer.src = selectedOption.value;
                    colorbarImg.src = selectedOption.dataset.colorbar;
                });
            });
            """,
        )


@mpi.rank0_only
def create_html(
    path: str,
    model_viewer_dir: str = None,
    default_result: str = None,
    allow_model_selector_button=True,
    allow_animation_button=True,
    allow_colorbar=True,
):

    import pygltflib

    is_dir = os.path.isdir(path)

    folder = path if is_dir else paths.dirname(path)
    filename = Path(path).stem

    # ---------- get glb files ----------
    extensions = (".glb", "gltf")
    list_glb_file = [file for file in os.listdir(folder) if file.endswith(extensions)]
    list_glb_file.sort()
    if len(list_glb_file) == 0:
        raise FileExistsError(
            f"No glb or gltf files were detected in the {folder} folder."
        )
    list_glb = [
        pygltflib.GLTF2().load(paths.join(folder, file)) for file in list_glb_file
    ]
    num_glb_files = len(list_glb)
    use_model_selector = allow_model_selector_button and is_dir and num_glb_files > 1

    # get default glb
    if default_result is None:
        default_index = 0 if is_dir else list_glb_file.index(Path(path).name)
    else:
        default_index = [
            i
            for i, glb_file in enumerate(list_glb_file)
            if glb_file.startswith(default_result)
        ][0]

    # check if there is animation
    use_animation = allow_animation_button and (
        np.any([len(glb.animations) > 0 for glb in list_glb])
        if is_dir
        else len(list_glb[default_index].animations) > 0
    )

    # ---------- get colorbars ----------
    list_colorbar = [file for file in os.listdir(folder) if file.startswith("colorbar")]
    list_colorbar.sort()
    use_colorbar = allow_colorbar and len(list_colorbar) == num_glb_files

    # ---------- get model viewer directory ----------
    if model_viewer_dir is None:
        model_viewer_dir = paths.join(folder, "model-viewer")
        os.makedirs(model_viewer_dir, exist_ok=True)
        _create_model_viewer_folder(
            model_viewer_dir,
            use_animation=use_animation,
            use_colorbar=use_colorbar,
            use_model_selector=use_model_selector,
        )
    else:
        assert paths.exists(model_viewer_dir)

    html_file = paths.join(folder, f"{filename}.html")
    # get relative path to model-viewer editor from html file
    relative_model_viewer_dir = os.path.relpath(
        model_viewer_dir, start=paths.dirname(html_file)
    )

    # ---------- start html with head contents ----------
    content = f"""
    <!doctype html>
<html lang="en">
    <head>
        <title>&lt;model-viewer&gt; with colorbar</title>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <link rel="stylesheet" href="{relative_model_viewer_dir}/reset.css">
        <link rel="stylesheet" href="{relative_model_viewer_dir}/model-viewer.css">
    """

    if use_model_selector:
        content += f"""\t<link rel="stylesheet" href="{relative_model_viewer_dir}/model-selector.css">"""

    if use_animation:
        content += f"""\t<link rel="stylesheet" href="{relative_model_viewer_dir}/animation.css">"""

    if use_colorbar:
        content += f"""\t<link rel="stylesheet" href="{relative_model_viewer_dir}/colorbar.css">"""

    # ---------- start body with model-viewer ----------
    content += f"""
    </head>
    <body>

        <!-- model-viewer -->
        <model-viewer
            id="model-viewer"
            src="{list_glb_file[default_index]}"
            camera-controls 
            tone-mapping="neutral"
            shadow-intensity="1"
            autoplay
            animation-name="*">
        </model-viewer>
        <script type="module" src="https://ajax.googleapis.com/ajax/libs/model-viewer/4.0.0/model-viewer.min.js"></script>
    """

    # ---------- add model-selector ----------
    if use_model_selector:
        content += """\n\t\t<!-- model-selector -->\n\t\t<select id="model-selector">"""

        for i, glb_file in enumerate(list_glb_file):
            name = glb_file.split(".")[0]
            tabs = "\t" * 3
            selected = "selected" if i == default_index else ""
            if use_colorbar:
                colorbar = list_colorbar[i]
                content += f"""\n{tabs}<option value="{glb_file}" data-colorbar="{colorbar}" {selected}>{name}</option>"""
            else:
                content += (
                    f"""\n{tabs}<option value="{glb_file}" {selected}>{name}</option>"""
                )

        content += f"""
        </select>
        <script src="{relative_model_viewer_dir}/model-selector.js"></script>
        """

    # ---------- add colorbar ----------
    if use_colorbar:
        content += f"""
        <!-- colorbar -->
        <div class="colorbar-overlay img">
            <img id="colorbar" src="{list_colorbar[default_index]}" alt="Colorbar">
        </div>
        """

    # ---------- add animation ----------
    if use_animation:
        content += f"""
        <!-- animations -->
        <button id="autoplay-toggle">⏸ Autoplay ON</button>
        <input
            id="animation-slider"
            type="range"
            min="0"
            max="1"
            step="0.001"
            value="0"
            style="display: none;"
        >
        <script src="{relative_model_viewer_dir}/animation.js"></script>
        """

    # ---------- end body and html file ----------
    content += """
    </body>
</html>
    """

    # write the html file
    _write_file(html_file, content)

    return html_file, model_viewer_dir


@mpi.rank0_only
def open_in_browser(path: str):
    """
    Opens the specified file or directory in the default web browser.

    Parameters
    ----------
    path : str
        Path to a glb/gltf file or a directory containing glb/gltf files.
    """

    html_file, model_viewer_dir = create_html(path)  # type: ignore [misc]

    # define http root
    http_root = os.path.commonpath([html_file, model_viewer_dir])
    os.chdir(http_root)

    # Create local http server
    server = http.server.ThreadingHTTPServer(
        ("localhost", 0),  # local server with available port
        http.server.SimpleHTTPRequestHandler,  # Convert a file system folder into a minimal HTTP server.
    )
    port = server.server_address[1]

    # The thread allows: active server + continuous script
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    # daemon=True means: if the main program terminates the server dies automatically
    thread.start()

    # open in web browser
    relative_html_file = os.path.relpath(html_file, start=http_root)
    webbrowser.open(f"http://localhost:{port}/{relative_html_file}")

    thread.join()  # prevents the server from shutting down at the end of the script
