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
from ._utils import _Check_gathered, _Init_obj, _Sampled_iterations
from ._colors import _Get_colors_for_values, _Save_colorbar
from .PyVista import Surface_reconstruction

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


def _get_list_nodesValues(list_nodesValues_n: list[np.ndarray]):

    assert isinstance(list_nodesValues_n, list)
    assert isinstance(list_nodesValues_n[0], np.ndarray)

    ndim = list_nodesValues_n[0].ndim
    if ndim == 1:
        list_nodesValues = list_nodesValues_n
    elif ndim == 2:
        list_nodesValues = [
            np.linalg.norm(nodesValues_n, axis=1)
            for nodesValues_n in list_nodesValues_n
        ]
    else:
        raise NotImplementedError(f"Not implemented for ndim={ndim}.")

    return list_nodesValues


# --------------------------------------------
# Classes and functions
# --------------------------------------------


class Data:
    """Data class used to generate gltf data and save offset, bufferViews and accesors."""

    __offset = 0
    __NbufferViews = 0
    __Naccessors = 0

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
            bufferData = self.__get_buffer_data(data)
            byteLength = len(bufferData)

            bufferViews = [
                pygltflib.BufferView(
                    buffer=0,
                    byteOffset=Data.__offset,
                    byteLength=byteLength,
                    target=target,
                )
            ]
            Data.__offset += byteLength

            self._bufferViews_index = [Data.__NbufferViews]

            list_min, list_max = list(map(list, zip(self.__get_list_min_max(data))))

        elif isinstance(data, list):
            bufferData = b"".join(
                self.__get_buffer_data(np.asarray(value)) for value in data
            )
            byteLength = len(self.__get_buffer_data(np.asarray(data[0])))

            Ndata = len(data)

            offsets = [Data.__offset + i * byteLength for i in range(Ndata + 1)]

            bufferViews = [
                pygltflib.BufferView(
                    buffer=0,
                    byteOffset=offset,
                    byteLength=byteLength,
                    target=target,
                )
                for offset in offsets[:-1]
            ]
            Data.__offset = offsets[-1]

            self._bufferViews_index = [Data.__NbufferViews + i for i in range(Ndata)]

            list_min, list_max = list(
                map(list, zip(*[self.__get_list_min_max(values) for values in data]))
            )

        else:
            raise TypeError

        # update NbufferViews
        Data.__NbufferViews = self._bufferViews_index[-1] + 1

        self._bufferData = bufferData
        self._bufferViews: list[pygltflib.BufferView] = bufferViews

        # get accessors (linked to buffer views)
        self._accessors: list[pygltflib.Accessor] = [
            pygltflib.Accessor(
                bufferView=bufferView,
                componentType=self._component.value,
                count=self._count,
                type=self._type.value,
                max=list_max[i],
                min=list_min[i],
            )
            for i, bufferView in enumerate(self._bufferViews_index)
        ]
        # get accessors index
        self._accessors_index = [
            Data.__Naccessors + i for i in range(len(self._accessors))
        ]
        # update Naccessors
        Data.__Naccessors = self._accessors_index[-1] + 1

    @classmethod
    def _Get_list_data(cls) -> list[Data]:
        """Returns list of Data."""
        return cls.__list_data

    @classmethod
    def _Clear_All(cls) -> None:
        """Resets all class data."""
        cls.__offset = 0
        cls.__NbufferViews = 0
        cls.__Naccessors = 0
        cls.__list_data = []

    def __get_list_min_max(self, data: np.ndarray):
        """Returns list_min, list_max"""

        assert isinstance(data, np.ndarray)

        usedType = float if self._component is Component.FLOAT else int

        if data.ndim == 1:
            list_max = [usedType(data.max(0))]
            list_min = [usedType(data.min(0))]
        elif data.ndim == 2:
            list_max = [usedType(value) for value in data.max(0)]
            list_min = [usedType(value) for value in data.min(0)]
        else:
            raise ValueError

        return list_min, list_max

    def __get_buffer_data(self, data: np.ndarray):
        """Returns buffer data with struct.pack."""

        # return data.tobytes() does not work !
        # return data.reshape(self._count, -1).tobytes() does not work !

        structType = getattr(StructFormat, self._component.name).value

        assert isinstance(data, np.ndarray)

        if data.ndim == 1:
            bufferData = b"".join(struct.pack(structType, value) for value in data)
        elif data.ndim == 2:
            types = structType * data.shape[1]
            bufferData = b"".join(struct.pack(types, *value) for value in data)
        else:
            raise ValueError

        return bufferData


@mpi.rank0_only
@requires_pygltflib
def Save_simu(
    simu: _Simu,
    folder: str,
    N: int = 200,
    *,
    results: Sequence[str] = (),
    deformFactor=1.0,
    plotMesh=False,
    fps: int = 30,
    openWebBrowser=False,
) -> str | None:
    """Saves the simulation as glb files, one per result component.

    Parameters
    ----------
    simu : _Simu
        simulation
    folder : str
        folder where you want to save the glb files
    N : int, optional
        Maximal number of iterations displayed, by default 200
    results : Sequence[str], optional
        results that you want to plot, by default ()
    deformFactor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 1.0
    plotMesh : bool, optional
        displays mesh, by default False
    fps : int, optional
        Frames per second, by default 30
    openWebBrowser : bool, optional
        open in the generated files in your web browser, by default False

    Returns
    -------
    str | None
        The folder holding the glb files, None if `simu` is not a simulation.
    """

    simu, mesh, _, _ = _Init_obj(simu)  # type: ignore [assignment]

    if simu is None:
        terminal.print_error("Must give a simulation.")
        return None

    _Check_gathered(simu, "GLTF.Save_simu")

    updatedMesh = simu.num_meshes > 1
    reconstructSurface = len(mesh.get_list_group_elem(2)) == 0
    if not updatedMesh:
        staticMesh = Surface_reconstruction(mesh) if reconstructSurface else mesh
    Niter = simu.num_iterations
    iterations = _Sampled_iterations(Niter, N)

    for result in results:
        # init list
        list_displacementMatrix: list[np.ndarray] = []
        list_nodesValues_n: list[np.ndarray] = []
        list_mesh: list[Mesh] = []

        # get values
        with simu._iter_visit():
            for iter in iterations:
                simu.set_iter(iter)
                if updatedMesh:
                    list_mesh.append(
                        Surface_reconstruction(simu.mesh)
                        if reconstructSurface
                        else simu.mesh
                    )
                list_displacementMatrix.append(
                    deformFactor * simu.results_displacement_matrix()
                )
                list_nodesValues_n.append(
                    simu.result(result).reshape(simu.mesh.num_nodes, -1)
                )

        if iterations.size > 1:
            list_displacementMatrix.append(list_displacementMatrix[0])
            list_nodesValues_n.append(list_nodesValues_n[0])
            if updatedMesh:
                list_mesh.append(list_mesh[0])

        dof_n = list_nodesValues_n[0].shape[1]

        if dof_n == 1:
            unknowns = [""]
        else:
            unknowns = [f"_{d}" for d in range(dof_n)]

        # save each dofs
        for d in range(dof_n):
            Save_mesh(
                list_mesh if updatedMesh else staticMesh,
                folder,
                f"{result}{unknowns[d]}",
                list_displacementMatrix=list_displacementMatrix,
                list_nodesValues_n=[
                    nodesValues_n[:, d] for nodesValues_n in list_nodesValues_n
                ],
                plotMesh=plotMesh,
                fps=fps,
            )

        if dof_n > 1:
            Save_mesh(
                list_mesh if updatedMesh else staticMesh,
                folder,
                f"{result}_norm",
                list_displacementMatrix=list_displacementMatrix,
                list_nodesValues_n=list_nodesValues_n,
                plotMesh=plotMesh,
                fps=fps,
            )

    if openWebBrowser:
        Open(folder)

    return folder


@mpi.rank0_only
@requires_pygltflib
def Save_mesh(
    mesh: Mesh | list[Mesh],
    folder: str,
    name: str = "mesh",
    *,
    useBinary: bool | None = None,
    list_displacementMatrix: list[np.ndarray] | None = None,
    list_nodesValues_n: list[np.ndarray] | None = None,
    plotMesh=False,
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
    useBinary : bool, optional
        Only glb is written: False raises ValueError, by default None
    list_displacementMatrix : list[np.ndarray], optional
        List of displacement matrix, by default None
    list_nodesValues_n : list[np.ndarray], optional
        List of node values for colors, by default None
    plotMesh : bool, optional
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

    if useBinary is False:
        raise ValueError("Only binary glb files are written.")
    list_displacementMatrix = list_displacementMatrix or []
    list_nodesValues_n = list_nodesValues_n or []

    updatedMesh = isinstance(mesh, list)
    list_mesh = mesh if isinstance(mesh, list) else [mesh]
    mesh = list_mesh[0]

    assert mesh.dim >= 2

    # check list length
    Ndisplacement = len(list_displacementMatrix)
    Nvalues = len(list_nodesValues_n)
    if Ndisplacement > 0 and Nvalues > 0:
        assert Ndisplacement == Nvalues, (
            f"list_displacementMatrix and list_nodesValues_n must have the same length. "
            f"Got {Ndisplacement} and {Nvalues}"
        )
        if updatedMesh:
            assert Ndisplacement == len(list_mesh)
    Niter = int(np.max([Ndisplacement, Nvalues, 1]))

    # get list of nodes values
    if Nvalues > 0:
        list_nodesValues = _get_list_nodesValues(list_nodesValues_n)
        if updatedMesh:
            vMin = np.min([np.min(nodeValues) for nodeValues in list_nodesValues])
            vMax = np.max([np.max(nodeValues) for nodeValues in list_nodesValues])
        else:
            vMin, vMax = np.min(list_nodesValues), np.max(list_nodesValues)

        _Save_colorbar(
            vMin=vMin,
            vMax=vMax,
            folder=folder,
            filename=f"colorbar_{name}",
            cmap=cmap,
        )

    Data._Clear_All()

    # init list of gltf mesh
    list_gltfMeshes: list[pygltflib.Mesh] = [None] * Niter

    # animation
    if Niter > 1:
        # https://gltf-tutorial.readthedocs.io/en/latest/gltfTutorial_007_Animations/#step
        times = np.array([i / fps for i in range(Niter)], dtype=float)
        data_times = Data(times, times.size, Type.SCALAR, Component.FLOAT)
        samplers: list[pygltflib.Sampler] = []
        channels: list[pygltflib.AnimationChannel] = []

    for i in range(Niter):
        if updatedMesh:
            mesh = list_mesh[i]

        if updatedMesh or i == 0:
            # get triangles connectivity
            triangles = np.concatenate(
                [
                    groupElem.connect[:, groupElem.triangles].reshape(-1, 3)
                    for groupElem in mesh.get_list_group_elem(2)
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
            defaultColors = (
                np.ones((mesh.num_nodes, 3)) * 0.5
            )  # Default grey (normalized 0-1)
            data_defaultColors = Data(
                defaultColors,
                mesh.num_nodes,
                Type.VEC3,
                Component.FLOAT,
                Target.ARRAY_BUFFER,
            )

            if plotMesh:
                # get list_lines
                list_lines: list[np.ndarray] = []
                for groupElem in mesh.get_list_group_elem(2):
                    segments = groupElem.segments
                    if segments.shape[1] > 2:
                        repeats = [2] * segments.shape[1]
                        repeats[0] = 1
                        repeats[-1] = 1
                        segments = np.repeat(segments, repeats, axis=1)
                    lines = groupElem.connect[:, segments].reshape(-1, 2)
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
                blackColors = np.zeros((mesh.num_nodes, 3))
                data_blackColors = Data(
                    blackColors,
                    mesh.num_nodes,
                    Type.VEC3,
                    Component.FLOAT,
                    Target.ARRAY_BUFFER,
                )

        # get mesh coordinates
        coords = mesh.coord
        if Ndisplacement > 0:
            coords += list_displacementMatrix[i]
        data_coords = Data(
            coords,
            mesh.num_nodes,
            Type.VEC3,
            Component.FLOAT,
            Target.ARRAY_BUFFER,
        )

        # get colors
        if Nvalues > 0:
            colors = _Get_colors_for_values(
                list_nodesValues[i], vMax=vMax, vMin=vMin, cmap=cmap
            )
            data_colors = Data(
                colors, mesh.num_nodes, Type.VEC3, Component.FLOAT, Target.ARRAY_BUFFER
            )
        else:
            data_colors = data_defaultColors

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
        if plotMesh:
            primitives.append(
                pygltflib.Primitive(
                    attributes={
                        "POSITION": data_coords._accessors_index[0],
                        "COLOR_0": data_blackColors._accessors_index[0],
                    },
                    indices=data_lines._accessors_index[0],
                    mode=1,  # line mode
                    material=0,
                )
            )

        # mesh
        gltfMesh = pygltflib.Mesh(primitives=primitives)
        list_gltfMeshes[i] = gltfMesh

        # animation
        if Niter > 1:
            option = "scale"
            scales = np.zeros((Niter, 3), dtype=float)
            scales[i] = 1.0

            # option = "translation"
            # scales = np.ones((Niter, 3), dtype=float) * 4
            # scales[i] = 0.0

            data_scales = Data(scales, Niter, Type.VEC3, Component.FLOAT)

            # option = "weights" # raise ANIMATION_CHANNEL_TARGET_NODE_WEIGHTS_NO_MORPHS error
            # scales = np.eye(Niter)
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
    bufferData = b"".join(data._bufferData for data in Data._Get_list_data())
    gltf.buffers.append(pygltflib.Buffer(byteLength=len(bufferData)))
    gltf.set_binary_blob(bufferData)

    # material
    material = pygltflib.Material()
    material.doubleSided = True  # visible surface on both sides
    gltf.materials.append(material)

    # add buffer views and accessors
    for data in Data._Get_list_data():
        gltf.bufferViews.extend(data._bufferViews)
        gltf.accessors.extend(data._accessors)

    # add mesh
    gltf.meshes = list_gltfMeshes

    # add nodes + scence
    gltf.nodes.extend([pygltflib.Node(mesh=i) for i in range(Niter)])
    gltf.scenes.append(pygltflib.Scene(nodes=list(range(Niter))))
    gltf.scene = 0

    # animation
    if Niter > 1:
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


def _Create_modelViewer_folder(
    folder: str,
    useAnimation: bool = False,
    useColorbar: bool = False,
    useModelSelector: bool = False,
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

    if useAnimation:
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

    if useColorbar:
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

    if useModelSelector:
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
def Create_html(
    path: str,
    modelViewerDir: str = None,
    defaultResult: str = None,
    allowModelSelectorButton=True,
    allowAninationButton=True,
    allowColorbar=True,
):

    import pygltflib

    isDir = os.path.isdir(path)

    folder = path if isDir else paths.dirname(path)
    filename = Path(path).stem

    # ---------- get glb files ----------
    extensions = (".glb", "gltf")
    list_glbFile = [file for file in os.listdir(folder) if file.endswith(extensions)]
    list_glbFile.sort()
    if len(list_glbFile) == 0:
        raise FileExistsError(
            f"No glb or gltf files were detected in the {folder} folder."
        )
    list_glb = [
        pygltflib.GLTF2().load(paths.join(folder, file)) for file in list_glbFile
    ]
    NglbFile = len(list_glb)
    useModelSelector = allowModelSelectorButton and isDir and NglbFile > 1

    # get default glb
    if defaultResult is None:
        defaultIndex = 0 if isDir else list_glbFile.index(Path(path).name)
    else:
        defaultIndex = [
            i
            for i, glbFile in enumerate(list_glbFile)
            if glbFile.startswith(defaultResult)
        ][0]

    # check if there is animation
    useAnination = allowAninationButton and (
        np.any([len(glb.animations) > 0 for glb in list_glb])
        if isDir
        else len(list_glb[defaultIndex].animations) > 0
    )

    # ---------- get colorbars ----------
    list_colorbar = [file for file in os.listdir(folder) if file.startswith("colorbar")]
    list_colorbar.sort()
    useColorbar = allowColorbar and len(list_colorbar) == NglbFile

    # ---------- get model viewer directory ----------
    if modelViewerDir is None:
        modelViewerDir = paths.join(folder, "model-viewer")
        os.makedirs(modelViewerDir, exist_ok=True)
        _Create_modelViewer_folder(
            modelViewerDir,
            useAnimation=useAnination,
            useColorbar=useColorbar,
            useModelSelector=useModelSelector,
        )
    else:
        assert paths.exists(modelViewerDir)

    htmlFile = paths.join(folder, f"{filename}.html")
    # get relative path to model-viewer editor from html file
    relativModelViewerDir = os.path.relpath(
        modelViewerDir, start=paths.dirname(htmlFile)
    )

    # ---------- start html with head contents ----------
    content = f"""
    <!doctype html>
<html lang="en">
    <head>
        <title>&lt;model-viewer&gt; with colorbar</title>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <link rel="stylesheet" href="{relativModelViewerDir}/reset.css">
        <link rel="stylesheet" href="{relativModelViewerDir}/model-viewer.css">
    """

    if useModelSelector:
        content += f"""\t<link rel="stylesheet" href="{relativModelViewerDir}/model-selector.css">"""

    if useAnination:
        content += f"""\t<link rel="stylesheet" href="{relativModelViewerDir}/animation.css">"""

    if useColorbar:
        content += (
            f"""\t<link rel="stylesheet" href="{relativModelViewerDir}/colorbar.css">"""
        )

    # ---------- start body with model-viewer ----------
    content += f"""
    </head>
    <body>

        <!-- model-viewer -->
        <model-viewer
            id="model-viewer"
            src="{list_glbFile[defaultIndex]}"
            camera-controls 
            tone-mapping="neutral"
            shadow-intensity="1"
            autoplay
            animation-name="*">
        </model-viewer>
        <script type="module" src="https://ajax.googleapis.com/ajax/libs/model-viewer/4.0.0/model-viewer.min.js"></script>
    """

    # ---------- add model-selector ----------
    if useModelSelector:
        content += """\n\t\t<!-- model-selector -->\n\t\t<select id="model-selector">"""

        for i, glbFile in enumerate(list_glbFile):
            name = glbFile.split(".")[0]
            tabs = "\t" * 3
            selected = "selected" if i == defaultIndex else ""
            if useColorbar:
                colorbar = list_colorbar[i]
                content += f"""\n{tabs}<option value="{glbFile}" data-colorbar="{colorbar}" {selected}>{name}</option>"""
            else:
                content += (
                    f"""\n{tabs}<option value="{glbFile}" {selected}>{name}</option>"""
                )

        content += f"""
        </select>
        <script src="{relativModelViewerDir}/model-selector.js"></script>
        """

    # ---------- add colorbar ----------
    if useColorbar:
        content += f"""
        <!-- colorbar -->
        <div class="colorbar-overlay img">
            <img id="colorbar" src="{list_colorbar[defaultIndex]}" alt="Colorbar">
        </div>
        """

    # ---------- add animation ----------
    if useAnination:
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
        <script src="{relativModelViewerDir}/animation.js"></script>
        """

    # ---------- end body and html file ----------
    content += """
    </body>
</html>
    """

    # write the html file
    _write_file(htmlFile, content)

    return htmlFile, modelViewerDir


@mpi.rank0_only
def Open(path: str):
    """
    Opens the specified file or directory in the default web browser.

    Parameters
    ----------
    path : str
        Path to a glb/gltf file or a directory containing glb/gltf files.
    """

    htmlFile, modelViewerDir = Create_html(path)  # type: ignore [misc]

    # define http root
    httpRoot = os.path.commonpath([htmlFile, modelViewerDir])
    os.chdir(httpRoot)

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
    relativHtmlFile = os.path.relpath(htmlFile, start=httpRoot)
    webbrowser.open(f"http://localhost:{port}/{relativHtmlFile}")

    thread.join()  # prevents the server from shutting down at the end of the script
