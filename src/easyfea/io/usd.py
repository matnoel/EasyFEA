# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module providing an interface with Universal Scene Description Format (USD) using usd-core (https://pypi.org/project/usd-core/)."""

from __future__ import annotations
from typing import TYPE_CHECKING, Sequence

import numpy as np

from ..utilities._requires import create_requires_decorator
from ..utilities import mpi
from ._utils import _check_gathered, _init_obj, _get_sampled_iterations
from ._colors import _get_colors_for_values, _save_colorbar
from .pyvista import reconstruct_surface as _reconstruct_surface
from .gltf import _get_list_nodes_values

from ..utilities import paths, terminal

if TYPE_CHECKING:
    from ..fem._mesh import Mesh
    from ..simulations import _Simu

requires_pxr = create_requires_decorator("pxr", libraries=["usd-core"])


@mpi.rank0_only
@requires_pxr
def save_simu(
    simu: _Simu,
    folder: str,
    num_samples: int = 50,
    *,
    results: Sequence[str] = (),
    deform_factor=1.0,
    plot_mesh=False,
    cmap: str = "jet",
    fps: int = 30,
    unit: float = 1.0,
    smooth_animation: bool = True,
) -> str | None:
    """Saves the simulation's results as usdz files, one per result component.

    Parameters
    ----------
    simu : _Simu
        simulation
    folder : str
        folder where you want to save the usdz files
    num_samples : int, optional
        Maximal number of iterations displayed, by default 50
    results : Sequence[str], optional
        results that you want to plot, by default ()
    deform_factor : float, optional
        Factor used to display the deformed solution (0 means no deformations), default 0.0
    plot_mesh : bool, optional
        If True, wrong camera zoom in Keynote.
        If False, good camera zoom in Keynote.
        Default False
    cmap: str, optional
        the color map used near the figure, by default "jet" \n
        ["jet", "seismic", "binary", "viridis"] -> https://matplotlib.org/stable/tutorials/colors/colormaps.html
    fps : int, optional
        Frames per second, by default 30
    unit: float, optional
        Meters per unit, by default 1.0
    smooth_animation: bool, optional
        If True, smooth interpolation on Preview but no animation on Keynote.
        If False, frame-by-frame animation on Previewer and Keynote.
        Default True.

    Returns
    -------
    str | None
        The folder holding the usdz files, None if `simu` is not a simulation.
    """

    simu, mesh, _, _ = _init_obj(simu)  # type: ignore [assignment]

    if simu is None:
        terminal.print_error("Must give a simulation.")
        return None

    _check_gathered(simu, "usd.save_simu")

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
                cmap=cmap,
                fps=fps,
                unit=unit,
                smooth_animation=smooth_animation,
            )

        if dpn > 1:
            save_mesh(
                list_mesh if updated_mesh else static_mesh,
                folder,
                f"{result}_norm",
                list_displacement_matrix=list_displacement_matrix,
                list_nodes_values_n=list_nodes_values_n,
                plot_mesh=plot_mesh,
                cmap=cmap,
                fps=fps,
                unit=unit,
                smooth_animation=smooth_animation,
            )

    return folder


def _get_triangles(mesh: Mesh) -> np.ndarray:
    return np.concatenate(
        [
            group_elem.connect[:, group_elem.triangles].reshape(-1, 3)
            for group_elem in mesh.get_list_group_elem(2)
        ],
        axis=0,
    )


def _get_lines(mesh: Mesh) -> np.ndarray:
    list_lines = []
    for group_elem in mesh.get_list_group_elem(2):
        segments = group_elem.segments
        if segments.shape[1] > 2:
            repeats = [2] * segments.shape[1]
            repeats[0] = 1
            repeats[-1] = 1
            segments = np.repeat(segments, repeats, axis=1)
        list_lines.append(group_elem.connect[:, segments].reshape(-1, 2))
    return np.concatenate(list_lines, axis=0)


@mpi.rank0_only
@requires_pxr
def save_mesh(
    mesh: Mesh | list[Mesh],
    folder: str,
    name: str = "mesh",
    *,
    use_binary: bool | None = None,
    list_displacement_matrix: list[np.ndarray] | None = None,
    list_nodes_values_n: list[np.ndarray] | None = None,
    plot_mesh=False,
    cmap: str = "jet",
    fps: int = 30,
    unit: float = 1.0,
    smooth_animation: bool = True,
) -> str:
    """Saves the mesh as usdz file.

    Parameters
    ----------
    mesh : Mesh
        The mesh
    folder : str
        The directory where the results will be saved.
    name : str, optional
        The name of the usdz file, without the extension, by default "mesh"
    use_binary : bool, optional
        usdz is binary only: False raises ValueError, by default None
    list_displacement_matrix : list[np.ndarray], optional
        List of displacement matrix, by default None
    list_nodes_values_n : list[np.ndarray], optional
        List of node values for colors, by default None
    plot_mesh : bool, optional
        If True, wrong camera zoom in Keynote.
        If False, good camera zoom in Keynote.
        Default False
    cmap: str, optional
        the color map used near the figure, by default "jet" \n
        ["jet", "seismic", "binary", "viridis"] -> https://matplotlib.org/stable/tutorials/colors/colormaps.htmlcmap: str, optional
    fps : int, optional
        Frames per second, by default 30
    unit: float, optional
        Meters per unit, by default 1.0
    smooth_animation: bool, optional
        If True, smooth interpolation in Preview but no animation in Keynote.
        If False, frame-by-frame animation in Preview and Keynote.
        Default True.

    Returns
    -------
    str
        The path to the created usdz file.
    """

    from pxr import Usd, UsdGeom, Gf, UsdUtils, Vt

    if use_binary is False:
        raise ValueError("usdz files are binary only.")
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
            v_min = np.min([np.min(v) for v in list_nodes_values])
            v_max = np.max([np.max(v) for v in list_nodes_values])
        else:
            v_min, v_max = np.min(list_nodes_values), np.max(list_nodes_values)
        _save_colorbar(
            v_min=v_min,
            v_max=v_max,
            folder=folder,
            filename=f"colorbar_{name}",
            cmap=cmap,
        )

    # init stage
    usdc_file = paths.join(folder, f"{name}.usdc")
    stage = Usd.Stage.CreateNew(usdc_file)
    stage.SetTimeCodesPerSecond(fps)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(num_iterations - 1 if num_iterations > 1 else 0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, unit)

    # get initial topology
    triangles = _get_triangles(mesh)
    default_colors = np.full((mesh.num_nodes, 3), 0.5, dtype=np.float32)
    if plot_mesh:
        lines = _get_lines(mesh)

    # ========== SMOOTH ANIMATION MODE ==========
    if smooth_animation:
        mesh_prim = UsdGeom.Mesh.Define(stage, "/Mesh")
        mesh_prim.CreateDoubleSidedAttr(True)

        # create time-sampled attributes for triangles
        face_count_attr = mesh_prim.CreateFaceVertexCountsAttr()
        face_index_attr = mesh_prim.CreateFaceVertexIndicesAttr()
        points_attr = mesh_prim.CreatePointsAttr()
        color_primvar = mesh_prim.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)

        # and for lines
        if plot_mesh:
            line_prim = UsdGeom.BasisCurves.Define(stage, "/Lines")
            line_prim.CreateTypeAttr(UsdGeom.Tokens.linear)
            line_prim.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
            # updatable attributes
            curve_count_attr = line_prim.CreateCurveVertexCountsAttr()
            line_points_attr = line_prim.CreatePointsAttr()
            line_color_primvar = line_prim.CreateDisplayColorPrimvar(
                UsdGeom.Tokens.uniform
            )
        else:
            mesh_prim.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)

        # set static topology if not updated
        if not updated_mesh:
            face_count_attr.Set(
                Vt.IntArray.FromNumpy(np.full(triangles.shape[0], 3, dtype=np.int32))
            )
            face_index_attr.Set(
                Vt.IntArray.FromNumpy(triangles.ravel().astype(np.int32))
            )
            if plot_mesh:
                curve_count_attr.Set(
                    Vt.IntArray.FromNumpy(np.full(lines.shape[0], 2, dtype=np.int32))
                )
                line_color_primvar.Set(
                    Vt.Vec3fArray.FromNumpy(
                        np.zeros((lines.shape[0], 3), dtype=np.float32)
                    )
                )

        for i in range(num_iterations):
            timecode = i if num_iterations > 1 else Usd.TimeCode.Default()

            if updated_mesh:
                mesh = list_mesh[i]
                # update topology
                triangles = _get_triangles(mesh)
                face_count_attr.Set(
                    Vt.IntArray.FromNumpy(
                        np.full(triangles.shape[0], 3, dtype=np.int32)
                    ),
                    timecode,
                )
                face_index_attr.Set(
                    Vt.IntArray.FromNumpy(triangles.ravel().astype(np.int32)), timecode
                )
                if plot_mesh:
                    lines = _get_lines(mesh)
                    curve_count_attr.Set(
                        Vt.IntArray.FromNumpy(
                            np.full(lines.shape[0], 2, dtype=np.int32)
                        ),
                        timecode,
                    )

            # update coordinates
            coords = mesh.coord.astype(np.float32).copy()
            if num_displacements > 0:
                coords += list_displacement_matrix[i].astype(np.float32)
            points_attr.Set(Vt.Vec3fArray.FromNumpy(coords), timecode)

            if plot_mesh:
                line_points_attr.Set(
                    Vt.Vec3fArray.FromNumpy(coords[lines].reshape(-1, 3)), timecode
                )
                if updated_mesh:
                    line_color_primvar.Set(
                        Vt.Vec3fArray.FromNumpy(
                            np.zeros((lines.shape[0], 3), dtype=np.float32)
                        ),
                        timecode,
                    )

            # colors
            if num_values > 0:
                colors = _get_colors_for_values(
                    list_nodes_values[i], v_max=v_max, v_min=v_min, cmap=cmap
                ).astype(np.float32)
            else:
                colors = np.full((mesh.num_nodes, 3), 0.5, dtype=np.float32)

            color_primvar.Set(Vt.Vec3fArray.FromNumpy(colors), timecode)

    # ========== SLIDESHOW ANIMATION MODE ==========
    else:
        for i in range(num_iterations):
            if updated_mesh:
                mesh = list_mesh[i]
                triangles = _get_triangles(mesh)
                default_colors = np.full((mesh.num_nodes, 3), 0.5, dtype=np.float32)
                if plot_mesh:
                    lines = _get_lines(mesh)

            # coordinates
            coords = mesh.coord.astype(np.float32)
            if num_displacements > 0:
                coords += list_displacement_matrix[i].astype(np.float32)

            # create frame
            xform = UsdGeom.Xform.Define(stage, f"/Frame_{i:03d}")

            mesh_prim = UsdGeom.Mesh.Define(stage, f"/Frame_{i:03d}/Mesh")
            mesh_prim.CreateDoubleSidedAttr(True)
            mesh_prim.CreateFaceVertexCountsAttr(
                Vt.IntArray.FromNumpy(np.full(triangles.shape[0], 3, dtype=np.int32))
            )
            mesh_prim.CreateFaceVertexIndicesAttr(
                Vt.IntArray.FromNumpy(triangles.ravel().astype(np.int32))
            )
            mesh_prim.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(coords))

            if plot_mesh:
                line_prim = UsdGeom.BasisCurves.Define(stage, f"/Frame_{i:03d}/Lines")
                line_prim.CreateTypeAttr(UsdGeom.Tokens.linear)
                line_prim.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
                line_prim.CreateCurveVertexCountsAttr(
                    Vt.IntArray.FromNumpy(np.full(lines.shape[0], 2, dtype=np.int32))
                )
                line_coords = coords[lines].reshape(-1, 3)
                line_prim.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(line_coords))
                line_prim.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform).Set(
                    Vt.Vec3fArray.FromNumpy(
                        np.zeros((lines.shape[0], 3), dtype=np.float32)
                    )
                )
            else:
                mesh_prim.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)

            # colors
            if num_values > 0:
                colors = _get_colors_for_values(
                    list_nodes_values[i], v_max=v_max, v_min=v_min, cmap=cmap
                ).astype(np.float32)
            else:
                colors = default_colors

            mesh_prim.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
                Vt.Vec3fArray.FromNumpy(colors)
            )

            # animate visibility via scale
            if num_iterations > 1:
                scale_op = xform.AddScaleOp()
                for f in range(num_iterations):
                    if f == i:
                        scale_op.Set(Gf.Vec3f(1, 1, 1), f)
                        scale_op.Set(Gf.Vec3f(1, 1, 1), f + 0.99999)
                    else:
                        scale_op.Set(Gf.Vec3f(0, 0, 0), f)
                        if f < num_iterations - 1:
                            scale_op.Set(Gf.Vec3f(0, 0, 0), f + 0.99999)

    stage.GetRootLayer().Save()

    usdz_file = paths.join(folder, f"{name}.usdz")
    UsdUtils.CreateNewUsdzPackage(usdc_file, usdz_file)

    return usdz_file
