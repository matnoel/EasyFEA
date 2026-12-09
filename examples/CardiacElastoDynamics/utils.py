"""Mesh / fibers / sheets for the cardiac benchmark — loading and analytic build.

This reproduces *Benchmark 1: monoventricular mechanics* (§3) of the cardiac elastodynamics benchmark, Comput. Methods Appl. Mech. Engrg.: https://www.sciencedirect.com/science/article/pii/S0045782524007394

Two fiber sources are supported (see :func:`Get_config`). ``"analytic"`` builds the fibers/sheets directly here (truncated-ellipsoid geometry + transmural Laplace problem) and needs no external data. ``"vtu"`` reads the ``mesh.msh`` / ``fiber.vtu`` / ``sheet.vtu`` files under ``data/``, generated with the ``cardiac_benchmark_toolkit`` (https://github.com/Reidmen/cardiac_benchmark_toolkit) — via the fork https://github.com/matnoel/cardiac_benchmark_toolkit (``morefem`` branch), which adds the export of the sheet field.
"""

from pathlib import Path
import os
from dataclasses import dataclass
from functools import partial
from typing import Literal

import numpy as np
from scipy.spatial import KDTree

try:
    import h5py
except ModuleNotFoundError as err:
    raise Exception("h5py must be installed!") from err
import meshio

from easyfea import (
    paths,
    MatrixType,
    Mesher,
    models,
    viz,
    simulations,
    time_schemes,
)
from easyfea.fem import ElemType, FeArray, Mesh, norm, normalize, operators
from easyfea.simulations import ProblemType, Term, UnknownValues
from easyfea.utilities import _params
from easyfea.utilities.mpi import COMM, RANK, SIZE
from easyfea.utilities._types import FloatArray, IntArray

RESULTS_DIR = paths.join(paths.dirname(), "results")

DATA_DIR = paths.join(paths.dirname(), "data")

# --------------------------------------------
# MonoVentricular
# --------------------------------------------


@dataclass(frozen=True)
class EllipsoidGeometry:
    """Truncated-ellipsoid geometry + fibre-angle parameters of the cardiac-mechanics benchmark. Ported from cardiac_benchmark_toolkit.data.DEFAULTS so EasyFEA can build the fibre/sheet fields analytically, without the FEniCS-generated `fiber.vtu` / `sheet.vtu`."""

    R_SHORT_ENDO: float = 0.025  # endocardial short-axis radius [m]
    R_SHORT_EPI: float = 0.035  # epicardial  short-axis radius [m]
    R_LONG_ENDO: float = 0.09  # endocardial long-axis  radius [m]
    R_LONG_EPI: float = 0.097  # epicardial  long-axis  radius [m]
    ALPHA_ENDO: float = -60.0  # fibre helix angle on endocardium [deg]
    ALPHA_EPI: float = +60.0  # fibre helix angle on epicardium  [deg]


ELLIPSOID = EllipsoidGeometry()


def __compute_transmural_distance(
    mesh: Mesh,
    endo_nodes: IntArray,
    epi_nodes: IntArray,
) -> FloatArray:
    """Solve the transmural Laplace problem `-div(grad t) = 0` with `t = 0` on the endocardium and `t = 1` on the epicardium. Returns the nodal field `t in [0, 1]` (shape `(nn,)`), the normalised wall coordinate that drives the fibre rotation. Posed as a steady heat-conduction problem (`k = 1`, `c = 0`, no source), so it reduces to the same Laplace operator as `transmural_distance_problem` in cardiac_benchmark_toolkit."""
    thermal_model = models.Thermal(k=1.0, c=0.0)
    simu = simulations.Thermal(mesh, thermal_model)
    simu.add_dirichlet(endo_nodes, [0.0], ["t"])
    simu.add_dirichlet(epi_nodes, [1.0], ["t"])
    return simu.solve()  # (nn,)


def __compute_fiber_directions(
    coord: FloatArray,
    td: FloatArray,
    geom: EllipsoidGeometry = ELLIPSOID,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Analytic fibre / sheet / sheet-normal triad at each node, vectorised over all nodes. Ported from the per-point `FiberExpression` / `SheetNormalExpression` / `SheetExpression` of cardiac_benchmark_toolkit; the local (e_u, e_v) frame comes from the derivative of the prolate-spheroidal parametrisation, the fibre is that frame rotated by the transmural-interpolated helix angle, the sheet-normal is `e_u x e_v`, and the sheet is `f0 x n0`.

    Works for any leading shape: pass nodal coordinates `(nn, 3)` with `td (nn,)`, or quadrature-point coordinates `(ne, nq, 3)` with `td (ne, nq)`.

    Parameters
    ----------
    coord : (..., 3) array — evaluation-point coordinates (nodes or quadrature points).
    td : (...) array — transmural distance in [0, 1] (0 = endo, 1 = epi), broadcasting with `coord[..., 0]`.

    Returns
    -------
    (f0, s0, n0) — each a `(..., 3)` unit-vector field (fibre, sheet, sheet-normal)."""

    x, y, z = coord[..., 0], coord[..., 1], coord[..., 2]

    # transmural interpolation of the ellipsoid radii
    r_s = geom.R_SHORT_ENDO + (geom.R_SHORT_EPI - geom.R_SHORT_ENDO) * td
    r_l = geom.R_LONG_ENDO + (geom.R_LONG_EPI - geom.R_LONG_ENDO) * td

    # prolate-spheroidal-like angles (u, v) from the Cartesian coordinates
    u = np.arctan2(np.sqrt(y * y + z * z) / r_s, x / r_l)
    v = np.where(u < 1e-7, 0.0, np.pi - np.arctan2(z, -y))

    cos_u, sin_u = np.cos(u), np.sin(u)
    cos_v, sin_v = np.cos(v), np.sin(v)

    # columns e_u, e_v of the derivative matrix D(e_t, e_u, e_v); e_t (first column) is unused
    e_u = np.stack([-r_l * sin_u, r_s * cos_u * cos_v, r_s * cos_u * sin_v], axis=-1)
    e_v = np.stack(
        [np.zeros_like(u), -r_s * sin_u * sin_v, r_s * sin_u * cos_v], axis=-1
    )
    e_u /= np.linalg.norm(e_u, axis=-1, keepdims=True)
    e_v /= np.linalg.norm(e_v, axis=-1, keepdims=True)

    # rotate (e_u, e_v) by the transmural-interpolated helix angle to get the fibre
    alpha = (geom.ALPHA_ENDO + (geom.ALPHA_EPI - geom.ALPHA_ENDO) * td) * np.pi / 180
    f0 = np.sin(alpha)[..., None] * e_u + np.cos(alpha)[..., None] * e_v

    n0 = np.cross(e_u, e_v)
    n0 /= np.linalg.norm(n0, axis=-1, keepdims=True)

    s0 = np.cross(f0, n0)
    s0 /= np.linalg.norm(s0, axis=-1, keepdims=True)

    return f0, s0, n0


def _get_rule(mesh: Mesh, matrix_type: MatrixType) -> MatrixType:
    """Rule the displacement integrates `matrix_type` at on the volume group (rigi, P2 on TETRA4: TETRA10's 4 points), valid on the geometry too: fibres sampled at it land on the term's points."""
    space = mesh._get_function_space(simulations.Hyperelastic.U)
    return space.get_rule(space.get_list_group_elem(3)[0], matrix_type)


def _fibers_from_vtu(
    mesh: Mesh,
    path: str,
    matrix_type: MatrixType,
) -> tuple[FeArray, FeArray]:
    """`fiber.vtu` / `sheet.vtu` source: read the FEniCS-generated nodal `f0` / `s0` on the mesh's nodes (`mesh.global_nodes` under MPI), interpolate them to the quadrature points, then Gram-Schmidt to restore `f _|_ s` (interpolation through the shape functions bends the alignment)."""
    nodes = mesh.global_nodes

    fiber_file = paths.join(path, "fiber.vtu")
    fibers_n = meshio.vtu.read(fiber_file).point_data["f0"][nodes]
    sheet_file = paths.join(path, "sheet.vtu")
    sheets_n = meshio.vtu.read(sheet_file).point_data["s0"][nodes]

    fibers_e_q = mesh.group_elem.interpolate_at_quadrature_points(fibers_n, matrix_type)
    sheets_e_q = mesh.group_elem.interpolate_at_quadrature_points(sheets_n, matrix_type)

    # re-normalise the interpolated fibre (needed for higher-order elements where N_q bends its magnitude), then project it out of the sheet
    fibers_e_q = fibers_e_q / norm(fibers_e_q, axis=-1)
    sheets_e_q -= (
        (fibers_e_q @ sheets_e_q) / norm(fibers_e_q, axis=-1) ** 2 * fibers_e_q
    )

    return fibers_e_q, sheets_e_q


def _fibers_analytic(
    mesh: Mesh,
    endo_nodes: IntArray,
    epi_nodes: IntArray,
    matrix_type: MatrixType,
) -> tuple[FeArray, FeArray]:
    """Analytic source: solve the transmural distance, interpolate it to the quadrature points, then evaluate the analytic triad directly at the quadrature-point coordinates. The frame is exact and orthonormal at every quadrature point, so no node->Gauss interpolation of the vectors and no Gram-Schmidt are needed."""
    td_n = __compute_transmural_distance(mesh, endo_nodes, epi_nodes)

    coord_e_q = np.asarray(
        mesh.group_elem.get_quadrature_coordinates(matrix_type)
    )  # (ne, nq, 3)
    td_e_q = np.asarray(
        mesh.group_elem.interpolate_at_quadrature_points(td_n, matrix_type)
    )  # (ne, nq)

    fibers_e_q, sheets_e_q, _ = __compute_fiber_directions(coord_e_q, td_e_q)

    return FeArray(fibers_e_q), FeArray(sheets_e_q)


def get_config_ellipsoid(
    path: str,
    matrix_type: MatrixType = MatrixType.RIGI,
    fiber_source: Literal["vtu", "analytic"] = "vtu",
    order: int = 1,
    plot_mesh=False,
    plot_tags=False,
    plot_fibers=False,
) -> tuple[Mesh, FeArray, FeArray]:
    """TETRA4 ellipsoid with its tags, the displacement on the Lagrange elements of `order` (2: TETRA10 over the TETRA4 geometry), and the fibers/sheets at the rule it integrates `matrix_type` at."""

    # Mesh -------------------------

    mesh = Mesher().create_mesh_from_file(paths.join(path, "mesh.msh"))

    if plot_mesh:
        viz.pyvista.plot_mesh(mesh).show()

    assert mesh.elem_type == ElemType.TETRA4

    # tags 3d
    group_elem_3d = mesh.get_list_group_elem(3)[0]
    group_elem_3d.set_tag(mesh.get_nodes_tags(["V1", "V2", "V3", "V4"]), "volume")
    # tags 2d
    group_elem_2d = mesh.get_list_group_elem(2)[0]
    group_elem_2d.set_tag(mesh.get_nodes_tags(["S15", "S32", "S49", "S66"]), "epi")
    group_elem_2d.set_tag(mesh.get_nodes_tags(["S22", "S39", "S56", "S73"]), "endo")
    group_elem_2d.set_tag(mesh.get_nodes_tags(["S19", "S36", "S53", "S70"]), "top")

    if plot_tags:
        viz.pyvista.plot_tags(mesh, use_color_cycler=True).show()

    mesh = mesh._with_function_space(simulations.Hyperelastic.U, order)

    # fiber + sheet on the quadrature points -------------------------
    matrix_type = _get_rule(mesh, matrix_type)
    if fiber_source == "vtu":
        fibers_e_q, sheets_e_q = _fibers_from_vtu(mesh, path, matrix_type)
    elif fiber_source == "analytic":
        fibers_e_q, sheets_e_q = _fibers_analytic(
            mesh,
            mesh.get_nodes_tags("endo", problem_type=simulations.Hyperelastic.U),
            mesh.get_nodes_tags("epi", problem_type=simulations.Hyperelastic.U),
            matrix_type,
        )
    else:
        raise ValueError(
            f"Unknown fiberSource '{fiber_source}' (expected 'vtu' or 'analytic')."
        )

    # f _|_ s at every quadrature point (analytic: by construction; vtu: after Gram-Schmidt)
    assert np.all(np.abs(fibers_e_q @ sheets_e_q) < 1e-12)

    if plot_fibers:
        coord = np.asarray(
            mesh.group_elem.get_quadrature_coordinates(matrix_type)
        ).reshape(-1, 3)
        plotter = viz.pyvista.plot(mesh, color="gray", alpha=0.1)
        coef = mesh.get_mesh_size().mean() * 0.5
        plotter.add_arrows(
            coord,
            np.asarray(fibers_e_q).reshape(-1, 3),
            coef,
            color="r",
            label="fibers",
        )
        plotter.add_arrows(
            coord,
            np.asarray(sheets_e_q).reshape(-1, 3),
            coef,
            color="b",
            label="sheets",
        )
        plotter.show_grid()
        plotter.add_legend()
        plotter.show()

    return mesh, fibers_e_q, sheets_e_q


# --------------------------------------------
# BiVentricular
# --------------------------------------------


def __dolfin_xdmf_to_meshio(xdmf_file: str) -> meshio.Mesh:
    """Convert a dolfin-written XDMF biventricular mesh to meshio."""

    h5_file = os.path.splitext(xdmf_file)[0] + ".h5"
    with h5py.File(h5_file, "r") as h5:
        points = h5["/Mesh/mesh/geometry"][:]
        tetra = h5["/Mesh/mesh/topology"][:]
        tri = h5["/MeshFunction/0/mesh/topology"][:]
        tri_tags = h5["/MeshFunction/0/values"][:].ravel().astype(np.int32)

    # keep only the marked boundary facets (drop interior facets, tag 0)
    keep = tri_tags != 0
    tri, tri_tags = tri[keep], tri_tags[keep]

    vol_tags = np.zeros(len(tetra), dtype=np.int32)
    cells = [("triangle", tri), ("tetra", tetra)]
    cell_data = {
        "gmsh:physical": [tri_tags, vol_tags],
        "gmsh:geometrical": [tri_tags, vol_tags],
    }

    return meshio.Mesh(points, cells, cell_data=cell_data)


def get_biventricular(
    folder: str,
    matrix_type: MatrixType = MatrixType.RIGI,
    plot_mesh=False,
    plot_tags=False,
    plot_fibers=False,
) -> tuple[Mesh, FeArray, FeArray]:
    """Load the biventricular EasyFEA mesh, building a cached gmsh ``.msh`` from the dolfin XDMF on first use.

    On the first call the dolfin ``<name>.xdmf`` (+ ``.h5``) produced by the cardiac_benchmark_toolkit is converted once to a portable ``<name>.msh`` via :func:`_Dolfin_xdmf_to_gmsh`; later calls just import the ``.msh``. Surface tags come back as ``S10/S20/S30/S40`` (endo/epi/base — map them with ``mesh.set_tag`` as needed).
    """
    assert paths.exists(folder)
    name = Path(folder).name

    save_folder = paths.join(RESULTS_DIR, name)

    xdmf_file = paths.join(folder, "mesh.xdmf")
    gmsh_file = paths.join(save_folder, "mesh.msh", mkdir=True)
    data_file = paths.join(folder, "data.vtk")
    fiber_file = paths.join(save_folder, "fiber_n.pickle")
    sheet_file = paths.join(save_folder, "sheet_n.pickle")

    if RANK == 0:
        if not all(paths.exists(f) for f in (gmsh_file, fiber_file, sheet_file)):
            print(f"Building gmsh mesh from dolfin XDMF: {gmsh_file}")
            meshio_mesh = __dolfin_xdmf_to_meshio(xdmf_file)
            meshio.write(gmsh_file, meshio_mesh, file_format="gmsh22")

            data_vtk = viz.pyvista.pv.read(data_file)

            # idx: (nn,), maps vtk-index to mesh-node
            _, idx = KDTree(data_vtk.points).query(meshio_mesh.points)
            fiber_n = data_vtk["f0"][idx]
            sheet_n = data_vtk["s0"][idx]
            simulations.save_pickle(fiber_n, save_folder, "fiber_n")
            simulations.save_pickle(sheet_n, save_folder, "sheet_n")
    if SIZE > 1:
        COMM.Barrier()

    mesh = Mesher().create_mesh_from_file(gmsh_file)

    if plot_mesh:
        viz.pyvista.plot_mesh(mesh).show()

    # set tags

    if plot_tags:
        # loop used to construct tag_converter
        for group_elem in mesh.dict_group_elem.values():
            elem_tags = group_elem.element_tags
            print(elem_tags)
            for tag in elem_tags:
                pltr = viz.pyvista.plot(group_elem, alpha=0.1)
                viz.pyvista.plot_elements(
                    group_elem,
                    group_elem.get_nodes_tag(tag),
                    dim_elem=2,
                    plotter=pltr,
                )
                pltr.add_title(tag)
                pltr.show()

    tag_converter = {
        "S10": "top",
        "S20": "endo_lv",
        "S30": "endo_rv",
        "S40": "epi",
        "V0": "V0",
    }
    for tag1, tag2 in tag_converter.items():
        nodes = mesh.get_nodes_tags(tag1)
        if nodes.size == 0:
            continue
        mesh.set_tag(nodes, tag2)

    # get fibers
    nodes = mesh.global_nodes
    fiber_n = simulations.load_pickle(save_folder, "fiber_n")[nodes]
    sheet_n = simulations.load_pickle(save_folder, "sheet_n")[nodes]

    fibers_e_q = mesh.group_elem.interpolate_at_quadrature_points(fiber_n, matrix_type)
    sheets_e_q = mesh.group_elem.interpolate_at_quadrature_points(sheet_n, matrix_type)

    # re-normalise the interpolated fibre (needed for higher-order elements where N_q bends its magnitude), then project it out of the sheet
    fibers_e_q = fibers_e_q / norm(fibers_e_q, axis=-1)
    sheets_e_q -= (
        (fibers_e_q @ sheets_e_q) / norm(fibers_e_q, axis=-1) ** 2 * fibers_e_q
    )

    if plot_fibers:
        coord = np.asarray(
            mesh.group_elem.get_quadrature_coordinates(matrix_type)
        ).reshape(-1, 3)
        plotter = viz.pyvista.plot(mesh, color="gray", alpha=0.1)
        coef = mesh.get_mesh_size().mean() * 0.5
        plotter.add_arrows(
            coord,
            np.asarray(fibers_e_q).reshape(-1, 3),
            coef,
            color="r",
            label="fibers",
        )
        plotter.add_arrows(
            coord,
            np.asarray(sheets_e_q).reshape(-1, 3),
            coef,
            color="b",
            label="sheets",
        )
        plotter.show_grid()
        plotter.add_legend()
        plotter.show()

    return mesh, fibers_e_q, sheets_e_q


def get_stresses(
    times: np.ndarray,
    sig_0=1.5 * 1e5,
    gamma=0.005,
    alpha_min=-30,
    alpha_max=5,
    t_sys=0.16,
    t_dias=0.484,
):

    def get_f(t: float):
        Sp = 1 / 2 * (1 + np.tanh((t - t_sys) / gamma))
        Sm = 1 / 2 * (1 - np.tanh((t - t_dias) / gamma))
        return Sp * Sm

    def get_a(t: float):
        return alpha_max * get_f(t) + alpha_min * (1 - get_f(t))

    def dtau_dt(t: float, tau: float):
        return -np.abs(get_a(t)) * tau + sig_0 * np.max([get_a(t), 0])

    values = np.zeros_like(times)

    dt = times[1] - times[0]
    for i in range(values.size - 1):
        values[i + 1] = values[i] + dt * dtau_dt(times[i], values[i])

    return values


def get_pressures(
    times: np.ndarray,
    alpha_min=-30,
    alpha_max=5,
    alpha_pre=5,
    alpha_mid=1,
    sig_pre=7000,
    sig_mid=16000,
    t_sys_pre=0.17,
    t_dias_pre=0.484,
    gamma=0.005,
):

    def get_f_pre(t: float):
        Sp = 1 / 2 * (1 + np.tanh((t - t_sys_pre) / gamma))
        Sm = 1 / 2 * (1 - np.tanh((t - t_dias_pre) / gamma))
        return Sp * Sm

    def get_g_pre(t: float):
        Sm = 1 / 2 * (1 - np.tanh((t - t_dias_pre) / gamma))
        return Sm

    def get_a_pre(t: float):
        return alpha_max * get_f_pre(t) + alpha_min * (1 - get_f_pre(t))

    def get_b(
        t: float,
    ):
        return get_a_pre(t) + alpha_pre * get_g_pre(t) + alpha_mid

    def dp_dt(t: float, p: float):
        return (
            -np.abs(get_b(t)) * p
            + sig_mid * np.max([get_b(t), 0])
            + sig_pre * np.max([get_g_pre(t), 0])
        )

    values = np.zeros_like(times)

    dt = times[1] - times[0]
    for i in range(values.size - 1):
        values[i + 1] = values[i] + dt * dp_dt(times[i], values[i])

    return values


def _holzapfel_ogden(C, T1, T2, *, C0, C1, C2, C3, C4, C5, C6, C7, K, Mu1, Mu2, ks):
    """The passive myocardium potential, at one material point.

    Module level, with its parameters bound by :func:`functools.partial`, so the law stays picklable.
    """
    import jax.numpy as jnp

    I1 = jnp.trace(C)
    I2 = (I1**2 - jnp.trace(C @ C)) / 2
    I3 = jnp.linalg.det(C)
    J1, J2, J = I1 * I3 ** (-1 / 3), I2 * I3 ** (-2 / 3), jnp.sqrt(I3)
    I4, I6, I8 = T1 @ C @ T1, T2 @ C @ T2, T1 @ C @ T2

    # the sigmoid: the fiber terms stiffen in tension and switch off in compression
    def chi(Ii):
        return 1 / (1 + jnp.exp(-ks * (Ii - 1)))

    return (
        C0 * (jnp.exp(C1 * (J1 - 3)) - 1)
        + C2 * chi(I4) * (jnp.exp(C3 * (I4 - 1) ** 2) - 1)
        + C4 * chi(I6) * (jnp.exp(C5 * (I6 - 1) ** 2) - 1)
        + C6 * (jnp.exp(C7 * I8**2) - 1)
        + K / 4 * (J**2 - 1 - 2 * jnp.log(J))
        + Mu1 * (J1 - 3)
        + Mu2 * (J2 - 3)
    )


def get_material(
    fibers_e_q: FeArray,
    sheets_e_q: FeArray,
    a: float,
    a_f: float,
    a_fs: float,
    a_s: float,
    eta: float = 100.0,
    use_jax: bool = False,
) -> models.hyperelastic._Hyperelastic:
    """Holzapfel-Ogden for passive myocardium, with the active-stress direction registered.

    ``use_jax=True`` derives the stress and tangent by automatic differentiation instead: same answer to ~1e-16, and faster on large meshes. Needs ``pip install easyfea[jax]``.

    Parameters
    ----------
    fibers_e_pg, sheets_e_pg : FeArray
        fiber and sheet directions at the quadrature points, ``(ne, nq, 3)``
    a, a_f, a_fs, a_s : float
        isotropic, fiber, fiber-sheet and sheet moduli, in Pa
    eta : float, optional
        Kelvin-Voigt viscosity, by default 100.0
    use_jax : bool, optional
        derive the stress and tangent by autodiff, by default False
    """
    b, b_f, b_fs, b_s = 8.023, 16.026, 11.436, 11.12
    C0, C1 = a / 2 / b, b
    C2, C3 = a_f / 2 / b_f, b_f
    C4, C5 = a_s / 2 / b_s, b_s
    C6, C7 = a_fs / 2 / b_fs, b_fs
    K, Mu1, Mu2, ks = 1e6, 0.0, 0.0, 100.0

    # normalised once here, so both branches see the same directions
    T1 = normalize(fibers_e_q)
    T2 = normalize(sheets_e_q)

    if use_jax:
        from easyfea.models._autodiff import enable_x64

        # without this the exponentials overflow to NaN: jax defaults to float32
        enable_x64()

        W = partial(
            _holzapfel_ogden,
            C0=C0, C1=C1, C2=C2, C3=C3, C4=C4, C5=C5, C6=C6, C7=C7,
            K=K, Mu1=Mu1, Mu2=Mu2, ks=ks,
        )  # fmt: skip
        material = models.hyperelastic.AutoDiff(3, W, (T1, T2))
    else:
        material = models.hyperelastic.HolzapfelOgden(
            dim=3,
            C0=C0, C1=C1, C2=C2, C3=C3, C4=C4, C5=C5, C6=C6, C7=C7,
            K=K, Mu1=Mu1, Mu2=Mu2, T1=T1, T2=T2, ks=ks,
        )  # fmt: skip

    material.eta = eta
    material.set_active_stress_vec(T1)

    return material


# --------------------------------------------
# Simulations
# --------------------------------------------


class _Ventricle(simulations.Hyperelastic):
    """Cardiac benchmark simulation: midpoint hyperelastodynamics held by Robin springs; subclasses add the follower pressures.

    The springs `α·u + β·u̇ = 0` hold the heart in place without clamping it: isotropic on the basal surface (`top`), normal-direction on the epicardium (`epi`). Each is integrated once on the reference surface and scaled into `K` and `C`.

    `matrixType` must be the one the fibers were sampled with: both integrate at the displacement's rule (`_get_rule`).
    """

    alpha_top = _params.PositiveScalarParameter()
    alpha_epi = _params.PositiveScalarParameter()
    beta_top = _params.PositiveScalarParameter()
    beta_epi = _params.PositiveScalarParameter()

    def __init__(
        self,
        mesh: Mesh,
        material: models.hyperelastic._Hyperelastic,
        dt: float,
        matrix_type: MatrixType = MatrixType.RIGI,
        folder: str = "",
        alpha_top: float = 1e5,
        alpha_epi: float = 1e8,
        beta_top: float = 5e3,
        beta_epi: float = 5e3,
    ):
        super().__init__(mesh, material, folder=folder)
        self.matrix_type = _get_rule(mesh, matrix_type)
        self.set_solver_hyperbolic_algorithm(dt, time_schemes.hyperbolic.Midpoint)
        self.rho = 1000
        self.alpha_top, self.alpha_epi = alpha_top, alpha_epi
        self.beta_top, self.beta_epi = beta_top, beta_epi

    def get_terms(
        self, x: UnknownValues, problem_type: ProblemType | None = None
    ) -> list[Term]:
        top = Term(
            "K",
            operators.bilinear.uv,
            dim=2,
            tag="top",
            num_dofs_per_node=3,
            constant=True,
        )
        epi = Term(
            "K",
            operators.bilinear.mass_along_normal,
            dim=2,
            tag="epi",
            constant=True,
        )
        return super().get_terms(x, problem_type) + [
            top.with_scale(self.alpha_top),
            top.with_scale(self.beta_top, "C"),
            epi.with_scale(self.alpha_epi),
            epi.with_scale(self.beta_epi, "C"),
        ]

    def _pressure(
        self,
        x: UnknownValues,
        problem_type: ProblemType | None,
        tag: str,
        pressure: float,
    ) -> Term:
        """Follower pressure on `tag` at `x`: it tracks the deformed normal, so it is rebuilt at every Newton iteration."""
        u_t, _, _ = self._get_trial_fields_at_t(problem_type, x)
        return Term(
            "KR",
            operators.nonlinear.following_pressure,
            dim=2,
            tag=tag,
            u=u_t,
            pressure=pressure,
            matrix_type=MatrixType.MASS,
        )


class MonoVentricle(_Ventricle):
    """Monoventricular benchmark: one follower pressure on `endo`."""

    pressure = _params.ScalarParameter()

    def __init__(
        self,
        mesh: Mesh,
        material: models.hyperelastic._Hyperelastic,
        dt: float,
        matrix_type: MatrixType = MatrixType.RIGI,
        folder: str = "",
        alpha_top: float = 1e5,
        alpha_epi: float = 1e8,
        beta_top: float = 5e3,
        beta_epi: float = 5e3,
    ):
        super().__init__(
            mesh,
            material,
            dt,
            matrix_type,
            folder,
            alpha_top,
            alpha_epi,
            beta_top,
            beta_epi,
        )
        self.pressure = 0.0

    def get_terms(
        self, x: UnknownValues, problem_type: ProblemType | None = None
    ) -> list[Term]:
        return super().get_terms(x, problem_type) + [
            self._pressure(x, problem_type, "endo", self.pressure)
        ]


class BiVentricle(_Ventricle):
    """Biventricular benchmark: one follower pressure per ventricle, on `endo_lv` and `endo_rv`."""

    pressure_lv = _params.ScalarParameter()
    pressure_rv = _params.ScalarParameter()

    def __init__(
        self,
        mesh: Mesh,
        material: models.hyperelastic._Hyperelastic,
        dt: float,
        matrix_type: MatrixType = MatrixType.RIGI,
        folder: str = "",
        alpha_top: float = 1e6,
        alpha_epi: float = 1e8,
        beta_top: float = 5e3,
        beta_epi: float = 5e3,
    ):
        super().__init__(
            mesh,
            material,
            dt,
            matrix_type,
            folder,
            alpha_top,
            alpha_epi,
            beta_top,
            beta_epi,
        )
        self.pressure_lv = 0.0
        self.pressure_rv = 0.0

    def get_terms(
        self, x: UnknownValues, problem_type: ProblemType | None = None
    ) -> list[Term]:
        return super().get_terms(x, problem_type) + [
            self._pressure(x, problem_type, "endo_lv", self.pressure_lv),
            self._pressure(x, problem_type, "endo_rv", self.pressure_rv),
        ]
