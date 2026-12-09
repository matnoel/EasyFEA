# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
Contact1
========

A rigid indenter is pressed into an elastic half-space (2D, **plane strain**) and the finite-element contact pressure is compared to the closed-form solutions, with ``E* = E/(1-ν²)``:

- **parabola** ``z = x²/2R`` (Hertz line contact): ``p(x) = p₀√(1-x²/a²)``,
  ``p₀ = a·E*/(2R)`` — a semi-ellipse.
- **wedge** ``z = |x|·tanθ``: ``p(x) = (E*·tanθ/π)·arccosh(a/|x|)`` — a log peak.

The contact half-width ``a`` is read from the FE solution; the analytical curve is plotted with that same ``a`` (so the comparison is shape + magnitude).

The contact pressure is obtained directly from the penalty contact as ``p = εₙ⟨-g⟩`` on the surface.
"""

# sphinx_gallery_thumbnail_number = 2

import numpy as np
import matplotlib.pyplot as plt

from easyfea import terminal, paths, models, ElemType, Mesh, viz
from easyfea.geoms import Domain, Points, Circle
from easyfea.fem import MatrixType, FeArray

from _utils import RigidContact


# ----------------------------------------------
# Rigid indenter profiles z(x), spanning [0, W] and rising away from x=0
# ----------------------------------------------
def parabola_indenter() -> Mesh:
    # cluster samples near x=0: a curved indenter is gauged by nearest-sample
    # projection, so it must be resolved finely over the small contact (a << W),
    # otherwise that sampling — not the body mesh — dominates the pressure error
    xs = W * np.linspace(0, 1, 200) ** 2
    geom = Points(
        [
            *[(x, x**2 / (2 * Rc)) for x in xs],  # lower bound
            *[(W, W**2 / (2 * Rc) + 2), (0, 2)],
        ]
    )
    mesh = geom.create_mesh_2d([], ElemType.TRI3)
    nodes = mesh.get_nodes_where(lambda x, y, z: y <= x**2 / (2 * Rc) + 1e-9)
    mesh.set_tag(nodes, "contact")
    return mesh


def wedge_indenter() -> Mesh:
    geom = Points(
        [
            (0, 0),
            (W, W * np.tan(theta)),
            (W, W * np.tan(theta) + 2),
            (0, 2),
        ]
    )
    mesh = geom.create_mesh_2d([], ElemType.TRI3)
    nodes = mesh.get_nodes_where(lambda x, y, z: y <= x * np.tan(theta) + 1e-9)
    mesh.set_tag(nodes, "contact")
    return mesh


def parabola_analytic(x, a):
    return a * Es / (2 * Rc) * np.sqrt(np.clip(1 - (x / a) ** 2, 0, None))


def wedge_analytic(x, a):
    return Es * np.tan(theta) / np.pi * np.arccosh(np.clip(a / np.abs(x), 1.0, None))


indenter_cases = {
    "parabola": (parabola_indenter, parabola_analytic),
    "wedge": (wedge_indenter, wedge_analytic),
}


def contact_pressure(simu: RigidContact, indenter: Mesh):
    """Penalty contact pressure ``εₙ⟨-g⟩`` and x-coordinate on the surface quadrature points."""

    matrix_type = MatrixType.MASS

    list_p = []
    list_x = []

    for group1d in simu.mesh.get_list_group_elem(1):
        N_q = group1d.get_shape_functions_ref(matrix_type)[:, 0, :]
        # x = X + u
        elements = group1d.get_elements_tag("top")
        X_e_q = group1d.get_quadrature_coordinates(matrix_type)[elements]
        u_e_q = simu.displacement.reshape(simu.mesh.num_nodes, 2)
        x_e_pg = X_e_q.copy()
        x_e_pg[..., :2] += FeArray.asfearray(
            np.einsum("pn,enc->epc", N_q, u_e_q[group1d.connect[elements]])
        )
        list_x.extend(x_e_pg[..., 0].ravel())
        # get pressure
        for group_indent in indenter.get_list_group_elem(1):
            elements = (
                group_indent.get_elements_tag("contact")
                if "contact" in group_indent.element_tags
                else None
            )
            gap_e_q, _ = group_indent._get_gap_and_normal(
                x_e_q=x_e_pg,
                elements=elements,
                coord=indenter.center,
                matrix_type=matrix_type,
            )
            p_e_q = simu.penalty * np.maximum(-gap_e_q, 0.0)
            list_p.extend(p_e_q.ravel())

    return np.asarray(list_p), np.asarray(list_x)


if __name__ == "__main__":
    terminal.clear()

    # ----------------------------------------------
    # Configuration
    # ----------------------------------------------

    folder = paths.get_results_dir()
    result = "Svm"

    E, v = 210000.0, 0.3
    Es = E / (1 - v**2)

    W, D = 6.0, 6.0  # elastic half-space (symmetry about x=0): wide & deep vs contact
    mesh_size = W / 10
    N = 6  # indentation steps
    penalty = 100 * Es

    Rc = 6.0  # parabola radius of curvature
    theta = np.deg2rad(6)  # wedge half-angle
    indeter_delta = {
        "parabola": 0.05,
        "wedge": 0.12,
    }  # indentation depth per case

    # ----------------------------------------------
    # Elastic half-space (surface at y=0)
    # ----------------------------------------------
    body = Domain((0, -D), (W, 0), mesh_size)

    refine_geoms = [
        Circle((0, 0), W * coef * 2, W / N)
        for coef, N in zip(
            [0.2, 0.4],
            [200, 100],
        )
    ]

    mesh = body.create_mesh_2d([], ElemType.TRI3, refine_geoms=refine_geoms)
    nodes_bottom = mesh.get_nodes_where(lambda x, y, z: y == -D)
    nodes_sym = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_top = mesh.get_nodes_where(lambda x, y, z: y == 0)
    mesh.set_tag(nodes_top, "top")

    viz.pyvista.plot_mesh(mesh).show()

    material = models.elastic.Isotropic(2, E=E, v=v, plane_stress=False)

    # ----------------------------------------------
    # Solve each case and compare FE pressure to theory
    # ----------------------------------------------

    fig, axes = plt.subplots(1, len(indenter_cases), figsize=(11, 4))
    for ax, (name, (build, analytic)) in zip(axes, indenter_cases.items()):
        simu = RigidContact(mesh, material, penalty)
        indenter = build()

        list_indeter: list[Mesh] = [indenter]
        delta = indeter_delta[name]

        print(f"\n[{name}] pressing the rigid indenter (Newton per step):")
        for i in range(N):
            # update indenter
            indenter = list_indeter[0]
            indenter = indenter.copy()
            indenter.translate(dy=-(i + 1) / N * delta)
            list_indeter.append(indenter)
            simu._contactMesh = indenter
            # solve contact
            simu.reset_bc()
            simu.add_dirichlet(nodes_bottom, [0, 0], simu.get_unknowns())
            simu.add_dirichlet(nodes_sym, [0], ["x"])
            simu.solve()
            simu.save_iter()

        pg, xg = contact_pressure(simu, indenter)
        order = np.argsort(xg)
        xg, pg = xg[order], pg[order]
        a = xg[pg > 1e-6 * pg.max()].max()  # FE contact half-width
        # relative error over the inner patch (skip the singular center & edge),
        # normalised by the FE peak pressure
        band = (xg > 0.1 * a) & (xg < 0.85 * a)
        rel = np.abs(pg[band] - analytic(xg[band], a)) / pg.max()
        print(
            f"\n[{name}] a={a:.3f}  error vs analytical over 0.1a-0.85a:  "
            f"mean {rel.mean() * 100:.0f}%   max {rel.max() * 100:.0f}%"
        )

        # ----------------------------------------------
        # Results
        # ----------------------------------------------

        ax.plot(xg, pg, "o", ms=3, label="FE  εₙ⟨-g⟩")
        xa = np.linspace(1e-3, a, 200)
        ax.plot(xa, analytic(xa, a), "k-", label="analytical")
        ax.set_title(f"{name}  (a = {a:.3f})")
        ax.set_xlabel("x")
        ax.set_ylabel("contact pressure")
        ax.set_xlim(0, 1.6 * a)
        ax.legend()
        ax.grid(True)

        def plot_iter(plotter: viz.pyvista.pv.Plotter, n):
            simu.set_iter(n)
            viz.pyvista.plot(
                simu,
                result,
                1,
                color="k",
                num_colors=10,
                show_grid=True,
                plotter=plotter,
            )
            viz.pyvista.plot(list_indeter[n], color="gray", plotter=plotter)
            viz.pyvista.plot_elements(
                list_indeter[n], dim_elem=1, color="k", linewidth=1.5, plotter=plotter
            )
            viz.pyvista._set_camera_position(plotter, 2)

        viz.pyvista.create_movie_func(
            plot_iter, N, folder=folder, filename=f"{name}.gif"
        )

    fig.tight_layout()

    plotter = viz.pyvista._get_plotter()
    plot_iter(plotter, -1)
    plotter.show()

    plt.show()
