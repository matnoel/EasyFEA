# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

r"""
RelaxationPlate
===============

Viscoelastic relaxation on a mesh, with an exact check.

A perforated plate is stretched and then held. Nothing yields; the Maxwell branches bleed stress
off towards the equilibrium spring, so the load needed to hold the plate decays.

All branches carry a fraction of the same :math:`\Crm`, so the stress is the elastic field times
one scalar relaxation function,

.. math::
    \Sig(t) = R(t)\,\Crm : \Eps,
    \qquad
    R(t) = \Big(1 - \sum_i g_i\Big) + \sum_i g_i e^{-t/\tau_i}

and since :math:`\diver(R\,\Crm{:}\Eps) = 0`, the displacement field that solved equilibrium at
:math:`t=0` still solves it later. The whole field scales by one number, whatever the geometry.

Backward Euler replaces :math:`e^{-t/\tau}` by :math:`(1 + \dt/\tau)^{-n}`, so the check uses the
discrete form and holds to machine precision.
"""

# sphinx_gallery_thumbnail_number = 3

import numpy as np

from easyfea import paths, ElemType, models, simulations, viz
from easyfea.geoms import Point, Points

# ----------------------------------------------
# Configuration
# ----------------------------------------------
folder = paths.get_results_dir()

L, h, r = 120.0, 60.0, 12.0  # mm
thickness = 5.0
E, v = 210000.0, 0.3  # MPa
stretch = 0.025  # mm, held constant — over the half-length, so 4.2e-4 average strain

g = np.array([0.30, 0.20])  # fraction of C carried by each Maxwell branch
tau = np.array([1.0, 10.0])  # relaxation time of each branch
dt, num_step = 0.5, 10


def relaxation(n: int) -> float:
    """R after n backward-Euler steps — exact for the scheme, unlike exp(-t/tau)."""
    return 1.0 - g.sum() + g @ (1 + dt / tau) ** -n


# ----------------------------------------------
# Mesh
# ----------------------------------------------
# the same quarter model as PlasticPlate: symmetry on both flats, pulled on the far edge
contour = Points(
    [
        Point(0, 0, r=-r),
        (L / 2, 0),
        (L / 2, h / 2),
        (0, h / 2),
    ],
    mesh_size=h / 15,
)
mesh = contour.create_mesh_2d([], ElemType.TRI6)

nodes_x0 = mesh.get_nodes_where(lambda x, y, z: x == 0)
nodes_y0 = mesh.get_nodes_where(lambda x, y, z: y == 0)
nodes_xl = mesh.get_nodes_where(lambda x, y, z: x == L / 2)

# ----------------------------------------------
# Simulation
# ----------------------------------------------
# no yield surface: this never flows, it only relaxes
material = models.inelastic.Maxwell(
    models.elastic.Isotropic(
        2,
        E=E,
        v=v,
        plane_stress=True,
        thickness=thickness,
    ),
    g,
    tau,
)
simu = simulations.Inelastic(mesh, material)
simu.dt = dt

# Stretch, then hold
time, peak, error = [], [], []
sig0 = None
for step in range(num_step):
    simu.reset_bc()
    simu.add_dirichlet(nodes_x0, [0], ["x"])
    simu.add_dirichlet(nodes_y0, [0], ["y"])
    simu.add_dirichlet(nodes_xl, [stretch], ["x"])
    simu.solve()
    simu.save_iter()

    field = np.array(
        [simu.get_result(c, at_nodes=False) for c in ("Sxx", "Syy", "Sxy")]
    )
    if sig0 is None:
        sig0 = field.copy()

    n = step + 1
    scale = relaxation(n) / relaxation(1)
    time.append(n * dt)
    peak.append(np.max(np.abs(field[0])))
    error.append(np.max(np.abs(field - scale * sig0)) / np.max(np.abs(sig0)))

# the discrete R(t) is exact for backward Euler, so the tolerance is machine precision
# rather than a discretisation error
assert max(error) < 1e-10, "the stress field does not relax by a single scalar"

# ----------------------------------------------
# Results
# ----------------------------------------------
ax = viz.matplotlib.init_axes()
n = np.arange(1, num_step + 1)
ax.plot(
    time, [relaxation(k) / relaxation(1) for k in n], "k-", lw=1, label="$R(t)$ exact"
)
ax.plot(time, np.array(peak) / peak[0], "o", ms=3, label="peak $\\sigma_{xx}$, FE")
g_eq = 1.0 - g.sum()
ax.axhline(g_eq / relaxation(1), ls=":", c="k", lw=0.8)
ax.text(0, g_eq / relaxation(1), " equilibrium spring", fontsize=8, va="bottom")
ax.set_xlabel("time")
ax.set_ylabel("stress, normalised")
ax.set_title("Relaxation at held displacement")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# one colour scale for both: autoscaled they would look identical, since only the
# multiplying factor changes between them
clim = (0.0, float(np.max(simu.get_result("Svm", iter=0))))
for it, t in ((0, time[0]), (-1, time[-1])):
    simu.set_iter(it)
    plotter = viz.pyvista.plot(
        simu,
        "Svm",
        colorbar_title=r"[MPa]",
        num_colors=11,
        plot_mesh=True,
        clim=clim,
    )
    plotter.add_title(rf"von Mises at $t$ = {t:g}")
    plotter.show()

viz.pyvista.create_movie_simu(
    simu,
    "Svm",
    folder,
    "Svm.gif",
    num_colors=11,
    deform_factor=10,
    clim=clim,
)

viz.matplotlib.plt.show()
