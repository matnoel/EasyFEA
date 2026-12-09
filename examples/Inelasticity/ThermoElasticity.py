# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

r"""
ThermoElasticity
================

A temperature field read by a behavior, after the `weak-coupling tour of J. Bleyer
<https://bleyerj.github.io/comet-fenicsx/tours/linear_problems/thermoelasticity_weak/thermoelasticity_weak.html>`_.

A slab clamped on both sides is heated on top. The steady temperature is solved first, then given
to the mechanics as an external variable of a behavior written here,

.. math::
    \Sig = \Crm : (\Eps - \alpha\,\Delta T\,\Irm)

first alone, then with the self-weight.
"""

# sphinx_gallery_thumbnail_number = -1

from typing import NamedTuple

from easyfea import ElemType, models, viz, simulations
from easyfea.geoms import Point, Line, Contour
from easyfea.models.inelastic import _Behavior, ONE
from easyfea.utilities import _params

# ----------------------------------------------
# Configuration
# ----------------------------------------------

L, H = 5.0, 0.3
E, v = 50e3, 0.2
alpha = 1e-5
rho_g = 2400 * 9.81e-6
dT = 20.0  # on top

# ----------------------------------------------
# Mesh
# ----------------------------------------------
p0, p1, p2, p3 = Point(0, 0), Point(L, 0), Point(L, H), Point(0, H)
contour = Contour(
    [
        Line(p0, p1, L / 20),
        Line(p1, p2, H / 5),
        Line(p2, p3, L / 20),
        Line(p3, p0, H / 5),
    ]
)
mesh = contour.mesh_2d([], ElemType.QUAD9, is_organised=True)

nodes_sides = mesh.get_nodes_conditions(lambda x, y, z: (x == 0) | (x == L))
nodes_cold = mesh.get_nodes_conditions(lambda x, y, z: (x == 0) | (x == L) | (y == 0))
nodes_hot = mesh.get_nodes_conditions(lambda x, y, z: (y == H) & (0 < x) & (x < L))


# ----------------------------------------------
# Thermal problem
# ----------------------------------------------
thermal = simulations.Thermal(mesh, models.Thermal(k=1.0))
thermal.add_dirichlet(nodes_cold, [0], ["t"])
thermal.add_dirichlet(nodes_hot, [dT], ["t"])
thermal.solve()

# ----------------------------------------------
# Mechanical problem
# ----------------------------------------------


class ThermoElastic(_Behavior):
    """Linear thermoelasticity, ``T`` being the temperature change."""

    class Externals(NamedTuple):
        T: float

    alpha: float = _params.PositiveScalarParameter()
    """thermal expansion coefficient"""

    def __init__(
        self,
        elastic: models.elastic.Isotropic,
        alpha: float,
    ):
        super().__init__(elastic)
        self.alpha = alpha

    def update(self, eps, z, dt, T):
        return self.stress(eps, z, T=T), z

    def stress(self, eps, z, T):
        return self.C @ (eps - self.alpha * T * ONE)


# plane strain
material = ThermoElastic(
    models.elastic.Isotropic(
        2,
        E=E,
        v=v,
        plane_stress=False,
    ),
    alpha,
)
simu = simulations.Inelastic(mesh, material)
simu.set_external(T=thermal.thermal)
simu.add_dirichlet(nodes_sides, [0, 0], ["x", "y"])

simu.solve()
simu.save_iter()

simu.add_volume_load(mesh.nodes, [-rho_g], ["y"])
simu.solve()
simu.save_iter()

# ----------------------------------------------
# Results
# ----------------------------------------------
plotter = viz.pyvista.plot(simu, "T", num_colors=11, vertical_colorbar=False)
plotter.show()

for i in range(2):
    simu.set_iter(i)
    plotter = viz.pyvista.plot(
        simu,
        "uy",
        deform_factor=1000,
        num_colors=11,
        vertical_colorbar=False,
    )
    plotter.show()
