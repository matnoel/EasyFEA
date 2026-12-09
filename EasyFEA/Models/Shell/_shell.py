# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np

from . import Formulations
from .._utils import _IModel
from ...Utilities import _params, _types


class Isotropic(_IModel):
    """Isotropic elastic flat shell of uniform thickness, plane stress through the thickness."""

    def __init__(
        self,
        E: float,
        v: float,
        thickness: float,
        formulation: Formulations.ShellFormulation = Formulations.DKQ,
        drillingPenalty: float = 1.0,
        shearFactor: float = 5 / 6,
    ):
        """Creates an isotropic elastic shell.

        Parameters
        ----------
        E : float
            Young's modulus
        v : float
            Poisson's ratio
        thickness : float
            shell thickness
        formulation : ShellFormulation, optional
            shell element, by default Formulations.DKQ (thin); Formulations.MITC4 for thick and thin shells; on triangles Formulations.DKT (thin) or Formulations.MITC3 (thick)
        drillingPenalty : float, optional
            ratio γ/G of the drilling penalty modulus to the shear modulus, by default 1 as in Ibrahimbegović, Taylor & Wilson (1990)
        shearFactor : float, optional
            transverse shear correction factor of a thick plate, by default 5/6
        """
        self.E = E
        self.v = v
        self.thickness = thickness
        self.formulation = formulation
        self.drillingPenalty = drillingPenalty
        self.shearFactor = shearFactor

    E: float = _params.PositiveScalarParameter()
    """Young's modulus"""

    v: float = _params.IntervalooScalarParameter(inf=-1, sup=0.5)
    """Poisson's ratio"""

    thickness: float = _params.StrictlyPositiveScalarParameter()  # type: ignore [assignment]
    """shell thickness"""

    drillingPenalty: float = _params.StrictlyPositiveScalarParameter()
    """ratio γ/G of the drilling penalty modulus to the shear modulus"""

    shearFactor: float = _params.StrictlyPositiveScalarParameter()
    """transverse shear correction factor (thick plates)"""

    @property
    def dim(self) -> int:
        return 2

    @property
    def mu(self) -> float:
        """shear modulus (G)"""
        return self.E / (2 * (1 + self.v))

    @property
    def formulation(self) -> Formulations.ShellFormulation:
        """shell element (a ``ShellFormulation``); editable"""
        return self.__formulation

    @formulation.setter
    def formulation(self, value: Formulations.ShellFormulation) -> None:
        if not isinstance(value, Formulations.ShellFormulation):
            raise TypeError("formulation must be a ShellFormulation.")
        self.Need_Update()
        self.__formulation = value

    @property
    def D(self) -> float:
        """flexural rigidity E t³ / (12 (1 - v²))"""
        return self.E * self.thickness**3 / (12 * (1 - self.v**2))

    def Get_parameters(self) -> dict[str, float]:
        """Keyword arguments of the formulation's operators."""
        return dict(
            E=float(self.E),
            v=float(self.v),
            thickness=float(self.thickness),
            drillingPenalty=float(self.drillingPenalty),
        )

    def Get_C(self) -> _types.FloatArray:
        """Plane-stress Hooke matrix (3, 3) in Voigt notation [xx, yy, xy] with engineering shear."""
        E, v = self.E, self.v
        return E / (1 - v**2) * np.array([[1, v, 0], [v, 1, 0], [0, 0, (1 - v) / 2]])
