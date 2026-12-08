# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.


import numpy as np

from easyfea import simulations
from easyfea.fem import operators, Mesh, MatrixType, _GroupElem, FeArray
from easyfea.utilities import _params, _types
from easyfea.simulations import Term, UnknownValues
from easyfea.solvers import Newton


class RigidContact(simulations.Elastic):
    """Small-strain elasticity + rigid penalty contact, solved with Newton-Raphson.

    Subclasses :class:`simulations.Elastic` (so all stress/strain results stay available) but switches the solver to Newton: each volume group contributes the constant elastic tangent ``K`` and the internal-force residual ``-K·u``; the body's contact surface adds the penalty contact tangent/residual, with the gap/normal obtained against the rigid obstacle mesh ``_contactMesh``.
    """

    penalty = _params.ScalarParameter()

    def __init__(self, mesh, model, penalty, **kwargs):
        super().__init__(mesh, model, **kwargs)
        self.solver_set_nonlinear_strategy(Newton(abs_tol=1e-5, max_iter=50))
        self.penalty = penalty
        self._contactMesh: Mesh = None

    def get_terms(self, x: UnknownValues, problem_type=None) -> list[Term]:
        u_t, _, _ = self._get_trial_fields_at_t(problem_type, x)
        return super().get_terms(x, problem_type) + [
            Term("KR", self.__contact, dim=self.dim - 1, u=u_t)
        ]

    def __contact(
        self,
        group_elem: _GroupElem,
        u: _types.FloatArray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Penalty-contact tangent/force on one surface group of the body.

        Integrating over the body's surface is what makes the contribution assemble onto the body's dofs; the gap and outward normal come from projecting that group's deformed Gauss points onto the rigid obstacle `_contactMesh`.
        """
        indenter: Mesh = self._contactMesh
        assert indenter is not None
        matrix_type = MatrixType.MASS

        # deformed contact-surface Gauss coordinates x = X + u
        N_pg = group_elem.get_shape_functions_ref(matrix_type)[:, 0, :]
        x_e_pg = group_elem.get_quadrature_coordinates(matrix_type).copy()
        u_e = u.reshape(-1, self.dim)[group_elem.connect]
        x_e_pg[..., : self.dim] += FeArray.asfearray(
            np.einsum("pn,enc->epc", N_pg, u_e)
        )

        contact_groups = indenter.get_list_group_elem(indenter.dim - 1)
        assert len(contact_groups) > 0, (
            f"the indenter has no {indenter.dim - 1}D group to project onto."
        )

        contributions = []
        for contact_group in contact_groups:
            # `obstacle` indexes the *indenter*'s elements
            obstacle = (
                contact_group.get_elements_tag("contact")
                if "contact" in contact_group.element_tags
                else None
            )

            gap_e_pg, normal_e_pg = contact_group._get_gap_and_normal(
                x_e_pg,
                elements=obstacle,
                coord=indenter.center,
                matrix_type=matrix_type,
            )

            contributions.append(
                operators.nonlinear.penalty_contact(
                    group_elem=group_elem,
                    penalty=self.penalty,
                    gap_e_q=gap_e_pg,
                    normal_e_q=normal_e_pg,
                    matrix_type=matrix_type,
                )
            )

        # several obstacle groups press on the same body surface, so they add up
        Ks, Fs = zip(*contributions)
        return sum(Ks), sum(Fs)
