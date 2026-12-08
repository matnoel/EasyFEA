# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import os
import numpy as np

# utilities
from ..utilities import paths, Tic, _types
from ..utilities import mpi

# fem
from ..fem import Mesh, MatrixType, FeArray, Kinematics, operators, _GroupElem
from ..fem._kelvin_mandel import expand_vector

# models
from .. import models
from ._utils import (
    result_strain_or_stress_field_e,
    stress_names,
    strain_names,
    _field_per_group_elem,
)

# simu
from ._simu import _Simu, SolverType, UnknownValues
from .problem._terms import Term
from .problem._problem_type import ProblemType


class PhaseField(_Simu):
    r"""Phase-field damage simulation for quasi-static brittle fracture.

    Couples a damaged linear-elastic problem with a gradient-damage (phase-field) problem and advances the load incrementally, solving the two problems with a staggered (alternate-minimization) scheme at each step. Supports 2D/3D isotropic, transversely isotropic and anisotropic materials.

    Strong form:
    ^^^^^^^^^^^^
    
    Damaged linear elastic problem

    .. math::
        -\diver{\Sig(\ub, \phi)}  &= \fb && \quad \text{in } \Omega, \\
        % 
        \Sig(\ub, \phi) \cdot \nb &= \tb && \quad \text{on } \partial\Omega_t, \\
        %
        \Sig(\ub, \phi) &= \Cbb(\phi) : \Eps(\ub) && \quad \text{in } \Omega, \\
        % 
        \ub &= \ub && \quad \text{on } \partial\Omega_u,        
    
    Damage problem

    .. math::
        - \nabla \cdot \left( \dfrac{2 \, G_c \, \ell}{c_w} \, \nabla\phi \right) + \dfrac{G_c}{c_w \, \ell} \, w'(\phi)
        &= Y(\Eps, \phi) && \quad \text{in } \Omega, \\
        % 
        \nabla \phi \cdot \nb &= 0 && \quad \text{on } \partial\Omega,

    Weak form:
    ^^^^^^^^^^
    
    Damaged linear elastic problem

    .. math::
        \int_\Omega \Sig(\ub, \phi) : \Eps(\vb) \, \dO =
        \int _{\partial\Omega_t} \tb\cdot\vb \, \dS + \int _{\Omega} \fb\cdot\vb \, \dO \quad \forall \, \vb \in V
    
    Damage problem

    .. math::
        \int_\Omega k_w \, \nabla \phi \cdot \nabla \delta \phi + r_w \, \phi \, \delta \phi \, \dO = 
        \int_\Omega f_w \, \delta \phi \, \dO \quad \forall \, \delta \phi \in V,

    Further Reading
    ^^^^^^^^^^^^^^^

    See section 3.1. of https://univ-eiffel.hal.science/hal-05115523 for additional mathematical details.
    """

    U = ProblemType("displacement")
    """the displacement problem"""

    D = ProblemType("damage")
    """the damage problem"""

    problem_types = (U, D)
    dict_dof_fields = {U: ("displacement",), D: ("damage",)}

    __history_matrix_type = MatrixType.MASS
    """quadrature of psi+ and of the history field H, shared by the damage reaction and source that read them; mass, otherwise they are under-integrated"""

    def __init__(
        self, mesh: Mesh, model: models.PhaseField, folder: str = "", verbosity=False
    ):
        """Creates a damage simulation.

        Parameters
        ----------
        mesh : Mesh
            The mesh used.
        model : PhaseField
            The model used.
        folder : str, optional
            save folder, by default "".
        verbosity : bool, optional
            If True, the simulation can write in the terminal. Defaults to False.
        """

        assert isinstance(model, models.PhaseField), "model must be a phase field model"
        super().__init__(mesh, model, folder, verbosity)

        self.need_update()

        self.phase_field_model.material._add_observer(self)

        self.__resume_loading = ""
        self.__resume_iter = ""
        self._iter_record(
            num_staggered_iterations=0, time_iter=0.0, conv_iter=0.0, damage_max=0.0
        )

        self._solver_set_petsc4py_options(
            "cg",
            "gamg",
            "petsc",
            self.U,
        )

    def results_node_fields_element_fields(
        self, details=False
    ) -> tuple[list[str], list[str]]:
        nodes_field = ["displacement", "damage"]
        if details:
            elements_field = ["Svm", "stress", "strain", "psip"]
        else:
            elements_field = ["Svm", "stress"]
        available = self.results_available()
        elements_field = [f for f in elements_field if f in available]
        return nodes_field, elements_field

    def get_unknowns(self, problem_type=None) -> list[str]:
        if problem_type == self.D:
            return ["d"]
        elif problem_type in [self.U, None]:
            _dict_unknowns = {2: ["x", "y"], 3: ["x", "y", "z"]}
            return _dict_unknowns[self.dim]
        else:
            raise ValueError("problem error")

    def get_lb_ub(
        self, problem_type: ProblemType
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        if problem_type == self.D:
            solver = self.phase_field_model.solver
            if solver == models.PhaseField.SolverType.BOUND_CONSTRAIN:
                lb = self.damage
                lb[np.where(lb >= 1)] = 1 - np.finfo(float).eps
                ub = np.ones(lb.shape)
            else:
                lb, ub = np.array([]), np.array([])
        else:
            lb, ub = np.array([]), np.array([])

        return lb, ub

    @property
    def phase_field_model(self) -> models.PhaseField:
        """damage model"""
        return self.model  # type: ignore [return-value]

    @property
    def displacement(self) -> _types.FloatArray:
        """Displacement vector field.\n
        2D [uxi, uyi, ...]\n
        3D [uxi, uyi, uzi, ...]"""
        return self._get_u(self.U)

    @property
    def damage(self) -> _types.FloatArray:
        """Damage scalar field.\n
        [di, ...]"""
        return self._get_u(self.D)

    def solve(
        self, tol_conv=1.0, max_iter=500, conv_option=2
    ) -> tuple[_types.FloatArray, _types.FloatArray, bool]:
        """Solves the iterative damage problem using the staggered scheme.

        Parameters
        ----------
        tol_conv : float, optional
            threshold used to check convergence (𝜖), by default 1.0
        max_iter : int, optional
            Maximum iterations for convergence, by default 500
        conv_option : int, optional
            - 0 -> convergence on damage np.max(np.abs(d_new-d_old)) equivalent normInf(d_new-d_old)  \n
            - 1 -> convergence on crack energy np.abs(psi_crack_old - psi_crack_new)/psi_crack_new    \n
            - 2 -> convergence on total energy np.abs(psi_tot_old - psi_tot_new)/psi_tot_new  \n
            eq (39) Ambati 2015 10.1007/s00466-014-1109-y   \n
            - 3 -> (conv_d <= tol_conv) and (conv_u <= tol_conv*0.999)  \n
            eq (25) Pech 2022 10.1016/j.engfracmech.2022.108591

        Returns
        -------
        _types.FloatArray, _types.FloatArray, bool
            u_new, d_new, converged

            such that:\n
            - u_new: displacement vector field\n
            - d_new: damage scalar field\n
            - converged: the solution has converged, and only then is the history field committed\n
        """

        assert tol_conv > 0 and tol_conv <= 1, "tol_conv must be between 0 and 1."
        assert max_iter > 1, "Must be > 1."
        space_u = self._get_function_space(self.U)
        if space_u.order != self._get_function_space(self.D).order:
            raise ValueError(
                "The displacement and the damage need one order: give PhaseField.U and PhaseField.D the same."
            )

        num_staggered_iterations = 0
        converged = False
        d_tn = self.damage

        solver = self.phase_field_model.solver
        if solver == models.PhaseField.SolverType.BOUND_CONSTRAIN:
            if mpi.SIZE > 1:
                raise NotImplementedError(
                    "BOUND_CONSTRAIN bounds the damage with lsq_linear, which is serial: use HISTORY or HISTORY_DAMAGE under MPI."
                )
            self._solver_set(SolverType.LSQ_LINEAR, self.D)
        else:
            self._solver_set(None, self.D)

        if conv_option == 2:
            fu = self._solver_get_load(self.U)
            # A vector of zeros when no external body and surface forces are applied.

        tic = Tic()
        E_new = 0.0

        while not converged and num_staggered_iterations < max_iter:
            num_staggered_iterations += 1

            d_old = self.damage
            u_old = self.displacement

            if conv_option in [1, 2] and num_staggered_iterations > 1:
                # u and d unchanged since the last E_new
                E_old = E_new

            elif conv_option == 1:
                E_old = self._compute_psi_crack()

            elif conv_option == 2:
                # eq (39) Ambati 2015 10.1007/s00466-014-1109-y
                # The work of external body and surface forces are added to remain as general as possible.
                E_old = (
                    self._compute_psi_crack()
                    + self._compute_psi_elas()
                    - self._compute_psi_ext(fu)
                )

            # Compute damage field
            d_new = self.__solve_damage()

            # Compute displacement field
            u_new = self.__solve_elastic()

            # over the owned rows, so that every rank takes the same branch
            comm = self.mesh.comm
            owned_u = self.get_dofs(self.U)
            owned_d = self.get_dofs(self.D)

            if conv_option == 0:
                conv_iter = mpi.reduce_max(
                    np.abs(d_new - d_old)[owned_d].max(initial=0.0), comm
                )

            elif conv_option in [1, 2]:
                E_new = self._compute_psi_crack()
                if conv_option == 2:
                    E_new += self._compute_psi_elas() - self._compute_psi_ext(fu)

                if E_new == 0:
                    conv_iter = np.abs(E_old - E_new)
                else:
                    conv_iter = np.abs((E_old - E_new) / E_new)

            elif conv_option == 3:
                # eq (25) Pech 2022 10.1016/j.engfracmech.2022.108591
                diff_u = np.abs(u_new - u_old)
                diff_u[u_new != 0] *= 1 / np.abs(u_new[u_new != 0])
                diff_d = np.abs(d_new - d_old)
                diff_d[d_new != 0] *= 1 / np.abs(d_new[d_new != 0])
                conv_u = mpi.reduce_sum(np.sum(diff_u[owned_u]), comm)
                conv_d = mpi.reduce_sum(np.sum(diff_d[owned_d]), comm)
                conv_iter = np.max([conv_d, conv_u])

            # check convergence
            if (
                tol_conv == 1
                or mpi.reduce_max(float(d_new[owned_d].max(initial=-np.inf)), comm) == 0
            ):
                converged = True
            elif conv_option == 3:
                converged = (conv_d <= tol_conv) and (conv_u <= tol_conv * 0.999)
            else:
                converged = conv_iter <= tol_conv

        solver_types = models.PhaseField.SolverType

        if solver == solver_types.HISTORY_DAMAGE:
            d_tn_and_d_new = np.zeros((d_new.shape[0], 2))
            d_tn_and_d_new[:, 0] = d_tn
            d_tn_and_d_new[:, 1] = d_new
            d_new = np.max(d_tn_and_d_new, 1)

        elif solver not in [solver_types.HISTORY, solver_types.BOUND_CONSTRAIN]:
            raise Exception("Unknown phase field solver.")

        time_iter = tic.tac("Resolution phase field", "Phase Field iteration", False)

        if converged:
            self._commit_internal_and_external_states()

        # save solve config
        self.__tol_conv = tol_conv
        self.__conv_option = conv_option
        self.__max_iter = max_iter
        self._iter_record(
            num_staggered_iterations=num_staggered_iterations,
            time_iter=time_iter,
            conv_iter=conv_iter,
            damage_max=mpi.reduce_max(
                float(self.damage[owned_d].max(initial=0.0)), comm
            ),
        )

        return u_new, d_new, converged

    # ------------------------------------------- Elastic problem -------------------------------------------

    def get_terms(self, x: UnknownValues, problem_type=None) -> list[Term]:
        """One term per problem: the damaged stiffness for the elastic problem, the damage operator for the other. The two are solved in turn, never together."""
        if problem_type == self.U:
            return [Term("K", self.__damaged_stiffness)]
        elif problem_type == self.D:
            return [Term("KF", self.__damage)]
        else:
            raise NotImplementedError

    def __damaged_stiffness(self, group_elem: _GroupElem) -> np.ndarray:
        """Degraded elastic stiffness ``∫Bᵀ c(d) B`` with ``c = g(d)·cP + cM``."""

        matrix_type = MatrixType.RIGI
        phase_field_model = self.phase_field_model

        space_u = self._get_function_space(self.U)
        space_d = self._get_function_space(self.D)
        kinematics = Kinematics(
            group_elem,
            space_u.get_node_values(self.displacement, self.dim),
            matrix_type,
        )
        c_e_q = phase_field_model.compute_c(
            kinematics, space_d.get_node_values(self.damage, 1)
        )

        tic = Tic()

        K_e = operators.bilinear.linearized_elasticity(
            group_elem, c_e_q, matrix_type=matrix_type
        )

        tic.tac("Matrix", "Construction Ku_e", self._verbosity)

        return K_e

    def __solve_elastic(self) -> _types.FloatArray:
        """Computes the displacement field."""

        self._solver_solve_problem_type(self.U)

        return self.displacement

    # ------------------------------------------- Damage problem -------------------------------------------

    def __compute_psi_plus(self, group_elem: _GroupElem) -> FeArray:
        """Positive energy density psi^+ (e, p) of the current displacement on `group_elem`, a group of the displacement's space."""

        phase_field_model = self.phase_field_model

        u = self.displacement
        d = self.damage

        num_u_dofs = self._get_function_space(self.U).num_nodes * self.dim
        num_d_dofs = self._get_function_space(self.D).num_nodes
        testu = isinstance(u, np.ndarray) and (u.shape[0] == num_u_dofs)
        testd = isinstance(d, np.ndarray) and (d.shape[0] == num_d_dofs)

        assert testu or testd, "Dimension problem."

        space = self._get_function_space(self.U)
        kinematics = Kinematics(
            group_elem, space.get_node_values(u, self.dim), self.__history_matrix_type
        )

        # Compute the elastic energy densities.
        psip_e_q, _ = phase_field_model.compute_psi(kinematics)

        return psip_e_q

    def __compute_driving_energy(self, group_elem: _GroupElem) -> FeArray:
        """Damage driving energy on `group_elem` of the displacement's space: psi^+, with the History solver its running max with the committed history field H."""
        psip_e_q = self.__compute_psi_plus(group_elem)
        if self.phase_field_model.solver != models.PhaseField.SolverType.HISTORY:
            return psip_e_q
        # none before the first solve, nor on a new mesh's groups
        H_e_q = self._state.dict_internals.get(group_elem.elem_type, {}).get("H")
        if H_e_q is None:
            return psip_e_q
        return np.maximum(psip_e_q, H_e_q)  # type: ignore [return-value]

    def __displacement_groups(self) -> list[_GroupElem]:
        return self._get_function_space(self.U).get_list_group_elem()

    def __displacement_group_facing(self, group_elem: _GroupElem) -> _GroupElem:
        """The displacement's group facing `group_elem` of the damage's space: u and d share one order, their groups pair up in order."""
        groups_d = self._get_function_space(self.D).get_list_group_elem()
        for group_d, group_u in zip(groups_d, self.__displacement_groups()):
            if group_d is group_elem:
                return group_u
        raise ValueError(
            f"no displacement group faces the {group_elem.elem_type} group"
        )

    def _trial_internals(self) -> dict[_GroupElem, dict[str, FeArray]]:
        """The history field H per group of the displacement's space, with the History solver."""
        if self.phase_field_model.solver != models.PhaseField.SolverType.HISTORY:
            return {}
        return {
            group_elem: {"H": self.__compute_driving_energy(group_elem)}
            for group_elem in self.__displacement_groups()
        }

    def __damage(self, group_elem: _GroupElem) -> tuple[np.ndarray, np.ndarray]:
        """Damage operator ``(K_e, F_e)``: reaction + diffusion against the positive energy source.

        Both halves are built here rather than as two terms, so ``psi+`` is evaluated once per group — it is the expensive part, and it feeds the reaction *and* the source.
        """

        pfm = self.phase_field_model

        psip_e_q = self.__compute_driving_energy(
            self.__displacement_group_facing(group_elem)
        )

        tic = Tic()

        matrix_type = self.__history_matrix_type
        reaction_e = operators.bilinear.uv(
            group_elem, pfm.get_reaction(psip_e_q), matrix_type=matrix_type
        )
        diffusion_e = operators.bilinear.grad_u_a_grad_v(group_elem, pfm.A, pfm.k)
        source_e = operators.linear.v(
            group_elem, pfm.get_source(psip_e_q), matrix_type=matrix_type
        )

        tic.tac("Matrix", "Construct Kd_e and Fd_e", self._verbosity)

        return reaction_e + diffusion_e, source_e

    def __solve_damage(self) -> _types.FloatArray:
        """Computes the damage field."""

        self._solver_solve_problem_type(self.D)

        return self.damage

    def detect_damage(self, nodes: _types.IntArray, threshold: float = 1.0) -> bool:
        """Returns `True` if damage >= threshold on any node in `nodes`, across all MPI ranks.

        Parameters
        ----------
        nodes : IntArray
            Global node indices to check. May be empty.
        threshold : float, optional
            Damage threshold, by default 1.0.

        Returns
        -------
        bool
            True if any node has damage >= threshold (reduced across all MPI ranks).

        Examples
        --------
        Stop the load loop when the crack reaches the boundary 10 consecutive times:

        >>> nDetect = 0
        >>> if simu.detect_damage(nodes):
        ...     nDetect += 1
        ...     if nDetect == 10:
        ...         break
        """
        space = self._get_function_space(self.D)
        d_nodes = space.get_node_values(self.damage, 1)[nodes]
        detected = int(d_nodes.size > 0 and np.any(d_nodes >= threshold))
        return bool(mpi.reduce_sum(detected, self.mesh.comm))

    def results_available(self) -> list[str]:
        return [
            *super().results_available(),
            *stress_names(self.phase_field_model),
            *strain_names(self.phase_field_model),
            "psip",
            "psi_crack",
            "strain_energy",
        ]

    def _result(
        self, result: str, at_nodes: bool = True
    ) -> _types.FloatArray | float | None:
        if result in ["strain_energy"]:
            return self._compute_psi_elas()

        elif result == "psi_crack":
            return self._compute_psi_crack()

        elif result == "psip":
            # group by group, in Get_list_groupElem order, so the (ne,) result lines up with
            # Get_Node_Values on meshes carrying several element groups
            values_e = np.concatenate(
                [
                    np.asarray(self.__compute_driving_energy(group_elem)).mean(1)
                    for group_elem in self.__displacement_groups()
                ]
            )
            return self._results_from_elements(values_e, at_nodes)

        elif result in stress_names(self.phase_field_model):
            # damaged stress, group by group
            values_e = result_strain_or_stress_field_e(self._compute_sigma(), result)
            return self._results_from_elements(values_e, at_nodes)

        elif result in strain_names(self.phase_field_model):
            values_e = result_strain_or_stress_field_e(self._compute_epsilon(), result)
            return self._results_from_elements(values_e, at_nodes)

        else:
            return super()._result(result, at_nodes)

    def _compute_psi_elas(self) -> float:
        """Computes of the kinematically admissible damaged deformation energy.\n
        psi_elas = 1/2 int_Ω Sig : Eps dΩ"""

        tic = Tic()

        u = self.displacement
        dofs = self.get_dofs(problem_type=self.U)
        # reduced so every rank takes the same branch: compute_energy is collective
        norm2 = mpi.reduce_sum(u[dofs] @ u[dofs], self.mesh.comm)
        if norm2 == 0:
            psi_elas = 0
        else:
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                # the degraded stiffness can overflow where the damage saturates
                psi_elas = self.compute_energy("K", u, self.U, dofs)

        tic.tac("PostProcessing", "Calc Psi Elas", False)

        return psi_elas

    def _compute_psi_crack(self) -> float:
        """Computes crack's energy."""

        tic = Tic()

        d = self.damage
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            psi_crack = self.compute_energy("K", d, self.D, self.get_dofs(self.D))

        tic.tac("PostProcessing", "Calc Psi Crack", False)

        return psi_crack

    def _compute_psi_ext(self, f: _types.FloatArray) -> float:
        """Computes external's energy."""

        tic = Tic()

        u = self.displacement
        assert u.shape == f.shape, f"f_n must be a {u.shape} array."
        dofs = self.get_dofs(problem_type=self.U)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            # no operator and no 1/2, so this one is a plain reduction rather than compute_energy
            psi_ext = mpi.reduce_sum(float(u[dofs] @ f[dofs]), self.mesh.comm)

        tic.tac("PostProcessing", "Calc Psi Ext", False)

        return psi_ext

    def _compute_epsilon(
        self, matrix_type: MatrixType = MatrixType.RIGI
    ) -> FeArray.FeArrayALike | dict:
        """Strain (ne, nq, 6), εzz 0 where undefined: an ``FeArray`` on one group, ``{group_elem: FeArray}`` on several."""
        space = self._get_function_space(self.U)
        u = space.get_node_values(self.displacement, self.dim)
        model = self.phase_field_model

        def epsilon_e_q(group_elem: _GroupElem) -> FeArray.FeArrayALike:
            kinematics = Kinematics(group_elem, u, matrix_type)
            if model.has_epsilon3d:
                return model.compute_epsilon_3d(kinematics)
            return kinematics.compute_epsilon_3d()

        return _field_per_group_elem(epsilon_e_q, space.get_list_group_elem())

    def _compute_sigma(
        self, matrix_type: MatrixType = MatrixType.RIGI
    ) -> FeArray.FeArrayALike | dict:
        """Damaged stress ``g(d)·σ⁺ + σ⁻`` (ne, nq, 6), σzz 0 where undefined: an ``FeArray`` on one group, ``{group_elem: FeArray}`` on several."""
        space_u = self._get_function_space(self.U)
        u = space_u.get_node_values(self.displacement, self.dim)
        d = self._get_function_space(self.D).get_node_values(self.damage, 1)
        model = self.phase_field_model

        def sigma_e_q(group_elem: _GroupElem) -> FeArray.FeArrayALike:
            kinematics = Kinematics(group_elem, u, matrix_type)
            if model.has_sigma3d:
                return model.compute_sigma_3d(kinematics, d)
            return expand_vector(model.compute_sigma(kinematics, d), self.dim)

        return _field_per_group_elem(sigma_e_q, space_u.get_list_group_elem())

    def results_set_bc_summary(self, config: str):
        assert isinstance(config, str)
        self.__resume_loading = config
        return self.__resume_loading

    def results_get_bc_summary(self) -> str:
        return self.__resume_loading

    def results_set_iteration_summary(
        self, iter: int, load: float, unit_load: str, percentage=0.0, remove=False
    ) -> None:
        """Creates the iteration summary for the damage problem.

        Parameters
        ----------
        iter : int
            iteration
        load : float
            loading
        unit_load : str
            loading unit
        percentage : float, optional
            percentage of simualtion performed, by default 0.0
        remove : bool, optional
            removes line from terminal after display, by default False
        """

        d = self.damage

        convergence = self._state.dict_iter_record
        num_staggered_iterations = convergence["num_staggered_iterations"]
        dinc_max = convergence["conv_iter"]
        time_iter = convergence["time_iter"]

        min_d = d.min()
        max_d = d.max()
        summary_iter = f"{iter + 1:4d}: {load:4.3f}{unit_load}, [{min_d:.2e};{max_d:.2e}], {num_staggered_iterations}:{time_iter:4.3f}s, tol={dinc_max:.2e}  "

        if percentage > 0:
            time_left = (1 / percentage - 1) * time_iter * iter
            time_coef, unite = Tic.get_time_unity(time_left)
            # Adds percentage and estimated time remaining
            summary_iter = (
                summary_iter + f"{percentage * 100:3.2f}% -> {time_coef:3.2f}{unite}  "
            )

        self.__resume_iter = summary_iter

        super().results_set_iteration_summary(text=summary_iter, remove=remove)

    def results_get_iteration_summary(self) -> str:
        try:
            resume_iter = f"""
            tol_conv = {self.__tol_conv:.1e}
            max_iter = {self.__max_iter}
            conv_option = {self.__conv_option}\n\n
            """
        except AttributeError:
            resume_iter = ""

        resume_iter += self.__resume_iter

        return resume_iter

    def results_dict_energy(self) -> dict[str, float]:
        psi_elas = self._compute_psi_elas()
        psi_crack = self._compute_psi_crack()
        dict_energy = {
            r"$\Psi_{elas}$": psi_elas,
            r"$\Psi_{crack}$": psi_crack,
            r"$\Psi_{tot}$": psi_crack + psi_elas,
        }
        return dict_energy

    def results_iter_summary(
        self,
    ) -> tuple[list[int], list[tuple[str, _types.FloatArray]]]:
        list_label_values = []

        iterations = list(range(self.num_iterations))
        scalars = [self._get_results_scalars(i) for i in iterations]

        damage_max_iter, conv_iter, num_staggered_iterations, time_iter = zip(
            *(
                (
                    scalar["damage_max"],
                    scalar["conv_iter"],
                    scalar["num_staggered_iterations"],
                    scalar["time_iter"],
                )
                for scalar in scalars
            )
        )

        list_label_values = [
            (r"$\phi$", np.array(damage_max_iter)),
            ("conv_iter", np.array(conv_iter)),
            ("num_staggered_iterations", np.array(num_staggered_iterations)),
            ("time", np.array(time_iter)),
        ]

        return iterations, list_label_values

    def results_displacement_matrix(self) -> _types.FloatArray:
        nn = self.mesh.num_nodes
        space = self._get_function_space(self.U)
        coord = space.get_mesh_values(self.displacement, self.dim)
        dim = coord.shape[1]

        if dim == 1:
            # Here we add two columns
            coord = np.append(coord, np.zeros((nn, 1)), axis=1)
            coord = np.append(coord, np.zeros((nn, 1)), axis=1)
        elif dim == 2:
            # Here we add 1 column
            coord = np.append(coord, np.zeros((nn, 1)), axis=1)

        return coord

    @staticmethod
    def folder(
        folder: str,
        material: str,
        split: str,
        regu: str,
        simpli_2d: str,
        tol_conv: float,
        solver: str,
        test: bool,
        optim_mesh=False,
        close_crack=False,
        num_l0=0,
        theta=0.0,
    ) -> str:
        """Creates a phase field folder based on the specified arguments."""

        os.makedirs(folder, exist_ok=True)

        name = ""

        if material != "":
            name += f"{material}"

        if split != "":
            start = "" if name == "" else "_"
            name += f"{start}{split}"

        if regu != "":
            name += f"_{regu}"

        if simpli_2d != "":
            name += f"_{simpli_2d}"

        if close_crack:
            name += "_closeCrack"

        if optim_mesh:
            name += "_optimMesh"

        if solver != "HISTORY" and solver != "":
            assert solver in models.PhaseField.get_solvers()
            name += "_" + solver

        if tol_conv < 1:
            name += f"_conv{tol_conv}"

        if theta != 0.0:
            name = f"{name} theta={theta}"

        if num_l0 != 0:
            assert num_l0 > 0
            if isinstance(num_l0, float):
                name = f"{name} nL={num_l0:.2f}"
            else:
                name = f"{name} nL={num_l0}"

        if test:
            return paths.join(folder, "Test", name)
        else:
            return paths.join(folder, name)
