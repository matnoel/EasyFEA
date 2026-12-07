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
    Result_strain_or_stress_field_e,
    Stress_names,
    Strain_names,
    _Field_per_groupElem,
)

# simu
from ._simu import _Simu, SolverType, UnknownValues
from .Problem._terms import Term
from .Problem._problem_type import ProblemType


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

    problemTypes = (U, D)
    dofFields = {U: ("displacement",), D: ("damage",)}

    __historyMatrixType = MatrixType.mass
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

        self.phaseFieldModel.material._add_observer(self)

        self.__resumeLoading = ""
        self.__resumeIter = ""
        self._Iter_Record(Niter=0, timeIter=0.0, convIter=0.0, damageMax=0.0)

        self._Solver_Set_PETSc4Py_Options(
            "cg",
            "gamg",
            "petsc",
            self.U,
        )

    def Results_nodeFields_elementFields(
        self, details=False
    ) -> tuple[list[str], list[str]]:
        nodesField = ["displacement", "damage"]
        if details:
            elementsField = ["Svm", "Stress", "Strain", "psiP"]
        else:
            elementsField = ["Svm", "Stress"]
        available = self.Results_Available()
        elementsField = [f for f in elementsField if f in available]
        return nodesField, elementsField

    def Get_unknowns(self, problemType=None) -> list[str]:
        if problemType == self.D:
            return ["d"]
        elif problemType in [self.U, None]:
            _dict_unknowns = {2: ["x", "y"], 3: ["x", "y", "z"]}
            return _dict_unknowns[self.dim]
        else:
            raise ValueError("problem error")

    def Get_lb_ub(
        self, problemType: ProblemType
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        if problemType == self.D:
            solver = self.phaseFieldModel.solver
            if solver == models.PhaseField.SolverType.BoundConstrain:
                lb = self.damage
                lb[np.where(lb >= 1)] = 1 - np.finfo(float).eps
                ub = np.ones(lb.shape)
            else:
                lb, ub = np.array([]), np.array([])
        else:
            lb, ub = np.array([]), np.array([])

        return lb, ub

    @property
    def phaseFieldModel(self) -> models.PhaseField:
        """damage model"""
        return self.model  # type: ignore [return-value]

    @property
    def displacement(self) -> _types.FloatArray:
        """Displacement vector field.\n
        2D [uxi, uyi, ...]\n
        3D [uxi, uyi, uzi, ...]"""
        return self._Get_u_n(self.U)

    @property
    def damage(self) -> _types.FloatArray:
        """Damage scalar field.\n
        [di, ...]"""
        return self._Get_u_n(self.D)

    def Solve(
        self, tolConv=1.0, maxIter=500, convOption=2
    ) -> tuple[_types.FloatArray, _types.FloatArray, bool]:
        """Solves the iterative damage problem using the staggered scheme.

        Parameters
        ----------
        tolConv : float, optional
            threshold used to check convergence (𝜖), by default 1.0
        maxIter : int, optional
            Maximum iterations for convergence, by default 500
        convOption : int, optional
            - 0 -> convergence on damage np.max(np.abs(d_np1-dk)) equivalent normInf(d_np1-dk)  \n
            - 1 -> convergence on crack energy np.abs(psi_crack_n - psi_crack_np1)/psi_crack_np1    \n
            - 2 -> convergence on total energy np.abs(psi_tot_n - psi_tot_np1)/psi_tot_np1  \n
            eq (39) Ambati 2015 10.1007/s00466-014-1109-y   \n
            - 3 -> (convD <= tolConv) and (convU <= tolConv*0.999)  \n
            eq (25) Pech 2022 10.1016/j.engfracmech.2022.108591

        Returns
        -------
        _types.FloatArray, _types.FloatArray, bool
            u_np1, d_np1, converged

            such that:\n
            - u_np1: displacement vector field\n
            - d_np1: damage scalar field\n
            - converged: the solution has converged, and only then is the history field committed\n
        """

        assert tolConv > 0 and tolConv <= 1, "tolConv must be between 0 and 1."
        assert maxIter > 1, "Must be > 1."
        spaceU = self._Get_FunctionSpace(self.U)
        if spaceU.order != self._Get_FunctionSpace(self.D).order:
            raise ValueError(
                "The displacement and the damage need one order: give PhaseField.U and PhaseField.D the same."
            )

        Niter = 0
        converged = False
        old_damage = self.damage

        solver = self.phaseFieldModel.solver
        if solver == models.PhaseField.SolverType.BoundConstrain:
            if mpi.SIZE > 1:
                raise NotImplementedError(
                    "BoundConstrain bounds the damage with lsq_linear, which is serial: use History or HistoryDamage under MPI."
                )
            self._Solver_Set(SolverType.lsq_linear, self.D)
        else:
            self._Solver_Set(None, self.D)

        if convOption == 2:
            fu = self._Solver_Get_load(self.U)
            # A vector of zeros when no external body and surface forces are applied.

        tic = Tic()
        E_np1 = 0.0

        while not converged and Niter < maxIter:
            Niter += 1

            d_n = self.damage
            u_n = self.displacement

            if convOption in [1, 2] and Niter > 1:
                # u and d unchanged since the last E_np1
                E_n = E_np1

            elif convOption == 1:
                E_n = self._Calc_Psi_Crack()

            elif convOption == 2:
                # eq (39) Ambati 2015 10.1007/s00466-014-1109-y
                # The work of external body and surface forces are added to remain as general as possible.
                E_n = (
                    self._Calc_Psi_Crack()
                    + self._Calc_Psi_Elas()
                    - self._Calc_Psi_Ext(fu)
                )

            # Compute damage field
            d_np1 = self.__Solve_damage()

            # Compute displacement field
            u_np1 = self.__Solve_elastic()

            # over the owned rows, so that every rank takes the same branch
            comm = self.mesh.comm
            ownedU = self.Get_dofs(self.U)
            ownedD = self.Get_dofs(self.D)

            if convOption == 0:
                convIter = mpi.reduce_max(
                    np.abs(d_np1 - d_n)[ownedD].max(initial=0.0), comm
                )

            elif convOption in [1, 2]:
                E_np1 = self._Calc_Psi_Crack()
                if convOption == 2:
                    E_np1 += self._Calc_Psi_Elas() - self._Calc_Psi_Ext(fu)

                if E_np1 == 0:
                    convIter = np.abs(E_n - E_np1)
                else:
                    convIter = np.abs((E_n - E_np1) / E_np1)

            elif convOption == 3:
                # eq (25) Pech 2022 10.1016/j.engfracmech.2022.108591
                diffU = np.abs(u_np1 - u_n)
                diffU[u_np1 != 0] *= 1 / np.abs(u_np1[u_np1 != 0])
                diffD = np.abs(d_np1 - d_n)
                diffD[d_np1 != 0] *= 1 / np.abs(d_np1[d_np1 != 0])
                convU = mpi.reduce_sum(np.sum(diffU[ownedU]), comm)
                convD = mpi.reduce_sum(np.sum(diffD[ownedD]), comm)
                convIter = np.max([convD, convU])

            # check convergence
            if (
                tolConv == 1
                or mpi.reduce_max(float(d_np1[ownedD].max(initial=-np.inf)), comm) == 0
            ):
                converged = True
            elif convOption == 3:
                converged = (convD <= tolConv) and (convU <= tolConv * 0.999)
            else:
                converged = convIter <= tolConv

        solverTypes = models.PhaseField.SolverType

        if solver == solverTypes.HistoryDamage:
            oldAndNewDamage = np.zeros((d_np1.shape[0], 2))
            oldAndNewDamage[:, 0] = old_damage
            oldAndNewDamage[:, 1] = d_np1
            d_np1 = np.max(oldAndNewDamage, 1)

        elif solver not in [solverTypes.History, solverTypes.BoundConstrain]:
            raise Exception("Unknown phase field solver.")

        timeIter = tic.tac("Resolution phase field", "Phase Field iteration", False)

        if converged:
            self._Commit_Internal_and_External_states()

        # save solve config
        self.__tolConv = tolConv
        self.__convOption = convOption
        self.__maxIter = maxIter
        self._Iter_Record(
            Niter=Niter,
            timeIter=timeIter,
            convIter=convIter,
            damageMax=mpi.reduce_max(float(self.damage[ownedD].max(initial=0.0)), comm),
        )

        return u_np1, d_np1, converged

    # ------------------------------------------- Elastic problem -------------------------------------------

    def Get_terms(self, x: UnknownValues, problemType=None) -> list[Term]:
        """One term per problem: the damaged stiffness for the elastic problem, the damage operator for the other. The two are solved in turn, never together."""
        if problemType == self.U:
            return [Term("K", self.__Damaged_stiffness)]
        elif problemType == self.D:
            return [Term("KF", self.__Damage)]
        else:
            raise NotImplementedError

    def __Damaged_stiffness(self, groupElem: _GroupElem) -> np.ndarray:
        """Degraded elastic stiffness ``∫Bᵀ c(d) B`` with ``c = g(d)·cP + cM``."""

        matrixType = MatrixType.rigi
        phaseFieldModel = self.phaseFieldModel

        spaceU = self._Get_FunctionSpace(self.U)
        spaceD = self._Get_FunctionSpace(self.D)
        kinematics = Kinematics(
            groupElem, spaceU.get_node_values(self.displacement, self.dim), matrixType
        )
        c_e_pg = phaseFieldModel.compute_c(
            kinematics, spaceD.get_node_values(self.damage, 1)
        )

        tic = Tic()

        K_e = operators.bilinear.linearized_elasticity(
            groupElem, c_e_pg, matrix_type=matrixType
        )

        tic.tac("Matrix", "Construction Ku_e", self._verbosity)

        return K_e

    def __Solve_elastic(self) -> _types.FloatArray:
        """Computes the displacement field."""

        self._Solver_Solve_problemType(self.U)

        return self.displacement

    # ------------------------------------------- Damage problem -------------------------------------------

    def __Calc_psiPlus_e_pg(self, groupElem: _GroupElem) -> FeArray:
        """Positive energy density psi^+ (e, p) of the current displacement on `groupElem`, a group of the displacement's space."""

        phaseFieldModel = self.phaseFieldModel

        u = self.displacement
        d = self.damage

        Nu = self._Get_FunctionSpace(self.U).num_nodes * self.dim
        Nd = self._Get_FunctionSpace(self.D).num_nodes
        testu = isinstance(u, np.ndarray) and (u.shape[0] == Nu)
        testd = isinstance(d, np.ndarray) and (d.shape[0] == Nd)

        assert testu or testd, "Dimension problem."

        space = self._Get_FunctionSpace(self.U)
        kinematics = Kinematics(
            groupElem, space.get_node_values(u, self.dim), self.__historyMatrixType
        )

        # Compute the elastic energy densities.
        psiP_e_pg, _ = phaseFieldModel.compute_psi(kinematics)

        return psiP_e_pg

    def __Calc_H_e_pg(self, groupElem: _GroupElem) -> FeArray:
        """Damage driving energy on `groupElem` of the displacement's space: psi^+, with the History solver its running max with the committed history field H."""
        psiP_e_pg = self.__Calc_psiPlus_e_pg(groupElem)
        if self.phaseFieldModel.solver != models.PhaseField.SolverType.History:
            return psiP_e_pg
        # none before the first solve, nor on a new mesh's groups
        H_e_pg = self._state.dict_internals.get(groupElem.elem_type, {}).get("H")
        if H_e_pg is None:
            return psiP_e_pg
        return np.maximum(psiP_e_pg, H_e_pg)  # type: ignore [return-value]

    def __Displacement_groups(self) -> list[_GroupElem]:
        return self._Get_FunctionSpace(self.U).get_list_group_elem()

    def __Displacement_group_facing(self, groupElem: _GroupElem) -> _GroupElem:
        """The displacement's group facing `groupElem` of the damage's space: u and d share one order, their groups pair up in order."""
        groupsD = self._Get_FunctionSpace(self.D).get_list_group_elem()
        for groupD, groupU in zip(groupsD, self.__Displacement_groups()):
            if groupD is groupElem:
                return groupU
        raise ValueError(f"no displacement group faces the {groupElem.elem_type} group")

    def _Trial_internals(self) -> dict[_GroupElem, dict[str, FeArray]]:
        """The history field H per group of the displacement's space, with the History solver."""
        if self.phaseFieldModel.solver != models.PhaseField.SolverType.History:
            return {}
        return {
            groupElem: {"H": self.__Calc_H_e_pg(groupElem)}
            for groupElem in self.__Displacement_groups()
        }

    def __Damage(self, groupElem: _GroupElem) -> tuple[np.ndarray, np.ndarray]:
        """Damage operator ``(K_e, F_e)``: reaction + diffusion against the positive energy source.

        Both halves are built here rather than as two terms, so ``psi+`` is evaluated once per group — it is the expensive part, and it feeds the reaction *and* the source.
        """

        pfm = self.phaseFieldModel

        PsiP_e_pg = self.__Calc_H_e_pg(self.__Displacement_group_facing(groupElem))

        tic = Tic()

        matrixType = self.__historyMatrixType
        reaction_e = operators.bilinear.uv(
            groupElem, pfm.get_reaction(PsiP_e_pg), matrix_type=matrixType
        )
        diffusion_e = operators.bilinear.grad_u_a_grad_v(groupElem, pfm.A, pfm.k)
        source_e = operators.linear.v(
            groupElem, pfm.get_source(PsiP_e_pg), matrix_type=matrixType
        )

        tic.tac("Matrix", "Construct Kd_e and Fd_e", self._verbosity)

        return reaction_e + diffusion_e, source_e

    def __Solve_damage(self) -> _types.FloatArray:
        """Computes the damage field."""

        self._Solver_Solve_problemType(self.D)

        return self.damage

    def Detect_Damage(self, nodes: _types.IntArray, threshold: float = 1.0) -> bool:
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
        >>> if simu.Detect_Damage(nodes):
        ...     nDetect += 1
        ...     if nDetect == 10:
        ...         break
        """
        space = self._Get_FunctionSpace(self.D)
        d_nodes = space.get_node_values(self.damage, 1)[nodes]
        detected = int(d_nodes.size > 0 and np.any(d_nodes >= threshold))
        return bool(mpi.reduce_sum(detected, self.mesh.comm))

    def Results_Available(self) -> list[str]:
        return [
            *super().Results_Available(),
            *Stress_names(self.phaseFieldModel),
            *Strain_names(self.phaseFieldModel),
            "psiP",
            "Psi_Crack",
            "Wdef",
        ]

    def _Result(
        self, result: str, nodeValues: bool = True
    ) -> _types.FloatArray | float | None:
        if result in ["Wdef"]:
            return self._Calc_Psi_Elas()

        elif result == "Psi_Crack":
            return self._Calc_Psi_Crack()

        elif result == "psiP":
            # group by group, in Get_list_groupElem order, so the (Ne,) result lines up with
            # Get_Node_Values on meshes carrying several element groups
            values_e = np.concatenate(
                [
                    np.asarray(self.__Calc_H_e_pg(groupElem)).mean(1)
                    for groupElem in self.__Displacement_groups()
                ]
            )
            return self.Results_Reshape_values_e(values_e, nodeValues)

        elif result in Stress_names(self.phaseFieldModel):
            # damaged stress, group by group
            values_e = Result_strain_or_stress_field_e(self._Calc_Sigma(), result)
            return self.Results_Reshape_values_e(values_e, nodeValues)

        elif result in Strain_names(self.phaseFieldModel):
            values_e = Result_strain_or_stress_field_e(self._Calc_Epsilon(), result)
            return self.Results_Reshape_values_e(values_e, nodeValues)

        else:
            return super()._Result(result, nodeValues)

    def _Calc_Psi_Elas(self) -> float:
        """Computes of the kinematically admissible damaged deformation energy.\n
        Psi_Elas = 1/2 int_Ω Sig : Eps dΩ"""

        tic = Tic()

        u = self.displacement
        dofs = self.Get_dofs(problemType=self.U)
        # reduced so every rank takes the same branch: Calc_Energy is collective
        norm2 = mpi.reduce_sum(u[dofs] @ u[dofs], self.mesh.comm)
        if norm2 == 0:
            Psi_Elas = 0
        else:
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                # the degraded stiffness can overflow where the damage saturates
                Psi_Elas = self.Calc_Energy("K", u, self.U, dofs)

        tic.tac("PostProcessing", "Calc Psi Elas", False)

        return Psi_Elas

    def _Calc_Psi_Crack(self) -> float:
        """Computes crack's energy."""

        tic = Tic()

        d = self.damage
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            Psi_Crack = self.Calc_Energy("K", d, self.D, self.Get_dofs(self.D))

        tic.tac("PostProcessing", "Calc Psi Crack", False)

        return Psi_Crack

    def _Calc_Psi_Ext(self, f_n: _types.FloatArray) -> float:
        """Computes external's energy."""

        tic = Tic()

        u_n = self.displacement
        assert u_n.shape == f_n.shape, f"f_n must be a {u_n.shape} array."
        dofs = self.Get_dofs(problemType=self.U)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            # no operator and no 1/2, so this one is a plain reduction rather than Calc_Energy
            Psi_Ext = mpi.reduce_sum(float(u_n[dofs] @ f_n[dofs]), self.mesh.comm)

        tic.tac("PostProcessing", "Calc Psi Ext", False)

        return Psi_Ext

    def _Calc_Epsilon(
        self, matrixType: MatrixType = MatrixType.rigi
    ) -> FeArray.FeArrayALike | dict:
        """Strain (Ne, pg, 6), εzz 0 where undefined: an ``FeArray`` on one group, ``{groupElem: FeArray}`` on several."""
        space = self._Get_FunctionSpace(self.U)
        u = space.get_node_values(self.displacement, self.dim)
        model = self.phaseFieldModel

        def Epsilon_e_pg(groupElem: _GroupElem) -> FeArray.FeArrayALike:
            kinematics = Kinematics(groupElem, u, matrixType)
            if model.has_epsilon3d:
                return model.compute_epsilon_3d(kinematics)
            return kinematics.compute_epsilon_3d()

        return _Field_per_groupElem(Epsilon_e_pg, space.get_list_group_elem())

    def _Calc_Sigma(
        self, matrixType: MatrixType = MatrixType.rigi
    ) -> FeArray.FeArrayALike | dict:
        """Damaged stress ``g(d)·σ⁺ + σ⁻`` (Ne, pg, 6), σzz 0 where undefined: an ``FeArray`` on one group, ``{groupElem: FeArray}`` on several."""
        spaceU = self._Get_FunctionSpace(self.U)
        u = spaceU.get_node_values(self.displacement, self.dim)
        d = self._Get_FunctionSpace(self.D).get_node_values(self.damage, 1)
        model = self.phaseFieldModel

        def Sigma_e_pg(groupElem: _GroupElem) -> FeArray.FeArrayALike:
            kinematics = Kinematics(groupElem, u, matrixType)
            if model.has_sigma3d:
                return model.compute_sigma_3d(kinematics, d)
            return expand_vector(model.compute_sigma(kinematics, d), self.dim)

        return _Field_per_groupElem(Sigma_e_pg, spaceU.get_list_group_elem())

    def Results_Set_Bc_Summary(self, config: str):
        assert isinstance(config, str)
        self.__resumeLoading = config
        return self.__resumeLoading

    def Results_Get_Bc_Summary(self) -> str:
        return self.__resumeLoading

    def Results_Set_Iteration_Summary(
        self, iter: int, load: float, unitLoad: str, percentage=0.0, remove=False
    ) -> None:
        """Creates the iteration summary for the damage problem.

        Parameters
        ----------
        iter : int
            iteration
        load : float
            loading
        unitLoad : str
            loading unit
        percentage : float, optional
            percentage of simualtion performed, by default 0.0
        remove : bool, optional
            removes line from terminal after display, by default False
        """

        d = self.damage

        convergence = self._state.dict_iterRecord
        Niter = convergence["Niter"]
        dincMax = convergence["convIter"]
        timeIter = convergence["timeIter"]

        min_d = d.min()
        max_d = d.max()
        summaryIter = f"{iter + 1:4d}: {load:4.3f}{unitLoad}, [{min_d:.2e};{max_d:.2e}], {Niter}:{timeIter:4.3f}s, tol={dincMax:.2e}  "

        if percentage > 0:
            timeLeft = (1 / percentage - 1) * timeIter * iter
            timeCoef, unite = Tic.get_time_unity(timeLeft)
            # Adds percentage and estimated time remaining
            summaryIter = (
                summaryIter + f"{percentage * 100:3.2f}% -> {timeCoef:3.2f}{unite}  "
            )

        self.__resumeIter = summaryIter

        super().Results_Set_Iteration_Summary(text=summaryIter, remove=remove)

    def Results_Get_Iteration_Summary(self) -> str:
        try:
            resumeIter = f"""
            tolConv = {self.__tolConv:.1e}
            maxIter = {self.__maxIter}
            convOption = {self.__convOption}\n\n
            """
        except AttributeError:
            resumeIter = ""

        resumeIter += self.__resumeIter

        return resumeIter

    def Results_dict_Energy(self) -> dict[str, float]:
        Psi_Elas = self._Calc_Psi_Elas()
        Psi_Crack = self._Calc_Psi_Crack()
        dict_energy = {
            r"$\Psi_{elas}$": Psi_Elas,
            r"$\Psi_{crack}$": Psi_Crack,
            r"$\Psi_{tot}$": Psi_Crack + Psi_Elas,
        }
        return dict_energy

    def Results_Iter_Summary(
        self,
    ) -> tuple[list[int], list[tuple[str, _types.FloatArray]]]:
        list_label_values = []

        iterations = list(range(self.Niter))
        scalars = [self._Get_results_scalars(i) for i in iterations]

        damageMaxIter, convIter, Niter, timeIter = zip(
            *(
                (
                    scalar["damageMax"],
                    scalar["convIter"],
                    scalar["Niter"],
                    scalar["timeIter"],
                )
                for scalar in scalars
            )
        )

        list_label_values = [
            (r"$\phi$", np.array(damageMaxIter)),
            ("convIter", np.array(convIter)),
            ("Niter", np.array(Niter)),
            ("time", np.array(timeIter)),
        ]

        return iterations, list_label_values

    def Results_displacement_matrix(self) -> _types.FloatArray:
        Nn = self.mesh.num_nodes
        space = self._Get_FunctionSpace(self.U)
        coord = space.get_mesh_values(self.displacement, self.dim)
        dim = coord.shape[1]

        if dim == 1:
            # Here we add two columns
            coord = np.append(coord, np.zeros((Nn, 1)), axis=1)
            coord = np.append(coord, np.zeros((Nn, 1)), axis=1)
        elif dim == 2:
            # Here we add 1 column
            coord = np.append(coord, np.zeros((Nn, 1)), axis=1)

        return coord

    @staticmethod
    def folder(
        folder: str,
        material: str,
        split: str,
        regu: str,
        simpli2D: str,
        tolConv: float,
        solver: str,
        test: bool,
        optimMesh=False,
        closeCrack=False,
        nL=0,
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

        if simpli2D != "":
            name += f"_{simpli2D}"

        if closeCrack:
            name += "_closeCrack"

        if optimMesh:
            name += "_optimMesh"

        if solver != "History" and solver != "":
            assert solver in models.PhaseField.get_solvers()
            name += "_" + solver

        if tolConv < 1:
            name += f"_conv{tolConv}"

        if theta != 0.0:
            name = f"{name} theta={theta}"

        if nL != 0:
            assert nL > 0
            if isinstance(nL, float):
                name = f"{name} nL={nL:.2f}"
            else:
                name = f"{name} nL={nL}"

        if test:
            return paths.join(folder, "Test", name)
        else:
            return paths.join(folder, name)
