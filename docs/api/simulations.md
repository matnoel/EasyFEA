(simulations)=

# Simulations

The {py:mod}`easyfea.simulations` module provides essential tools for creating and
managing simulations. These simulations are built using a {py:class}`~easyfea.fem.Mesh`
and a {py:class}`~easyfea.models._IModel` (see {ref}`models`).

In the simulation workflow, {py:class}`~easyfea.simulations._Simu` is the **central
step**: it takes a mesh and a model, exposes boundary-condition methods
({py:func}`~easyfea.simulations._Simu.add_dirichlet`,
{py:func}`~easyfea.simulations._Simu.add_surface_load`, …), drives the linear solver,
and stores the solution history.

With this module, you can construct:

- Linear elastic simulations with {py:class}`~easyfea.simulations.Elastic`.
- Nonlinear hyperelastic simulations with {py:class}`~easyfea.simulations.Hyperelastic`.
- Perfectly incompressible hyperelastic simulations, solved for displacement and
  pressure, with {py:class}`~easyfea.simulations.IncompressibleHyperelastic` (see
  {ref}`simulations-incompressible`).
- Small-strain materials whose stress depends on the history of strain — plasticity,
  viscoplasticity and viscoelasticity — with {py:class}`~easyfea.simulations.Inelastic`
  (see {ref}`simulations-inelastic`).
- Euler-Bernoulli and Timoshenko beam simulations with
  {py:class}`~easyfea.simulations.Beam` (each beam's `formulation=`).
- PhaseField damage simulations for quasi-static brittle fracture with
  {py:class}`~easyfea.simulations.PhaseField`.
- Thermal simulations with {py:class}`~easyfea.simulations.Thermal`.
- Weak form simulations with {py:class}`~easyfea.simulations.WeakForms`.

```{seealso}
- {ref}`howto-boundary-conditions` 
- {ref}`howto-pipeline`
```

## Matrix System Solvers

EasyFEA automatically manages the resolution of `elliptic`, `parabolic`, and
`hyperbolic` matrix systems, allowing developers to focus exclusively on declaring the
local matrix system via the {py:func}`~easyfea.simulations._Simu.get_terms` method.

### Elliptic

$$
\Krm \, \urm = \Frm
$$ (elliptic)

### Parabolic

$$
\Krm \, \urm^{n+\alpha} + \Crm \, \vrm^{n+\alpha} = \Frm^{n+\alpha}
$$ (parabolic)

Set with {py:func}`~easyfea.simulations._Simu.solver_set_parabolic_algorithm`.

| Method         | α   | Order | Stability              |
| -------------- | --- | ----- | ---------------------- |
| Crank–Nicolson | 0.5 | 2nd   | Unconditionally stable |
| Backward Euler | 1   | 1st   | Unconditionally stable |

### Hyperbolic

$$
\Krm \, \urm + \Crm \, \vrm + \Mrm \, \arm = \Frm
$$ (hyperbolic)

Set with {py:func}`~easyfea.simulations._Simu.solver_set_hyperbolic_algorithm`.

| Method         | `time_schemes.hyperbolic`                                  | Order | Stability                         | Notes                                                             |
| -------------- | ---------------------------------------------------------- | ----- | --------------------------------- | ----------------------------------------------------------------- |
| Newmark β      | {py:class}`~easyfea.time_schemes.hyperbolic.Newmark`       | 2nd   | Unconditionally stable            | Default; energy-conserving for **linear** problems (β=1/4, γ=1/2) |
| Midpoint       | {py:class}`~easyfea.time_schemes.hyperbolic.Midpoint`      | 2nd   | Unconditionally stable            | Energy-conserving for **linear** problems                         |
| HHT-α          | {py:class}`~easyfea.time_schemes.hyperbolic.HHT`           | 2nd   | Unconditionally stable            | Numerical damping (α ∈ [0, 1/3]), β and γ derived                 |
| Euler implicit | {py:class}`~easyfea.time_schemes.hyperbolic.EulerImplicit` | 1st   | Unconditionally stable            | Dissipative                                                       |
| Euler explicit | {py:class}`~easyfea.time_schemes.hyperbolic.EulerExplicit` | 1st   | Conditionally stable (dt < h_e/c) | Linear only                                                       |

A new scheme subclasses {py:class}`~easyfea.time_schemes._TimeScheme` (or
`time_schemes.hyperbolic._Hyperbolic`) and implements `evaluate_t` and `evaluate_tnp1`.

(simulations-inelastic)=

### Inelastic

{py:class}`~easyfea.simulations.Inelastic` covers materials whose stress depends on the
*history* of strain — plasticity, viscoplasticity, viscoelasticity — so it carries
internal variables `z` from one converged step to the next. It solves **two nested
problems**.

*Globally*, a Newton-Raphson on the displacement, exactly as any nonlinear simulation:
assemble $\Krm_T = \int \Brm^T \Crm_{alg} \Brm$ and the residual $-\int \Brm^T \Sig$,
solve, repeat.

*Locally*, at every quadrature point, the material is a
{py:class}`~easyfea.models.inelastic._Behavior`: one `Update(eps, z, dt)` written at one
3D point in `jax.numpy`, returning the stress and the new internal state. EasyFEA lifts
it to every quadrature point (`vmap`), derives $\Crm_{alg}$ by `jacfwd` through
`Update`, pads plane strain, and under plane stress solves $\varepsilon_{zz}$ at each
point so that $\sigma_{zz} = 0$, the tangent going through that solve too.

A return mapping is a {py:func}`~easyfea.models.inelastic.Newton` on the internal state
increments, differentiable through its root, so the consistent tangent needs no
hand-written Jacobian. {py:class}`~easyfea.models.inelastic.Plasticity` writes

$$
\begin{aligned}
r_p &= \Delta\Eps^p - \Delta p\, \Nrm, \qquad \Nrm = \dpartial{f}{\Sig} \\
r_f &= f(\Sig, R(p_n + \Delta p)) / \sigma_y
\end{aligned}
$$

with $\Nrm$ from `jax.grad` of the surface; {py:class}`~easyfea.models.inelastic.Norton`
subtracts the overstress its creep rate sustains from $r_f$, and
{py:class}`~easyfea.models.inelastic.Chaboche` reads the surface at $\Sig - \Xrm$ and
adds one row per back-stress. A point on the surface flows, so that it gets the loading
tangent whatever the roundoff in $f$.

A converged {py:func}`~easyfea.simulations._Simu.solve` is a step: it commits the
internal variables, which the next step integrates from and results read, the stress
being `stress` at the committed ones. {py:func}`~easyfea.simulations._Simu.save_iter`
only records them, so it can be skipped on some steps;
{py:func}`~easyfea.simulations._Simu.set_iter` restarts from a saved one. The kernel is
compiled on the first step, which costs about a second.

External variables a behavior declares, such as a temperature, are given by
{py:func}`~easyfea.simulations._Simu.set_external` as scalars or nodal fields, e.g.
`simu.set_external(T=thermal.thermal)`, and kept until changed; a converged `Solve`
commits them with the internal variables, so results read those of the last step.

The displacement can use another order than the mesh (see {ref}`howto-function-spaces`):
the internal variables then live at the quadrature points of the displacement's
elements.

```{seealso}
- {ref}`easyfea-examples-inelasticity`
- {ref}`Inelastic models <models-inelastic>` — the shipped behaviors
- {ref}`howto-models-inelastic-own`
```

(simulations-incompressible)=

### IncompressibleHyperelastic

{py:class}`~easyfea.simulations.IncompressibleHyperelastic` enforces $J = 1$ exactly:
one Newton solves the displacement $\ub$ and the pressure $p$ together, as one system
`[u | p]`.

$$
\Sb = \dpartial{W}{\eb} - p \, J \, \Cb^{-1}, \qquad
\int_{\Omega_0} q \, (1 - J) \, \dO = 0 \quad \forall \, q
$$

$p$ is a Lagrange multiplier, positive in compression. It is the hydrostatic pressure
only with a decoupled law. It is computed, never prescribed, so
{py:func}`~easyfea.simulations._Simu.add_dirichlet` on it raises.

When the whole boundary has prescribed normal displacement, nothing sets the level of
$p$: the simulation pins its constant mode, then shifts $p$ to zero mean. That mean is
taken on the straight sides of the elements, so on a curved mesh $p$, and the total
stress through it, are off by a constant that shrinks as the mesh is refined. $\ub$ and
$J$ are not affected.

The pressure space comes from the displacement's elements, on their vertices:

| $\ub$ | TRI6 | QUAD9 | TETRA10 | HEXA27 | PRISM18 |
| ----- | ---- | ----- | ------- | ------ | ------- |
| $p$   | TRI3 | QUAD4 | TETRA4  | HEXA8  | PRISM6  |

Any other displacement element raises. On a linear mesh, raise the displacement's order
first (see {ref}`howto-function-spaces`):

```python
from easyfea import ElemType, models, simulations
from easyfea.geoms import Domain

contour = Domain((0, 0), (1, 1), 0.1)
mesh = contour.mesh_2d([], ElemType.QUAD4, is_organised=True)
mesh_q2 = mesh._with_function_space(simulations.IncompressibleHyperelastic.U, 2)

# here K is a shear coefficient, not a bulk modulus: the pressure enforces J = 1
material = models.hyperelastic.NeoHookean(2, K=0.5)
simu = simulations.IncompressibleHyperelastic(mesh_q2, material)

U = simulations.IncompressibleHyperelastic.U
nodes_left = mesh_q2.get_nodes_conditions(lambda x, y, z: x == 0, problem_type=U)
nodes_right = mesh_q2.get_nodes_conditions(lambda x, y, z: x == 1, problem_type=U)
simu.add_dirichlet(nodes_left, [0, 0], ["x", "y"])
simu.add_surface_load(nodes_right, [0.01], ["y"])
simu.solve()

p_n = simu.result("pressure")  # at the nodes
J_e = simu.result("J", at_nodes=False)  # on the elements
```

- A law with a non-zero bulk term is refused, because it locks against the pressure: set
  its bulk modulus `K` to 0. `NeoHookean` has none: its `K` is a shear coefficient. A
  viscosity or an active stress is refused too: the simulation is static and elastic.
- The system is a saddle point, so it needs a direct solver: iterative solvers raise.
  Under MPI it defaults to PETSc with MUMPS (see {ref}`howto-mpi`).
- The simulation works on a copy of the given mesh that carries the pressure space,
  `simu.mesh`: node ids are the same, but moving the given mesh does not reach it.
- `simu.pressure` is the vector of pressure DOFs. `simu.U` and `simu.P` name the two
  problem types, and `simu.assemble((simu.U, simu.P))` assembles the coupled system; one
  field alone raises.

```{seealso}
- {ref}`easyfea-examples-hyperelasticity` — `Hyperelas5` and `Hyperelas6`
- {ref}`howto-function-spaces`
```

## How to Create New Simulations in EasyFEA?

To create new simulation classes, you can take inspiration from existing
implementations. Make sure to follow the {py:class}`~easyfea.simulations._Simu`
interface. The {py:class}`~easyfea.simulations.Thermal` class is relatively simple and
can serve as a good starting point.

```{seealso}
- {ref}`howto-new-simulation`
- [easyfea/simulations/_thermal.py](https://github.com/matnoel/EasyFEA/blob/main/EasyFEA/simulations/_thermal.py) source code
- {ref}`howto-pipeline`
```

## Simulations API

```{eval-rst}
.. automodule:: easyfea.simulations
    :imported-members:
```

## Time schemes API

```{eval-rst}
.. automodule:: easyfea.time_schemes
   :members:

.. automodule:: easyfea.time_schemes.hyperbolic
   :members:
```

## Solvers API

```{eval-rst}
.. automodule:: easyfea.solvers
   :no-members:

.. autoclass:: easyfea.solvers.ResolType
   :members:
   :undoc-members:

.. autoclass:: easyfea.solvers.SolverType
   :members:
   :undoc-members:

.. autoclass:: easyfea.solvers.Constraints

.. autoclass:: easyfea.solvers.LagrangeConstraint

.. autoclass:: easyfea.solvers.System
   :members: Solve

.. autoclass:: easyfea.solvers.Backend

.. autofunction:: easyfea.solvers.Newton

.. autoclass:: easyfea.solvers.NotConvergedError

```
