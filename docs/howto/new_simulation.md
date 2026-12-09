(howto-new-simulation)=

# Create a custom simulation

A **simulation** drives the full assembly–solve–store pipeline for a given physics.
Every simulation inherits from {py:class}`~easyfea.simulations._Simu` and is accessible
in the {py:mod}`easyfea.simulations` namespace.

```{tip}
**Most users will never need this guide.** EasyFEA ships with ready-to-use
simulation classes that cover the vast majority of common problems:

| Class | Physics |
|---|---|
| {py:class}`~easyfea.simulations.Elastic` | Linear elasticity (static, dynamic, contact) |
| {py:class}`~easyfea.simulations.Thermal` | Heat conduction (static, transient) |
| {py:class}`~easyfea.simulations.PhaseField` | Phase-field brittle fracture |
| {py:class}`~easyfea.simulations.Beam` | Euler–Bernoulli and Timoshenko beams |
| {py:class}`~easyfea.simulations.DIC` | Digital Image Correlation |
| {py:class}`~easyfea.simulations.Hyperelastic` | Hyperelasticity (static, dynamic) |
| {py:class}`~easyfea.simulations.IncompressibleHyperelastic` | Perfectly incompressible hyperelasticity, `[u \| p]` (static) |

If your physics is not listed above, consider
[opening an issue](https://github.com/matnoel/EasyFEA/issues) to propose it
before writing custom code — new physics contributions are very welcome.
```

For problems outside the built-in classes, EasyFEA provides three extension points, from
easiest to most flexible:

1. **{py:class}`~easyfea.simulations.WeakForms`** — define any PDE in variational form
   with a few lines of Python. Covers scalar problems (Poisson), vector problems
   (elasticity), and transient or non-linear problems. No FEM assembly knowledge
   required.
2. **Extend an existing simulation** — when a built-in class already covers most of your
   physics and you only need to add extra terms (a boundary contribution, a penalty, a
   coupling), subclass it and compose them into
   {py:meth}`~easyfea.simulations._Simu.get_terms`. See
   {ref}`howto-new-simulation-extend`.
3. **Subclass {py:class}`~easyfea.simulations._Simu`** — provides full control over the
   assembly at the element level for problems that are difficult to model in
   {py:class}`~easyfea.simulations.WeakForms`, or to improve performance. Knowledge of
   finite element methods is required.

EasyFEA supports multi-physics problems such as phase-field fracture simulations, which
couple an elastic sub-problem with a damage sub-problem via a staggered algorithm: each
sub-problem is solved in turn with the other held fixed, and the two are iterated to
convergence within each load step. This pattern is already implemented in
{py:class}`~easyfea.simulations.PhaseField`. Monolithic coupling—assembling all physics
into a single global system—is not currently implemented, but there is no fundamental
limitation preventing it.

```{note}
{py:class}`~easyfea.simulations.WeakForms` is still evolving. Contributions
are welcome to extend its capabilities — in particular, support for contact
mechanics and elastoplastic simulations would benefit greatly from community
involvement. See the
[Contributing Guide](https://github.com/matnoel/EasyFEA/blob/main/CONTRIBUTING.md)
if you would like to help.
```

______________________________________________________________________

## The weak form approach

A weak form is defined by:

- a **bilinear form** $a(u, v)$ that produces the stiffness matrix $\Krm$,
- a **linear form** $\ell(v)$ that produces the load vector $\Frm$.

EasyFEA assembles $\Krm$ and $\Frm$ automatically from these forms using quadrature over
the mesh elements.

### Available operators

{py:class}`~easyfea.fem.Field` represents the unknown and test fields. The following
operators from `easyfea.fem` act on `Field` objects and return
{py:class}`~easyfea.fem.FeArray` tensors:

| Operator            | Description                                                               |
| ------------------- | ------------------------------------------------------------------------- |
| `u.grad`            | Gradient $\nabla u$ — shape `(ne, nq, dpn, dim)`                          |
| `sym_grad(u)`       | Symmetric gradient $\frac{1}{2}(\nabla u + \nabla u^\top)$                |
| `trace(A)`          | Trace of a square `FeArray`                                               |
| `transpose(A)`      | Transpose of a `FeArray`                                                  |
| `det(A)`            | Determinant of a square `FeArray`                                         |
| `inv(A)`            | Inverse of a square `FeArray`                                             |
| `tensor_prod(a, b)` | Tensor (outer) product $a \otimes b$                                      |
| `norm(a)`           | Euclidean norm                                                            |
| `A.dot(B)`          | Contracted product (inner product for vectors, matrix–vector for tensors) |
| `A.ddot(B)`         | Double contraction $A : B$ — used for stress–strain products              |

All operators act element- and quadrature-point-wise over arrays of shape
`(ne, nq, ...)`, so **no Python loops are needed** over elements or integration points.

All weak-form-based simulations are available in {ref}`easyfea-examples-weak-forms`.

______________________________________________________________________

(howto-new-simulation-extend)=

## Extend an existing simulation

When a built-in simulation already covers most of your physics, subclass it and add
{py:class}`~easyfea.simulations.Term` objects to
{py:meth}`~easyfea.simulations._Simu.get_terms`. The list is rebuilt at every assembly,
so a value that changes between steps is a parameter of the subclass, read there. As in
the cardiac examples'
[utils.py](https://github.com/matnoel/EasyFEA/blob/main/examples/CardiacElastoDynamics/utils.py),
a {py:class}`~easyfea.simulations.Hyperelastic` plus a surface spring and a follower
pressure:

```python
from easyfea import MatrixType, simulations
from easyfea.simulations import ProblemType, Term, UnknownValues
from easyfea.fem import operators
from easyfea.utilities import _params

class Ventricle(simulations.Hyperelastic):

    pressure = _params.ScalarParameter()   # a write marks the matrices outdated

    def __init__(self, mesh, material):
        super().__init__(mesh, material)
        self.pressure = 0.0   # a parameter has no default: reading it unset raises

    def get_terms(
        self, x: UnknownValues, problem_type: ProblemType | None = None
    ) -> list[Term]:
        # `dim=2` picks the surface groups, `tag` the subset within them;
        # `constant=True` builds the contribution once and reuses it while its arguments are unchanged
        epi = Term("K", operators.bilinear.mass_along_normal, dim=2, tag="epi", constant=True)
        # the iterate, by node, at the time scheme's evaluation point
        u_t, _, _ = self._get_trial_fields_at_t(problem_type, x)
        return super().get_terms(x, problem_type) + [
            epi.with_scale(1e8),          # stiffness
            epi.with_scale(5e3, "C"),     # damping, from the same integration
            # `group_elem` and, since `tag` is set, `elements` come from the integration
            Term(
                "KR",
                operators.nonlinear.following_pressure,
                dim=2,
                tag="endo",
                u=u_t,
                pressure=self.pressure,
                matrix_type=MatrixType.MASS,
            ),
        ]

simu = Ventricle(mesh, material)
for t in times:
    simu.pressure = pressure_at(t)
    simu.solve()
```

Ready-made operators live in {py:mod}`easyfea.fem.operators` (`Bilinear`, `Linear`,
`NonLinear`) — see {ref}`fem-operators`. The contact example extends
{py:class}`~easyfea.simulations.Elastic` the same way:

```python
from easyfea.solvers import Newton

class RigidContact(simulations.Elastic):

    penalty = _params.ScalarParameter()

    def __init__(self, mesh, model, penalty):
        super().__init__(mesh, model)
        # contact makes the problem nonlinear: Newton-Raphson, so the `R` slot is used
        self.set_solver_nonlinear_strategy(Newton(abs_tol=1e-5, max_iter=50))
        self.penalty = penalty

    def get_terms(
        self, x: UnknownValues, problem_type: ProblemType | None = None
    ) -> list[Term]:
        u_t, _, _ = self._get_trial_fields_at_t(problem_type, x)
        return super().get_terms(x, problem_type) + [
            Term("KR", self.__Contact, dim=self.dim - 1, u=u_t)
        ]

    def __contact(self, group_elem, u):
        gap_e_q, normal_e_q = self.__gap_and_normal(group_elem, u)
        return operators.nonlinear.penalty_contact(
            group_elem, self.penalty, gap_e_q, normal_e_q
        )
```

`__Contact` shows the shape to use when an operator's arguments depend on the element
group — a hyperelastic state, a contact projection: a named method
`(group_elem, ...) -> array`, or a tuple of arrays.

______________________________________________________________________

(howto-new-simulation-subclass)=

## Subclass `_Simu` for a fully custom simulation

If your problem requires custom assembly logic that cannot be expressed as a weak form,
subclass {py:class}`~easyfea.simulations._Simu` directly.
{py:class}`~easyfea.simulations.Thermal` is the simplest existing subclass and is a good
starting point; consult
[\_thermal.py](https://github.com/matnoel/EasyFEA/blob/main/EasyFEA/simulations/_thermal.py)
for implementation details.

The complete interface to implement (abstract unless marked optional;
`get_num_dofs_per_node` defaults to the number of unknowns):

```python
import numpy as np
from easyfea.simulations import _Simu, ProblemType, Term, UnknownValues

class MySimulation(_Simu):

    U = ProblemType("my_problem")
    problem_types = (U,)  # the first is the default, `problem_type`
    dict_dof_fields = {U: ("u", "v", "a")}  # see below

    def __init__(self, mesh, model, folder="", verbosity=False):
        super().__init__(mesh, model, folder, verbosity)

    # --- problem definition ---

    def get_unknowns(self, problem_type=None) -> list[str]:
        ...  # get_num_dofs_per_node is their number

    # --- physics (see below for details) ---

    def get_terms(self, x: UnknownValues, problem_type=None) -> list[Term]:
        ...

    # --- post-processing ---

    def get_results_node_fields_element_fields(self, details=False):
        ...

    # --- optional: the dof-field results of `dict_dof_fields` by default, extend them ---

    def get_results_available(self) -> list[str]:
        return [*super().get_results_available(), "my_result"]

    def _get_result(self, result: str, at_nodes=True):
        if result == "my_result":
            ...
        return super()._get_result(result, at_nodes)

    # --- optional: no summary, no energy, zero displacement by default ---

    def get_results_iter_summary(self):
        ...

    def get_results_dict_energy(self) -> dict[str, float]:
        ...

    def get_results_displacement_matrix(self):
        ...
```

### Declaring `problem_types` and `dict_dof_fields`

`problem_types` lists the problems the simulation solves, the first being its default
`problem_type`. `dict_dof_fields` names, for each of them, its fields in a saved
iteration, by role: u, then v (velocity) and a (acceleration) when the simulation has
them:

```python
problem_types = (U,)
dict_dof_fields = {U: ("displacement", "speed", "accel")}
```

`save_iter` stores the roles the algorithm integrates (u when elliptic, u and v when
parabolic, u, v and a when hyperbolic) and `set_iter` restores them, a role not saved as
zero: neither is yours to write. A problem without time derivatives declares u alone,
e.g. `{U: ("displacement",), P: ("pressure",)}`. The names are the keys of
`simu._get_dict_results(i)`, and the base results: each name the scheme integrates, then
`<name>_norm` and one component per unknown, `<role><unknown>` (`ux`, `vy`), when a node
carries several dofs.

### Internal and external variables

A simulation whose state is more than its dof fields declares it, and `_Simu` saves,
restores and commits it:

```python
def _compute_trial_internals(self) -> dict[_GroupElem, dict[str, FeArray]]:
    # PhaseField: the history field H, the running max of psi+ with the committed H
    internals = {}
    for group_elem in self._get_function_space().get_list_group_elem():
        psip = self.__compute_psi_plus(group_elem)  # of the current displacement
        # none before a commit
        H = self._state.dict_internals.get(group_elem.elem_type, {}).get("H")
        internals[group_elem] = {"H": psip if H is None else np.maximum(psip, H)}
    return internals

@property
def _external_names(self) -> tuple[str, ...]:
    # e.g. a temperature, given by simu.set_external(T=...) and read as self.external
    return ("T",)
```

At the end of a converged `Solve`, `_commit_internal_and_external_states()` makes the
trial internal variables and the external variables set the committed
`self._state.dict_internals` (keyed by `ElemType`) and `dict_solved_externals`, which
the next solve integrates from and results read; a `Solve` override calls
`_commit_internal_and_external_states()` once converged. `save_iter` stores the
committed ones, by kind, beside the dof fields and the scalars
(`simu._get_dict_results(i)` shows them as `internal/<elem_type>/<name>` and
`external/<name>`), `set_iter` restores copies and drops every problem's contributions.

Key the internal variables by the groups of the default problem's space, on which
`set_iter` restores them. {py:class}`~easyfea.simulations.PhaseField` is the full
example: beside the `_compute_trial_internals` above, its staggered `Solve` records its
loop with `_iter_record(...)`, stored by the next `save_iter` and restored by
`set_iter`, and calls `_commit_internal_and_external_states()` once converged.

The scalars of a saved iteration (the record, `index_mesh`) are written with it and kept
in memory too: `get_results_iter_summary` reads them with `_get_results_scalars(i)`,
which opens no result file; PhaseField records `damage_max` for its summary.

### Reading a past iteration

`_Result` reads the current state only. `Result` checks the name and, given `iter`,
reads inside `_iter_visit()`: `set_iter` moves the simulation, and on exit every
attribute is bound back to what it was. Rebind any state the subclass derives
(`self.__K = ...`), never write it in place: an in-place write outlives the read.

### Implementing `get_terms`

`get_terms` is the only method where you provide physics-specific data: it returns the
list of {py:class}`~easyfea.simulations.Term` objects that make up the local matrix
system, at the trial solution `x` ({py:data}`~easyfea.simulations.UnknownValues`: each
field's value, the iterate during a Newton solve, the committed state otherwise). From
the element-level matrices they produce, `_Simu` automatically:

1. assembles the global sparse system $\Krm$, $\Crm$, $\Mrm$, $\Frm$,
2. applies boundary conditions,
3. selects the appropriate combination of $\Krm$, $\Crm$, $\Mrm$ for the active
   time-integration algorithm,
4. solves the resulting linear system $\Krm \urm + \Crm \vrm + \Mrm \arm = \Frm$ (where
   $\vrm$ and $\arm$ are the velocity and acceleration computed by the time scheme).

**Your only responsibility is to declare the right terms.** Everything else is handled
by `_Simu` internally.

```{seealso}
- {ref}`howto-pipeline`
```

A {py:class}`~easyfea.simulations.Term` names one {ref}`operator <fem-operators>` and,
with a string of slot letters, where each array it returns belongs — one letter per
array:

| Letter | Goes to | Meaning                                        |
| ------ | ------- | ---------------------------------------------- |
| `K`    | $\Krm$  | stiffness, or the tangent of a non-linear term |
| `C`    | $\Crm$  | damping (parabolic / hyperbolic)               |
| `M`    | $\Mrm$  | mass (hyperbolic only)                         |
| `F`    | $\Frm$  | an external load, added as-is                  |
| `R`    | $\Frm$  | an **internal** force, so it is subtracted     |

So `Term("K", op)` is a stiffness, `Term("KR", op)` an operator returning a tangent
*and* an internal force, `Term("KF", op)` a tangent and a load.

{py:func}`~easyfea.simulations.integrate_terms` takes care of the rest: contributions
**accumulate** when several terms target one element group, the 2D `thickness` is
applied once, and a term filling a **single** slot also gets its residual —
$-\Krm_e \urm_t$, $-\Crm_e \vrm_t$, $-\Mrm_e \arm_t$ — contracted for it, since one slot
means the contribution is linear in that field. Add `constant=True` when a contribution
does not depend on the solution: it is then built once and reused across Newton
iterations and time steps, until one of its arguments changes. So a constant term must
get everything it reads through its arguments — a plain operator such as `bilinear.uv`
with `coef=self.rho`, never a bound method, which `Term` refuses.

To inspect what it built, filter its flat list of contributions, one per term, element
group and slot, unsummed:

```python
from easyfea.simulations import integrate_terms

x = {problem_type: simu._get_u(problem_type)}  # the trial solution to integrate at
list_contribution = integrate_terms(simu, simu.get_terms(x, problem_type), problem_type)
K_es = [
    contribution.array
    for contribution in list_contribution
    if contribution.slot == "K" and contribution.block == (rows, cols)
]
coefs = [
    contribution.coef for contribution in list_contribution if contribution.slot == "K"
]
```

`rows` and `cols` are both `problem_type` unless the term's `problem_types` says
otherwise; `contribution.coef` (thickness times the term's scale) is not applied to
`contribution.array`.

```{warning}
A **non-linear** problem needs no special handling here: put the tangent in `K`
and the internal force in `R`, and the residual follows. See
[`Hyperelastic.get_terms`](https://github.com/matnoel/EasyFEA/blob/main/EasyFEA/simulations/_hyperelastic.py)
for a worked finite-deformation example,
{ref}`howto-pipeline-nonlinear-operators` for how the tangent and damping terms
are weighted into the time scheme, and
{ref}`easyfea-examples-hyperelasticity` for the corresponding examples.
```

#### The `group_elem.Get_*` interface

Writing an operator of your own — the integration hands it one `group_elem` at a time —
means reading its integration data through three functions, each taking a
{py:class}`~easyfea.fem.MatrixType`:

```python
from easyfea.fem import MatrixType

# weighted Jacobians: shape (ne, nq)
wj_e_q = group_elem.get_weighted_jacobian(matrix_type)

# shape function gradients: shape (ne, nq, dim, npe)
dN_e_q = group_elem.get_shape_derivatives(matrix_type, 1)

# shape functions (reaction term): shape (ne, nq, npe, npe)
N_e_q  = group_elem.get_reaction_part(matrix_type)
```

The choice of `MatrixType` must match the **integrand form**:

| Integrand                 | `MatrixType`      | Typical use                                 |
| ------------------------- | ----------------- | ------------------------------------------- |
| $\nabla N \cdot \nabla N$ | `MatrixType.RIGI` | Stiffness, damping ($\Krm$, $\Crm$)         |
| $N \cdot N$               | `MatrixType.MASS` | Mass, reaction, capacity ($\Mrm$, $\Crm_t$) |

**Using the wrong matrix type causes under- or over-integration.** `RIGI` and `MASS`
select different quadrature rules: `RIGI` uses a rule exact for the polynomial degree of
$\nabla N \nabla N$, while `MASS` uses a higher rule suited to $N N$. Applying `RIGI` to
an $N N$ form **under-integrates** it (too few quadrature points, quadrature error);
applying `MASS` to a $\nabla N \nabla N$ form **over-integrates** it (unnecessary cost
but also potential numerical issues with some element types). Either mistake silently
produces wrong matrices.

These arrays are {py:class}`~easyfea.fem.FeArray` objects: they cover all `ne` elements
and `pg` quadrature points simultaneously. **No Python loops** are needed. Intermediate
quantities such as `jacobian_e_q` are computed once and cached on the group element
object via a cache decorator, so repeated calls are free.

#### Example: thermal stiffness and capacity matrices

The following example assembles both the conductivity matrix $K_t$
($\int_\Omega k \, \nabla t \cdot \nabla \delta t \, \dO$ — a $\nabla N \nabla N$ form)
and the heat capacity matrix $C_t$ ($\int_\Omega \rho c \, t \, \delta t \, \dO$ — an
$N N$ form).

Both forms already exist in {py:mod}`~easyfea.fem.operators.bilinear`, so neither the
quadrature nor the quadrature-point summation has to be written by hand — this is
essentially all of {py:class}`~easyfea.simulations.Thermal`'s assembly:

```python
from easyfea.fem import operators
from easyfea.simulations import Term

def get_terms(self, x, problem_type=None):
    model = self.thermal_model

    return [
        # conductivity — ∫ k ∇t·∇δt dΩ  (∇N·∇N form)
        Term("K", operators.bilinear.grad_u_grad_v, coef=model.k),
        # capacity — ∫ ρc t·δt dΩ  (N·N form, one dof per node)
        Term("C", operators.bilinear.uv, coef=self.rho * model.c, num_dofs_per_node=1),
    ]
```

No mass term: the thermal problem has no inertia. No load term either — volumetric
sources are applied as Neumann boundary conditions. For structural dynamics you would
add `Term("M", operators.bilinear.uv, coef=self.rho, num_dofs_per_node=self.dim)`.

```{warning}
Neither term passes `dim=`, so each is integrated over the groups of the mesh's own
dimension. Do not pass `dim=self.dim`: that is the *field* dimension (dofs per node,
`1` for a thermal problem), not the mesh dimension, so it would silently assemble over
the `SEG2` boundary edges of a 2D mesh instead of its `QUAD4` cells.
```

Each operator returns the element matrix already integrated, of shape
`(ne, npe·dpn, npe·dpn)`, and picks the `MatrixType` its form requires — `RIGI` for
{py:func}`~easyfea.fem.operators.bilinear.grad_u_grad_v`, `MASS` for
{py:func}`~easyfea.fem.operators.bilinear.uv` — so the under- and over-integration
mistake described above cannot be made by accident. Pass `matrix_type=` explicitly only
to override that choice deliberately.

`coef` is not restricted to a scalar: it broadcasts from `(ne,)`, `(nq,)` or `(ne, nq)`,
which is how a spatially varying conductivity or a temperature-dependent capacity is
supplied.

```{tip}
Reach for an existing operator first — the catalogue of
{py:mod}`~easyfea.fem.operators.bilinear`,
{py:mod}`~easyfea.fem.operators.linear` and
{py:mod}`~easyfea.fem.operators.nonlinear` forms is in {ref}`fem-operators`.
Write the quadrature by hand only for a form the module does not cover, and
prefer adding it there over inlining it in a simulation, so the next
simulation needing it gets it too.
```

```{note}
Declare only the terms the formulation actually has: a parabolic problem
(heat equation) needs a `C` term, a hyperbolic one (structural dynamics) both
`C` and `M`. A slot with no term is simply absent from the system.
```

```{note}
Implementing `get_terms` requires familiarity with FEM
formulations.  For most new physics, the weak-form approach described above
is simpler and should be preferred.
```
