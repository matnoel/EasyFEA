(howto-models)=

# Create a model

A **model** encapsulates the material parameters and physics of a simulation
({py:class}`~easyfea.simulations._Simu`) and is accessible in the
{py:mod}`easyfea.models` namespace.

```{seealso}
- {ref}`models` API
```

______________________________________________________________________

## Linear elastic models

All elastic models expose a `.C` property: the **stiffness tensor in Kelvin–Mandel
notation**, a symmetric positive-definite matrix that maps strains
$\boldsymbol{\varepsilon}$ to stresses $\boldsymbol{\sigma}$:

$$
\boldsymbol{\sigma} = \Crm \, \boldsymbol{\varepsilon}
$$

- In 2D: $\Crm$ is $(3 \times 3)$, with components
  $[\sigma_{xx},\, \sigma_{yy},\, \sqrt{2}\,\sigma_{xy}]$.
- In 3D: $\Crm$ is $(6 \times 6)$, with components
  $[\sigma_{xx},\, \sigma_{yy},\, \sigma_{zz},\, \sqrt{2}\,\sigma_{yz},\, \sqrt{2}\,\sigma_{xz},\, \sqrt{2}\,\sigma_{xy}]$.

### {py:class}`~easyfea.models.elastic.Isotropic`

Defined by Young's modulus `E` and Poisson's ratio `v`:

```python
from easyfea import models

# 2D plane stress (default), steel
mat = models.elastic.Isotropic(dim=2, E=210000, v=0.3, plane_stress=True, thickness=1.0)

# 3D
mat3d = models.elastic.Isotropic(dim=3, E=210000, v=0.3)
```

`plane_stress=True` (default) applies the plane-stress assumption in 2D. Set
`plane_stress=False` for plane strain.

### {py:class}`~easyfea.models.elastic.TransverselyIsotropic`

One isotropic plane (T, R) with a distinct longitudinal direction `L`:

```python
from easyfea import models

mat = models.elastic.TransverselyIsotropic(
    dim=2,
    El=12000,    # longitudinal Young's modulus
    Et=800,      # transverse Young's modulus
    Gl=500,      # longitudinal shear modulus
    vl=0.3,      # longitudinal Poisson ratio
    vt=0.4,      # transverse Poisson ratio
    axis_l=(1, 0, 0),
    axis_t=(0, 1, 0),
)
```

### {py:class}`~easyfea.models.elastic.Orthotropic`

Three distinct material axes, each with its own Young's modulus, shear modulus, and
Poisson ratio:

```python
from easyfea import models

mat = models.elastic.Orthotropic(
    dim=3,
    E1=12000, E2=800, E3=500,
    G23=200, G13=300, G12=400,
    v23=0.3, v13=0.25, v12=0.4,
    axis_1=(1, 0, 0),
    axis_2=(0, 1, 0),
)
```

### {py:class}`~easyfea.models.elastic.Anisotropic`

Provide the full stiffness matrix `C` in the global frame: a (6, 6), or a (3, 3) in 2D
plane strain. A C known in a material frame is rotated first:

```python
import numpy as np
from easyfea import models

C_material = np.eye(6) * 210000  # example — replace with your actual matrix
P = models.get_pmat(np.array([1.0, 1.0, 0.0]), np.array([-1.0, 1.0, 0.0]))
C = models.apply_pmat(P, C_material)
mat = models.elastic.Anisotropic(dim=3, C=C, use_voigt_notation=False)
```

`mat.set_c(C, use_voigt_notation)` changes it afterwards; `mat.C` is read-only.

______________________________________________________________________

## Hyperelastic models

### {py:class}`~easyfea.models.hyperelastic.NeoHookean`

```python
from easyfea import models

mat = models.hyperelastic.NeoHookean(dim=2, K=100000, thickness=1.0)
```

### {py:class}`~easyfea.models.hyperelastic.MooneyRivlin`

```python
from easyfea import models

mat = models.hyperelastic.MooneyRivlin(dim=2, K1=80000, K2=20000, K=0.0)
```

### {py:class}`~easyfea.models.hyperelastic.SaintVenantKirchhoff`

```python
from easyfea import models

E, nu = 210000.0, 0.3
lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))
mu    = E / (2 * (1 + nu))

mat = models.hyperelastic.SaintVenantKirchhoff(dim=3, lmbda=lmbda, mu=mu)
```

### {py:class}`~easyfea.models.hyperelastic.HolzapfelOgden`

For fiber-reinforced soft tissues with two fiber families:

```python
import numpy as np
from easyfea import models

mat = models.hyperelastic.HolzapfelOgden(
    dim=3,
    C0=0.059, C1=8.0, C2=0.0,
    C3=18.6, C4=16.5, C5=0.0,
    C6=0.0, C7=0.0,
    K=100.0,
    Mu1=0.059, Mu2=0.059,
    T1=np.array([1, 0, 0]),   # fiber direction 1
    T2=np.array([0, 1, 0]),   # fiber direction 2
)
```

______________________________________________________________________

(howto-models-inelastic)=

## Inelastic models

An inelastic model is a {py:class}`~easyfea.models.inelastic._Behavior`, driven by
{py:class}`~easyfea.simulations.Inelastic`, and relies on [JAX](https://docs.jax.dev),
an optional dependency: `pip install easyfea[jax]`. It takes an elastic model, whose
`dim`, `plane_stress` and `thickness` it keeps:

```python
from easyfea import models

# plasticity: any surface from Yield, any hardening from IsotropicHardening
mat = models.inelastic.Plasticity(
    models.elastic.Isotropic(2, E=210e3, v=0.3, plane_stress=True),
    models.inelastic.yield_surfaces.VonMises(sigma_y=250.0),
    models.inelastic.isotropic_hardening.Voce(Q=100.0, b=10.0),
)

# viscoelasticity: one g and one tau per Maxwell branch
mat = models.inelastic.Maxwell(
    models.elastic.Isotropic(3, E=210e3, v=0.3), g=[0.3, 0.2], tau=[1.0, 10.0]
)
```

{py:class}`~easyfea.models.inelastic.Norton` and
{py:class}`~easyfea.models.inelastic.Chaboche` follow the same pattern.

(howto-models-inelastic-own)=

### Write a behavior

Subclass {py:class}`~easyfea.models.inelastic._Behavior` and write the material at **one
3D point**, in `jax.numpy`:

- `Internals`: a `NamedTuple` of the internal variables, whose defaults are the virgin
  material.
- `stress(eps, z)`: the stress under the internal state `z`.
- `update(eps, z, dt)`: from the internal state at the last converged step, the stress
  and the new internal state.

Strains and stresses are `(6,)` Kelvin–Mandel vectors
$[xx,\, yy,\, zz,\, \sqrt{2}\,yz,\, \sqrt{2}\,xz,\, \sqrt{2}\,xy]$. EasyFEA lifts
`update` to every quadrature point, derives the consistent tangent by `jax.jacfwd`, and
handles plane strain and plane stress. An implicit update solves its residual with
{py:func}`~easyfea.models.inelastic.Newton`, which is differentiable through its root,
so there is no Jacobian to write:

```python
from typing import NamedTuple

import jax
from easyfea.models.inelastic import (
    _Behavior, newton, compute_von_mises_stress, ZERO_TENSOR, ZERO_SCALAR,
)

class LinearHardening(_Behavior):
    """Von Mises plasticity with linear isotropic hardening."""

    class Internals(NamedTuple):
        eps_p: jax.Array = ZERO_TENSOR  # plastic strain
        p: jax.Array = ZERO_SCALAR      # accumulated plastic strain

    def __init__(self, elastic, sigma_y, H):
        super().__init__(elastic)
        self.sigma_y = sigma_y
        self.H = H

    def stress(self, eps, z):
        return self.C @ (eps - z.eps_p)  # C: the 3D stiffness, even in 2D

    def update(self, eps, z, dt):
        def f(sig, p):
            return compute_von_mises_stress(sig) - self.sigma_y - self.H * p

        def residual(new):
            sig = self.stress(eps, new)
            N = jax.grad(f)(sig, new.p)
            return LinearHardening.Internals(
                eps_p=new.eps_p - z.eps_p - (new.p - z.p) * N,
                p=f(sig, new.p) / self.sigma_y,
            )

        flows = f(self.stress(eps, z), z.p) > 0  # elsewhere, the internal state stays z
        new = newton(residual, z, flows)
        return self.stress(eps, new), new
```

This one matches {py:class}`~easyfea.models.inelastic.Plasticity` with
{py:class}`~easyfea.models.inelastic.yield_surfaces.VonMises` and
{py:class}`~easyfea.models.inelastic.isotropic_hardening.Linear` to roundoff.

- **Check it at one point** with {py:class}`~easyfea.models.inelastic.MaterialPoint`, no
  mesh and no solver:
  `MaterialPoint(LinearHardening(Isotropic(3, E=210e3, v=0.3), 250.0, 1e3)).run(strain={"xx": path})`,
  with a 3D elastic model.
- **Parameters** are plain attributes: after changing one, call `request_update()` to
  rebuild the kernel; modifying the elastic model does it for you.
- **External variables**, such as a temperature, are declared like the internal ones, as
  the fields of a `NamedTuple` `Externals`, and read as keywords by `update` and
  `stress`. They have no defaults: a reference value, such as the temperature at which
  there is no thermal strain, is a parameter. The simulation sets them with
  {py:func}`~easyfea.simulations._Simu.set_external` (see
  {ref}`sphx_glr_examples_Inelasticity_ThermoElasticity.py`).
- **An internal state sized by the instance**, such as one strain per Maxwell branch:
  override {py:func}`~easyfea.models.inelastic._Behavior.create_virgin_internals`.

```{seealso}
- {ref}`simulations-inelastic` — how the simulation drives a behavior
- {ref}`easyfea-examples-inelasticity`
```

______________________________________________________________________

(howto-models-beam)=

## Beam models

A {py:class}`~easyfea.models.beam.Isotropic` beam takes its neutral line, a 2D mesh of
its cross-section and its formulation, the beam element:
{py:data}`~easyfea.models.beam.formulations.EulerBernoulli` (default) or
{py:data}`~easyfea.models.beam.formulations.Timoshenko`. The beams of a structure can
differ:

```python
from easyfea import Mesher, models, simulations
from easyfea.geoms import Domain, Line

contour = Domain((0, 0), (13, 13))
section = contour.create_mesh_2d()
line = Line((0, 0), (120, 0), 12)

beam = models.beam.Isotropic(
    2,
    line,
    section,
    E=210e3,
    v=0.3,
    formulation=models.beam.formulations.Timoshenko,
)

list_beam = [beam]
mesh = Mesher().create_mesh_beams(list_beam)
simu = simulations.Beam(mesh, list_beam)
```

(howto-models-beam-own)=

### Write a formulation

Write two module-level functions `N(group_elem, dim, matrix_type)` and
`B(group_elem, dim, matrix_type)`, the local N and B, valid at any rule (rows
`BeamFormulation.UNKNOWNS` and `BeamFormulation.STRAINS`, 0 on a strain the element
lacks), then pass `BeamFormulation(N, B)`, from
{py:mod}`~easyfea.models.beam.formulations`, to a beam as any other.

______________________________________________________________________

## Thermal model

A {py:class}`~easyfea.models.Thermal` model is defined by thermal conductivity `k` and,
for transient problems, heat capacity `c`:

```python
from easyfea import models

# static (k only)
mat = models.Thermal(k=1.0)

# transient (k + c)
mat_transient = models.Thermal(k=1.0, c=500.0, thickness=1.0)
```

______________________________________________________________________

## Phase-field model

{py:class}`~easyfea.models.PhaseField` wraps an {py:class}`~easyfea.models.elastic`
model and adds the fracture parameters:

```python
from easyfea import models

mat_elas = models.elastic.Isotropic(dim=2, E=210000, v=0.3)

mat = models.PhaseField(
    material=mat_elas,
    split=models.PhaseField.SplitType.BOURDIN,   # energy split
    regularization=models.PhaseField.ReguType.AT2,
    Gc=0.07,   # critical energy release rate [J/m²]
    l0=0.01,   # half crack width [m]
)
```

______________________________________________________________________

## WeakForms model

{py:class}`~easyfea.models.WeakForms` takes the bilinear and linear form functions
defined with `@BiLinearForm` / `@LinearForm` decorators:

```python
from easyfea.fem import Field, BiLinearForm

field = Field(mesh.group_elem, num_dofs_per_node=1)

@BiLinearForm
def a(u: Field, v: Field):
    return u.grad.dot(v.grad)

model = models.WeakForms(field, compute_k=a)
```

______________________________________________________________________

(howto-models-heterogeneous)=

## Heterogeneous parameters

A model parameter is a scalar, an `(ne,)` array (one value per element) or an `(ne, nq)`
array (one value per quadrature point), `ne` and `nq` being those of the mesh's element
group. Both shapes plot as element values with `at_nodes=False`.

### Per element, from tags

```{eval-rst}
.. jupyter-execute::

    import numpy as np
    from easyfea import ElemType, viz, models
    from easyfea.geoms import Circle, Domain

    domain = Domain((0, 0), (1, 1), 1 / 20)
    inclusion = Circle((0.5, 0.5), 0.4, 1 / 20, is_filled=True)
    mesh = domain.create_mesh_2d([inclusion], ElemType.TRI6)  # tags S0 (matrix), S1 (inclusion)

    E = np.full(mesh.num_elements, 1.0)
    E[mesh.get_elements_tags(["S1"])] = 50.0
    material = models.elastic.Isotropic(2, E, v=0.3)

    viz.matplotlib.plot(mesh, E, at_nodes=False, title="E (ne,)")
```

### Per quadrature point, from coordinates

The quadrature points are those of the matrix the parameter enters: `MatrixType.RIGI`
for a stiffness.

```{eval-rst}
.. jupyter-execute::

    from easyfea import MatrixType

    x_e_q = mesh.group_elem.get_quadrature_coordinates(MatrixType.RIGI)[..., 0]  # (ne, nq)
    E = 1.0 + 49.0 * x_e_q
    material = models.elastic.Isotropic(2, E, v=0.3)

    viz.matplotlib.plot(mesh, E, at_nodes=False, title="E (ne, nq)")
```

In 3D, `viz.pyvista.plot(mesh, E, at_nodes=False)` plots the same.

### Mixed meshes: one model per group

When the mesh's main dimension has several element groups (e.g. QUAD8 + TRI6, HEXA27 +
PRISM18), an array fits one group only, and built-in simulations take a single model.
One way to do it, among others: build one model per group, then override `get_terms` to
restrict one {py:class}`~easyfea.simulations.Term` to each group with `group_elem=` (see
{ref}`howto-new-simulation-extend`). Three points:

- the per-group dispatch happens in `get_terms`, nowhere else;
- the simulation still needs one model at construction: give it any of them, here the
  first;
- every model must share the same `thickness`: every group is scaled by the given
  model's.

On the dam of {ref}`sphx_glr_examples_LinearizedElasticity_Elas3.py`, with stiffer
triangles (`(ne,)` values here; `(ne, nq)` values work the same):

```{eval-rst}
.. jupyter-execute::

    from easyfea import simulations
    from easyfea.fem import operators, _GroupElem
    from easyfea.geoms import Points
    from easyfea.simulations import Term

    h = 180
    contour = Points([(0, 0), (h, 0), (0, h)], h / 10)
    mesh = contour.create_mesh_2d([], ElemType.QUAD8)  # QUAD8 + TRI6

    materials: dict[_GroupElem, models.elastic.Isotropic] = {}
    for group_elem in mesh.get_list_group_elem():
        value = 15e9 if group_elem.topology == "QUAD" else 30e9
        E = np.full(group_elem.num_elements, value)
        materials[group_elem] = models.elastic.Isotropic(
            2,
            E,
            v=0.25,
            plane_stress=False,
            thickness=2 * h,
        )


    class MixedElastic(simulations.Elastic):

        def __init__(self, mesh, materials):
            super().__init__(mesh, next(iter(materials.values())))
            self._materials = materials

        def get_terms(self, x, problem_type=None):
            return [
                Term(
                    "K",
                    operators.bilinear.linearized_elasticity,
                    group_elem=group_elem,
                    C=material.C,
                    constant=True,
                )
                for group_elem, material in self._materials.items()
            ]


    nodes_clamped = mesh.get_nodes_where(lambda x, y, z: y == 0)
    nodes_water = mesh.get_nodes_where(lambda x, y, z: x == 0)

    simu = MixedElastic(mesh, materials)
    simu.add_dirichlet(nodes_clamped, [0, 0], ["x", "y"])
    simu.add_surface_load(nodes_water, [lambda x, y, z: 1000 * 9.81 * (h - y)], ["x"])
    simu.add_volume_load(mesh.nodes, [-2400 * 9.81], ["y"])
    simu.solve()

    E = {g: m.E for g, m in materials.items()}  # a {group_elem: values} dict plots as is
    viz.matplotlib.plot(simu, E, at_nodes=False, title="E per group")
    viz.matplotlib.plot(simu, "uy")
```

Overriding `get_terms` replaces the built-in terms: add back the ones you need (mass,
Rayleigh damping, ...), one per group. `simu.material` is the first group's model, so
post-processing that reads it is only right on that group.
