(howto-models)=

# Create a model

A **model** encapsulates the material parameters and physics of a simulation
({py:class}`~EasyFEA.Simulations._Simu`) and is accessible in the
{py:mod}`EasyFEA.Models` namespace.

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

### {py:class}`~EasyFEA.Models.Elastic.Isotropic`

Defined by Young's modulus `E` and Poisson's ratio `v`:

```python
from EasyFEA import Models

# 2D plane stress (default), steel
mat = Models.Elastic.Isotropic(dim=2, E=210000, v=0.3, planeStress=True, thickness=1.0)

# 3D
mat3d = Models.Elastic.Isotropic(dim=3, E=210000, v=0.3)
```

`planeStress=True` (default) applies the plane-stress assumption in 2D. Set
`planeStress=False` for plane strain.

### {py:class}`~EasyFEA.Models.Elastic.TransverselyIsotropic`

One isotropic plane (T, R) with a distinct longitudinal direction `L`:

```python
from EasyFEA import Models

mat = Models.Elastic.TransverselyIsotropic(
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

### {py:class}`~EasyFEA.Models.Elastic.Orthotropic`

Three distinct material axes, each with its own Young's modulus, shear modulus, and
Poisson ratio:

```python
from EasyFEA import Models

mat = Models.Elastic.Orthotropic(
    dim=3,
    E1=12000, E2=800, E3=500,
    G23=200, G13=300, G12=400,
    v23=0.3, v13=0.25, v12=0.4,
    axis_1=(1, 0, 0),
    axis_2=(0, 1, 0),
)
```

### {py:class}`~EasyFEA.Models.Elastic.Anisotropic`

Provide the full stiffness matrix `C` in the global frame: a (6, 6), or a (3, 3) in 2D
plane strain. A C known in a material frame is rotated first:

```python
import numpy as np
from EasyFEA import Models

C_material = np.eye(6) * 210000  # example — replace with your actual matrix
P = Models.Get_Pmat(np.array([1.0, 1.0, 0.0]), np.array([-1.0, 1.0, 0.0]))
C = Models.Apply_Pmat(P, C_material)
mat = Models.Elastic.Anisotropic(dim=3, C=C, useVoigtNotation=False)
```

`mat.Set_C(C, useVoigtNotation)` changes it afterwards; `mat.C` is read-only.

______________________________________________________________________

## Hyperelastic models

### {py:class}`~EasyFEA.Models.HyperElastic.NeoHookean`

```python
from EasyFEA import Models

mat = Models.HyperElastic.NeoHookean(dim=2, K=100000, thickness=1.0)
```

### {py:class}`~EasyFEA.Models.HyperElastic.MooneyRivlin`

```python
from EasyFEA import Models

mat = Models.HyperElastic.MooneyRivlin(dim=2, K1=80000, K2=20000, K=0.0)
```

### {py:class}`~EasyFEA.Models.HyperElastic.SaintVenantKirchhoff`

```python
from EasyFEA import Models

E, nu = 210000.0, 0.3
lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))
mu    = E / (2 * (1 + nu))

mat = Models.HyperElastic.SaintVenantKirchhoff(dim=3, lmbda=lmbda, mu=mu)
```

### {py:class}`~EasyFEA.Models.HyperElastic.HolzapfelOgden`

For fiber-reinforced soft tissues with two fiber families:

```python
import numpy as np
from EasyFEA import Models

mat = Models.HyperElastic.HolzapfelOgden(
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

An inelastic model is a {py:class}`~EasyFEA.Models.InElastic._Behavior`, driven by
{py:class}`~EasyFEA.Simulations.InElastic`, and relies on [JAX](https://docs.jax.dev),
an optional dependency: `pip install EasyFEA[jax]`. It takes an elastic model, whose
`dim`, `planeStress` and `thickness` it keeps:

```python
from EasyFEA import Models

# plasticity: any surface from Yield, any hardening from IsotropicHardening
mat = Models.InElastic.Plasticity(
    Models.Elastic.Isotropic(2, E=210e3, v=0.3, planeStress=True),
    Models.InElastic.Yield.VonMises(sigma_y=250.0),
    Models.InElastic.IsotropicHardening.Voce(Q=100.0, b=10.0),
)

# viscoelasticity: one g and one tau per Maxwell branch
mat = Models.InElastic.Maxwell(
    Models.Elastic.Isotropic(3, E=210e3, v=0.3), g=[0.3, 0.2], tau=[1.0, 10.0]
)
```

{py:class}`~EasyFEA.Models.InElastic.Norton` and
{py:class}`~EasyFEA.Models.InElastic.Chaboche` follow the same pattern.

(howto-models-inelastic-own)=

### Write a behavior

Subclass {py:class}`~EasyFEA.Models.InElastic._Behavior` and write the material at **one
3D point**, in `jax.numpy`:

- `Internals`: a `NamedTuple` of the internal variables, whose defaults are the virgin
  material.
- `Stress(eps, z)`: the stress under the internal state `z`.
- `Update(eps, z, dt)`: from the internal state at the last converged step, the stress
  and the new internal state.

Strains and stresses are `(6,)` Kelvin–Mandel vectors
$[xx,\, yy,\, zz,\, \sqrt{2}\,yz,\, \sqrt{2}\,xz,\, \sqrt{2}\,xy]$. EasyFEA lifts
`Update` to every Gauss point, derives the consistent tangent by `jax.jacfwd`, and
handles plane strain and plane stress. An implicit update solves its residual with
{py:func}`~EasyFEA.Models.InElastic.Newton`, which is differentiable through its root,
so there is no Jacobian to write:

```python
from typing import NamedTuple

import jax
from EasyFEA.Models.InElastic import (
    _Behavior, Newton, Von_Mises_stress, ZERO_TENSOR, ZERO_SCALAR,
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

    def Stress(self, eps, z):
        return self.C @ (eps - z.eps_p)  # C: the 3D stiffness, even in 2D

    def Update(self, eps, z, dt):
        def f(sig, p):
            return Von_Mises_stress(sig) - self.sigma_y - self.H * p

        def Residual(new):
            sig = self.Stress(eps, new)
            N = jax.grad(f)(sig, new.p)
            return LinearHardening.Internals(
                eps_p=new.eps_p - z.eps_p - (new.p - z.p) * N,
                p=f(sig, new.p) / self.sigma_y,
            )

        flows = f(self.Stress(eps, z), z.p) > 0  # elsewhere, the internal state stays z
        new = Newton(Residual, z, flows)
        return self.Stress(eps, new), new
```

This one matches {py:class}`~EasyFEA.Models.InElastic.Plasticity` with
{py:class}`~EasyFEA.Models.InElastic.Yield.VonMises` and
{py:class}`~EasyFEA.Models.InElastic.IsotropicHardening.Linear` to roundoff.

- **Check it at one point** with {py:class}`~EasyFEA.Models.InElastic.MaterialPoint`, no
  mesh and no solver:
  `MaterialPoint(LinearHardening(Isotropic(3, E=210e3, v=0.3), 250.0, 1e3)).Run(strain={"xx": path})`,
  with a 3D elastic model.
- **Parameters** are plain attributes: after changing one, call `Need_Update()` to
  rebuild the kernel; modifying the elastic model does it for you.
- **External variables**, such as a temperature, are declared like the internal ones, as
  the fields of a `NamedTuple` `Externals`, and read as keywords by `Update` and
  `Stress`. They have no defaults: a reference value, such as the temperature at which
  there is no thermal strain, is a parameter. The simulation sets them with
  {py:func}`~EasyFEA.Simulations._Simu.Set_external` (see
  {ref}`sphx_glr_examples_Inelasticity_ThermoElasticity.py`).
- **An internal state sized by the instance**, such as one strain per Maxwell branch:
  override {py:func}`~EasyFEA.Models.InElastic._Behavior.Virgin_internals`.

```{seealso}
- {ref}`simulations-inelastic` — how the simulation drives a behavior
- {ref}`easyfea-examples-inelasticity`
```

______________________________________________________________________

(howto-models-beam)=

## Beam models

A {py:class}`~EasyFEA.Models.Beam.Isotropic` beam takes its neutral line, a 2D mesh of
its cross-section and its formulation, the beam element:
{py:data}`~EasyFEA.Models.Beam.Formulations.EulerBernoulli` (default) or
{py:data}`~EasyFEA.Models.Beam.Formulations.Timoshenko`. The beams of a structure can
differ:

```python
from EasyFEA import Mesher, Models, Simulations
from EasyFEA.geoms import Domain, Line

contour = Domain((0, 0), (13, 13))
section = contour.mesh_2d()
line = Line((0, 0), (120, 0), 12)

beam = Models.Beam.Isotropic(
    2,
    line,
    section,
    E=210e3,
    v=0.3,
    formulation=Models.Beam.Formulations.Timoshenko,
)

list_beam = [beam]
mesh = Mesher().mesh_beams(list_beam)
simu = Simulations.Beam(mesh, list_beam)
```

(howto-models-beam-own)=

### Write a formulation

Write two module-level functions `N(groupElem, dim, matrixType)` and
`B(groupElem, dim, matrixType)`, the local N and B, valid at any rule (rows
`BeamFormulation.UNKNOWNS` and `BeamFormulation.STRAINS`, 0 on a strain the element
lacks), then pass `BeamFormulation(N, B)`, from
{py:mod}`~EasyFEA.Models.Beam.Formulations`, to a beam as any other.

______________________________________________________________________

## Thermal model

A {py:class}`~EasyFEA.Models.Thermal` model is defined by thermal conductivity `k` and,
for transient problems, heat capacity `c`:

```python
from EasyFEA import Models

# static (k only)
mat = Models.Thermal(k=1.0)

# transient (k + c)
mat_transient = Models.Thermal(k=1.0, c=500.0, thickness=1.0)
```

______________________________________________________________________

## Phase-field model

{py:class}`~EasyFEA.Models.PhaseField` wraps an {py:class}`~EasyFEA.Models.Elastic`
model and adds the fracture parameters:

```python
from EasyFEA import Models

mat_elas = Models.Elastic.Isotropic(dim=2, E=210000, v=0.3)

mat = Models.PhaseField(
    material=mat_elas,
    split=Models.PhaseField.SplitType.Bourdin,   # energy split
    regularization=Models.PhaseField.ReguType.AT2,
    Gc=0.07,   # critical energy release rate [J/m²]
    l0=0.01,   # half crack width [m]
)
```

______________________________________________________________________

## WeakForms model

{py:class}`~EasyFEA.Models.WeakForms` takes the bilinear and linear form functions
defined with `@BiLinearForm` / `@LinearForm` decorators:

```python
from EasyFEA.fem import Field, BiLinearForm

field = Field(mesh.group_elem, Ndpn=1)

@BiLinearForm
def a(u: Field, v: Field):
    return u.grad.dot(v.grad)

model = Models.WeakForms(field, computeK=a)
```

______________________________________________________________________

(howto-models-heterogeneous)=

## Heterogeneous parameters

A model parameter is a scalar, an `(Ne,)` array (one value per element) or an
`(Ne, nPg)` array (one value per Gauss point), `Ne` and `nPg` being those of the mesh's
element group. Both shapes plot as element values with `nodeValues=False`.

### Per element, from tags

```{eval-rst}
.. jupyter-execute::

    import numpy as np
    from EasyFEA import ElemType, Matplotlib, Models
    from EasyFEA.geoms import Circle, Domain

    domain = Domain((0, 0), (1, 1), 1 / 20)
    inclusion = Circle((0.5, 0.5), 0.4, 1 / 20, is_filled=True)
    mesh = domain.mesh_2d([inclusion], ElemType.TRI6)  # tags S0 (matrix), S1 (inclusion)

    E = np.full(mesh.num_elements, 1.0)
    E[mesh.elements_tags(["S1"])] = 50.0
    material = Models.Elastic.Isotropic(2, E, v=0.3)

    Matplotlib.Plot(mesh, E, nodeValues=False, title="E (Ne,)")
```

### Per Gauss point, from coordinates

The Gauss points are those of the matrix the parameter enters: `MatrixType.rigi` for a
stiffness.

```{eval-rst}
.. jupyter-execute::

    from EasyFEA import MatrixType

    x_e_pg = mesh.group_elem.get_quadrature_coordinates(MatrixType.rigi)[..., 0]  # (Ne, nPg)
    E = 1.0 + 49.0 * x_e_pg
    material = Models.Elastic.Isotropic(2, E, v=0.3)

    Matplotlib.Plot(mesh, E, nodeValues=False, title="E (Ne, nPg)")
```

In 3D, `PyVista.Plot(mesh, E, nodeValues=False)` plots the same.

### Mixed meshes: one model per group

When the mesh's main dimension has several element groups (e.g. QUAD8 + TRI6, HEXA27 +
PRISM18), an array fits one group only, and built-in simulations take a single model.
One way to do it, among others: build one model per group, then override `Get_terms` to
restrict one {py:class}`~EasyFEA.Simulations.Term` to each group with `groupElem=` (see
{ref}`howto-new-simulation-extend`). Three points:

- the per-group dispatch happens in `Get_terms`, nowhere else;
- the simulation still needs one model at construction: give it any of them, here the
  first;
- every model must share the same `thickness`: every group is scaled by the given
  model's.

On the dam of {ref}`sphx_glr_examples_LinearizedElasticity_Elas3.py`, with stiffer
triangles (`(Ne,)` values here; `(Ne, nPg)` values work the same):

```{eval-rst}
.. jupyter-execute::

    from EasyFEA import Simulations
    from EasyFEA.fem import operators, _GroupElem
    from EasyFEA.geoms import Points
    from EasyFEA.Simulations import Term

    h = 180
    contour = Points([(0, 0), (h, 0), (0, h)], h / 10)
    mesh = contour.mesh_2d([], ElemType.QUAD8)  # QUAD8 + TRI6

    materials: dict[_GroupElem, Models.Elastic.Isotropic] = {}
    for groupElem in mesh.get_list_group_elem():
        value = 15e9 if groupElem.topology == "QUAD" else 30e9
        E = np.full(groupElem.num_elements, value)
        materials[groupElem] = Models.Elastic.Isotropic(
            2,
            E,
            v=0.25,
            planeStress=False,
            thickness=2 * h,
        )


    class MixedElastic(Simulations.Elastic):

        def __init__(self, mesh, materials):
            super().__init__(mesh, next(iter(materials.values())))
            self._materials = materials

        def Get_terms(self, x, problemType=None):
            return [
                Term(
                    "K",
                    operators.bilinear.linearized_elasticity,
                    groupElem=groupElem,
                    C=material.C,
                    constant=True,
                )
                for groupElem, material in self._materials.items()
            ]


    nodesClamped = mesh.nodes_conditions(lambda x, y, z: y == 0)
    nodesWater = mesh.nodes_conditions(lambda x, y, z: x == 0)

    simu = MixedElastic(mesh, materials)
    simu.add_dirichlet(nodesClamped, [0, 0], ["x", "y"])
    simu.add_surfLoad(nodesWater, [lambda x, y, z: 1000 * 9.81 * (h - y)], ["x"])
    simu.add_volumeLoad(mesh.nodes, [-2400 * 9.81], ["y"])
    simu.Solve()

    E = {g: m.E for g, m in materials.items()}  # a {groupElem: values} dict plots as is
    Matplotlib.Plot(simu, E, nodeValues=False, title="E per group")
    Matplotlib.Plot(simu, "uy")
```

Overriding `Get_terms` replaces the built-in terms: add back the ones you need (mass,
Rayleigh damping, ...), one per group. `simu.material` is the first group's model, so
post-processing that reads it is only right on that group.
