(models)=

# Models

The {py:mod}`EasyFEA.models` module provides essential tools for creating and managing
models. These models are used to build {py:class}`~EasyFEA.Simulations._Simu` instances
and mainly contain material parameters.

In the simulation workflow, `models` is the **third step**: once the mesh exists, a
model encapsulates the physics and material constants (Young's modulus, thermal
conductivity, fracture toughness, …) before being passed to the simulation constructor.

With this module, you can construct:

(models-elastic)=

- Linear elastic materials, such as {py:class}`~EasyFEA.models.elastic.Isotropic`,
  {py:class}`~EasyFEA.models.elastic.TransverselyIsotropic`,
  {py:class}`~EasyFEA.models.elastic.Orthotropic`, and
  {py:class}`~EasyFEA.models.elastic.Anisotropic`, in
  {py:class}`models.elastic <EasyFEA.models.elastic>`.

(models-hyperelastic)=

- Nonlinear hyperelastic materials, such as
  {py:class}`~EasyFEA.models.hyperelastic.NeoHookean`,
  {py:class}`~EasyFEA.models.hyperelastic.CiarletGeymonat`,
  {py:class}`~EasyFEA.models.hyperelastic.MooneyRivlin`,
  {py:class}`~EasyFEA.models.hyperelastic.SaintVenantKirchhoff`, and
  {py:class}`~EasyFEA.models.hyperelastic.HolzapfelOgden`, in
  {py:class}`models.hyperelastic <EasyFEA.models.hyperelastic>`.

(models-inelastic)=

- Small-strain materials whose stress depends on the *history* of strain — plasticity,
  viscoplasticity and viscoelasticity — as a
  {py:class}`~EasyFEA.models.inelastic._Behavior`: one `update` and one `stress` written
  at one 3D point, in `jax.numpy`, from which EasyFEA derives the tangent and handles
  2D. Shipped: {py:class}`~EasyFEA.models.inelastic.Plasticity` on any surface from
  {py:class}`~EasyFEA.models.inelastic.yield_surfaces` with any hardening from
  {py:class}`~EasyFEA.models.inelastic.isotropic_hardening`,
  {py:class}`~EasyFEA.models.inelastic.Norton`,
  {py:class}`~EasyFEA.models.inelastic.Chaboche` and
  {py:class}`~EasyFEA.models.inelastic.Maxwell`.
  {py:class}`~EasyFEA.models.inelastic.MaterialPoint` drives one at a single point, with
  no mesh and no solver. To write one, see {ref}`howto-models-inelastic-own`.

(models-beam)=

- Elastic beams with {py:class}`~EasyFEA.models.beam.Isotropic`, each with its
  formulation from {py:mod}`~EasyFEA.models.beam.formulations`, in
  {py:class}`models.beam <EasyFEA.models.beam>`.
- Phase-field materials with {py:class}`~EasyFEA.models.PhaseField`.
- Thermal materials with {py:class}`~EasyFEA.models.Thermal`.
- Weak forms with {py:class}`~EasyFEA.models.WeakForms`.

```{seealso}
- {ref}`howto-models`
```

## Models API

```{eval-rst}
.. automodule:: EasyFEA.models
    :imported-members:
.. automodule:: EasyFEA.models.elastic
    :imported-members:
.. automodule:: EasyFEA.models.hyperelastic
    :imported-members:
.. automodule:: EasyFEA.models.inelastic
    :imported-members:
.. automodule:: EasyFEA.models.inelastic.yield_surfaces
.. automodule:: EasyFEA.models.inelastic.isotropic_hardening
.. automodule:: EasyFEA.models.beam
    :imported-members:
.. automodule:: EasyFEA.models.beam.formulations
```
