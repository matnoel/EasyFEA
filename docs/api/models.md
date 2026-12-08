(models)=

# Models

The {py:mod}`easyfea.models` module provides essential tools for creating and managing
models. These models are used to build {py:class}`~easyfea.simulations._Simu` instances
and mainly contain material parameters.

In the simulation workflow, `models` is the **third step**: once the mesh exists, a
model encapsulates the physics and material constants (Young's modulus, thermal
conductivity, fracture toughness, …) before being passed to the simulation constructor.

With this module, you can construct:

(models-elastic)=

- Linear elastic materials, such as {py:class}`~easyfea.models.elastic.Isotropic`,
  {py:class}`~easyfea.models.elastic.TransverselyIsotropic`,
  {py:class}`~easyfea.models.elastic.Orthotropic`, and
  {py:class}`~easyfea.models.elastic.Anisotropic`, in
  {py:class}`models.elastic <easyfea.models.elastic>`.

(models-hyperelastic)=

- Nonlinear hyperelastic materials, such as
  {py:class}`~easyfea.models.hyperelastic.NeoHookean`,
  {py:class}`~easyfea.models.hyperelastic.CiarletGeymonat`,
  {py:class}`~easyfea.models.hyperelastic.MooneyRivlin`,
  {py:class}`~easyfea.models.hyperelastic.SaintVenantKirchhoff`, and
  {py:class}`~easyfea.models.hyperelastic.HolzapfelOgden`, in
  {py:class}`models.hyperelastic <easyfea.models.hyperelastic>`.

(models-inelastic)=

- Small-strain materials whose stress depends on the *history* of strain — plasticity,
  viscoplasticity and viscoelasticity — as a
  {py:class}`~easyfea.models.inelastic._Behavior`: one `update` and one `stress` written
  at one 3D point, in `jax.numpy`, from which EasyFEA derives the tangent and handles
  2D. Shipped: {py:class}`~easyfea.models.inelastic.Plasticity` on any surface from
  {py:class}`~easyfea.models.inelastic.yield_surfaces` with any hardening from
  {py:class}`~easyfea.models.inelastic.isotropic_hardening`,
  {py:class}`~easyfea.models.inelastic.Norton`,
  {py:class}`~easyfea.models.inelastic.Chaboche` and
  {py:class}`~easyfea.models.inelastic.Maxwell`.
  {py:class}`~easyfea.models.inelastic.MaterialPoint` drives one at a single point, with
  no mesh and no solver. To write one, see {ref}`howto-models-inelastic-own`.

(models-beam)=

- Elastic beams with {py:class}`~easyfea.models.beam.Isotropic`, each with its
  formulation from {py:mod}`~easyfea.models.beam.formulations`, in
  {py:class}`models.beam <easyfea.models.beam>`.
- Phase-field materials with {py:class}`~easyfea.models.PhaseField`.
- Thermal materials with {py:class}`~easyfea.models.Thermal`.
- Weak forms with {py:class}`~easyfea.models.WeakForms`.

```{seealso}
- {ref}`howto-models`
```

## Models API

```{eval-rst}
.. automodule:: easyfea.models
    :imported-members:
.. automodule:: easyfea.models.elastic
    :imported-members:
.. automodule:: easyfea.models.hyperelastic
    :imported-members:
.. automodule:: easyfea.models.inelastic
    :imported-members:
.. automodule:: easyfea.models.inelastic.yield_surfaces
.. automodule:: easyfea.models.inelastic.isotropic_hardening
.. automodule:: easyfea.models.beam
    :imported-members:
.. automodule:: easyfea.models.beam.formulations
```
