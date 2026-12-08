.. _easyfea-examples-inelasticity:

Inelastic simulations
=====================

Scripts that demonstrate small-strain materials whose stress depends on the history of strain:
plasticity, viscoplasticity and viscoelasticity.

Each material is a :py:class:`~easyfea.models.inelastic._Behavior`, written as one ``update`` and
one ``stress`` at one 3D material point and driven by :py:class:`~easyfea.simulations.InElastic`, which derives the
tangent and handles 2D.

.. note::
    Inelastic behaviors rely on `JAX <https://docs.jax.dev>`_, an optional dependency:
    ``pip install EasyFEA[jax]``. It is imported only once a behavior runs.

The shipped ones:

.. list-table::
    :header-rows: 1

    * - Behavior
      - What it models
    * - :py:class:`~easyfea.models.inelastic.Plasticity`
      - plasticity, on any surface from :py:mod:`~easyfea.models.inelastic.yield_surfaces` (von Mises,
        Hill, Drucker-Prager) with any hardening from
        :py:mod:`~easyfea.models.inelastic.isotropic_hardening` (linear, Voce, Swift)
    * - :py:class:`~easyfea.models.inelastic.Norton`
      - it creeps and relaxes once yielded
    * - :py:class:`~easyfea.models.inelastic.Chaboche`
      - the surface moves, giving the Bauschinger effect — Prager, Armstrong-Frederick and their
        superposition
    * - :py:class:`~easyfea.models.inelastic.Maxwell`
      - viscoelastic relaxation

Several scripts use :py:class:`~easyfea.models.inelastic.MaterialPoint`, which drives a behavior at a
single point with no mesh and no solver.

:ref:`sphx_glr_examples_Inelasticity_ThermoElasticity.py` writes its own behavior, reading the temperature as an external variable.
