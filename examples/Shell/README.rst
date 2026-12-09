.. _easyfea-examples-shell:

Shell simulations
=================

Contains ``static`` examples of thin and thick plates and shells with :py:class:`~EasyFEA.Simulations.Shell`.

Each ``QUAD4`` element is a flat shell with 6 dofs per node ``[x, y, z, rx, ry, rz]``: the membrane of Ibrahimbegović, Taylor & Wilson (1990), with Allman-type drilling rotations, plus the discrete-Kirchhoff plate DKQ of Batoz & Ben Tahar (1982) (``Models.Shell.Formulations.DKQ``) or the Mindlin–Reissner plate MITC4 of Dvorkin & Bathe (1984) (``Models.Shell.Formulations.MITC4``). On ``TRI3`` meshes, the triangular membrane with drilling rotations of Allman (1984) carries the discrete-Kirchhoff triangle DKT of Batoz, Bathe & Ho (1980) (``Models.Shell.Formulations.DKT``) or the Mindlin–Reissner MITC3 of Lee & Bathe (2004) (``Models.Shell.Formulations.MITC3``). The examples compare the results with closed-form solutions and published benchmarks under mesh refinement.
