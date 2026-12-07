![EasyFEA_banner](https://github.com/matnoel/EasyFEA/blob/main/docs/_static/EasyFEA_banner.jpg?raw=True)

<!-- Don't do this otherwise PyPi could lose access to the image -->

<!-- ![EasyFEA_banner](docs/_static/EasyFEA_banner.jpg?raw=True) -->

[![PyPI version](https://img.shields.io/pypi/v/easyfea.svg)](https://pypi.org/project/easyfea/)
[![Python Version](https://img.shields.io/pypi/pyversions/easyfea)](https://pypi.org/project/easyfea/)
[![Documentation Status](https://readthedocs.org/projects/easyfea/badge/?version=latest)](https://easyfea.readthedocs.io/en/latest/?badge=latest)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://github.com/matnoel/EasyFEA/blob/main/LICENSE.txt)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Tests](https://github.com/matnoel/EasyFEA/actions/workflows/tests.yaml/badge.svg)](https://github.com/matnoel/EasyFEA/actions/workflows/tests.yaml)
[![PyPI Downloads](https://img.shields.io/pypi/dm/easyfea)](https://pypistats.org/packages/easyfea)

## 🧭 Overview

**EasyFEA** is a user‑friendly Python library that simplifies finite element analysis by
abstracting complex PDE formulations. It is flexible and supports a range of linear and
nonlinear simulations with minimal setup. You will find below the finite element
analysis that you can conduct using EasyFEA:

01. [Linear elastic simulations](https://easyfea.readthedocs.io/en/stable/examples/LinearizedElasticity/index.html):
    `static`, `dynamic`, `homogenization` and `mesh optimization`.
02. [Hyperelastic simulations](https://easyfea.readthedocs.io/en/stable/examples/Hyperelasticity/index.html):
    `compressible` (`static` and `dynamic`) and `incompressible` (`static`) in the
    `Lagrangian` framework.
03. [Inelastic simulations](https://easyfea.readthedocs.io/en/stable/examples/Inelasticity/index.html):
    small-strain `plasticity`, `viscoplasticity` and `viscoelasticity`, assembled from a
    yield surface, hardening, a back-stress, a rate law and Maxwell branches.
04. [Cardiac elasto-dynamics](https://easyfea.readthedocs.io/en/stable/examples/CardiacElastoDynamics/index.html):
    passive + active hyperelastic `mono-ventricular` left-ventricle benchmark.
05. [Contact simulations](https://easyfea.readthedocs.io/en/stable/examples/Contact/index.html):
    frictionless `penalty` contact against a rigid obstacle
06. [Euler-Bernoulli and Timoshenko beam simulations](https://easyfea.readthedocs.io/en/stable/examples/Beam/index.html):
    `static` and `dynamic`.
07. [Shell simulations](https://easyfea.readthedocs.io/en/stable/examples/Shell/index.html):
    thin and thick `plates` and `shells` against closed-form solutions and published
    benchmarks.
08. [Thermal simulations](https://easyfea.readthedocs.io/en/stable/examples/Thermal/index.html):
    `static` and `transient`.
09. [Phase-field damage simulations for quasi-static brittle fracture](https://easyfea.readthedocs.io/en/stable/examples/PhaseField/index.html):
    advanced `2D` and `3D` simulations for `isotropic`, `transversely isotropic`, and
    `anisotropic` materials.
10. [Weak forms simulations](https://easyfea.readthedocs.io/en/stable/examples/WeakForms/index.html):
    `static` and `dynamic` for `linear` or `non-linear` problems.
11. [Digital Image Correlation (DIC) analyses](https://easyfea.readthedocs.io/en/stable/examples/DIC/index.html).
12. [Parameter identification](https://gitlab.univ-eiffel.fr/collaboration-msme-fcba/spruce-params).
13. [Stochastic phase-field simulations](https://gitlab.univ-eiffel.fr/collaboration-msme-fcba/spruce-stochastic).

📸 Explore the interactive
**[gallery](https://easyfea.readthedocs.io/en/stable/gallery/index.html)** to visualize
simulation results.

For each simulation, users create a **mesh** and a **model**. Once the simulation has
been set up, defining the boundary conditions, solving the problem, and visualizing the
results are straightforward.

Numerous examples of mesh creation are available in the
[Meshes](https://easyfea.readthedocs.io/en/stable/examples/Meshes/index.html) gallery.

The simplest and quickest introduction is shown below and is available in the
[Beginner’s Guide](https://easyfea.readthedocs.io/en/stable/begin.html).

```python
import matplotlib.pyplot as plt

from EasyFEA import Matplotlib, ElemType, Models, Simulations
from EasyFEA.Geoms import Domain

# ----------------------------------------------
# Mesh
# ----------------------------------------------
L = 120  # mm
h = 13

domain = Domain((0, 0), (L, h), h / 3)
mesh = domain.Mesh_2D([], ElemType.QUAD9, isOrganised=True)

# ----------------------------------------------
# Simulation
# ----------------------------------------------
E = 210000  # MPa
v = 0.3
F = -800  # N

mat = Models.Elastic.Isotropic(2, E, v, planeStress=True, thickness=h)

simu = Simulations.Elastic(mesh, mat)

nodesX0 = mesh.Nodes_Conditions(lambda x, y, z: x == 0)
nodesXL = mesh.Nodes_Conditions(lambda x, y, z: x == L)

simu.add_dirichlet(nodesX0, [0, 0], ["x", "y"])
simu.add_surfLoad(nodesXL, [F / h / h], ["y"])

simu.Solve()

# ----------------------------------------------
# Results
# ----------------------------------------------
Matplotlib.Plot_Mesh(simu, deformFactor=10)
Matplotlib.Plot_BoundaryConditions(simu)
Matplotlib.Plot(simu, "uy", plotMesh=True)
Matplotlib.Plot(simu, "Svm", plotMesh=True, nColors=11)

plt.show()
```

## ⚖️ License

Copyright (C) 2021-2024 Université Gustave Eiffel. Copyright (C) 2025-2026 Université
Gustave Eiffel, INRIA.

EasyFEA is distributed under the terms of the
[GNU General Public License v3.0 only](https://spdx.org/licenses/GPL-3.0-only.html), see
[LICENSE.txt](https://github.com/matnoel/EasyFEA/blob/main/LICENSE.txt) and
[CREDITS.md](https://github.com/matnoel/EasyFEA/blob/main/CREDITS.md) for more
information.

## 📚 Documentation

Refer to the [documentation](https://easyfea.readthedocs.io/en/stable/index.html) for
detailed installation and usage details.

## 💻 Installation

EasyFEA can be easily installed from [PyPI](https://pypi.org/project/EasyFEA/) using
pip, compatible with Python versions 3.10 through 3.14:

```
pip install EasyFEA
```

You can also install EasyFEA with the [source code](https://github.com/matnoel/EasyFEA)
using the `pip install .` command in the downloaded or cloned EasyFEA `folder`.

### 📦 Dependencies

EasyFEA uses several libraries, such as NumPy and Gmsh - as such, the following projects
are required dependencies of EasyFEA:

- [`numpy`](https://pypi.org/project/numpy/) - Fundamental package for scientific
  computing with Python.
- [`gmsh`](https://pypi.org/project/gmsh/) (>= 4.12) - Three-dimensional finite element
  mesh generator.
- [`scipy`](https://pypi.org/project/scipy/) - Fundamental package for scientific
  computing in Python.

### 🧪 Optional Dependencies

EasyFEA includes optional dependencies, grouped as pip extras, to plot results, read and
write files, or derive material laws automatically:

```
pip install EasyFEA[viz,io,jax]
```

- `viz`:
  - [`matplotlib`](https://pypi.org/project/matplotlib/) - Plotting package.
  - [`pyvista`](https://pypi.org/project/pyvista/) - Plotting package.
- `io`:
  - [`imageio`](https://pypi.org/project/imageio/) and
    [`imageio-ffmpeg`](https://pypi.org/project/imageio-ffmpeg/) - Library for reading
    and writing a wide range of image, video, scientific, and volumetric data formats.
  - [`meshio`](https://github.com/matnoel/meshio/tree/medit_higher_order_elements) - I/O
    for many mesh formats.
  - [`pygltflib`](https://pypi.org/project/pygltflib/) - Python library for reading,
    writing and managing 3D objects in the Khronos Group gltf and gltf2 formats.
  - [`usd-core`](https://pypi.org/project/usd-core/) - Pixar's Universal Scene
    Description.
- `jax`:
  - [`jax`](https://pypi.org/project/jax/) - Automatic differentiation, required by
    hyperelastic laws derived from their energy and by inelastic behaviors.

The following ones are installed separately, to reduce resolution time, run in parallel,
or perform DIC:

- [`pypardiso`](https://pypi.org/project/pypardiso/) (Intel MKL, x86 only) - Library for
  solving large systems of sparse linear equations.
- [`petsc`](https://pypi.org/project/petsc/),
  [`petsc4py`](https://pypi.org/project/petsc4py/) and
  [`mpi4py`](https://pypi.org/project/mpi4py/) - Python bindings for PETSc and MPI, to
  run in parallel with `mpirun`, see
  [how to install them](https://easyfea.readthedocs.io/en/stable/howto/use_mpi.html#install-petsc4py).
- [`opencv-python`](https://pypi.org/project/opencv-python/) - Computer Vision package.

## 🔤 Naming conventions

**EasyFEA** uses Object-Oriented Programming
([OOP](https://en.wikipedia.org/wiki/Object-oriented_programming)) with the following
naming conventions:

- `PascalCasing` for classes
- `camelCasing` for properties
- `Snake_Casing` or `Snake_casing` for functions/methods

In this library, objects can contain both **public** and **private** properties or
functions.

**Private** parameters or functions are designated by a double underscore, such as
`__privateParam`. In addition, parameters or functions beginning with an underscore,
such as `_My_Function` are accessible to advanced users, but should be used with
caution.

## ✍️ Citing EasyFEA

If you are using EasyFEA as part of your scientific research, please contribute to the
scientific visibility of the project by citing it as follows.

> Noel M., *EasyFEA: a user-friendly Python library that simplifies finite element
> analysis*, https://hal.science/hal-04571962

Bibtex:

```
@softwareversion{noel:hal-04571962v1,
  TITLE = {{EasyFEA: a user-friendly Python library that simplifies finite element analysis}},
  AUTHOR = {Noel, Matthieu},
  URL = {https://hal.science/hal-04571962},
  NOTE = {},
  INSTITUTION = {{Universit{\'e} Gustave Eiffel}},
  YEAR = {2024},
  MONTH = Apr,
  SWHID = {swh:1:dir:ffb0e56fe2ce8a344ed27df7baf8f5f1b58700b5;origin=https://github.com/matnoel/EasyFEA;visit=swh:1:snp:88527adbdb363d97ebaee858943a02d98fc5c23c;anchor=swh:1:rev:ee2a09258bfd7fd60886ad9334b0893f4989cf35},
  REPOSITORY = {https://github.com/matnoel/EasyFEA},
  LICENSE = {GNU General Public License v3.0},
  KEYWORDS = {Finite element analyses ; Computational Mechanics ; Numerical Simulation ; Phase field modeling of brittle fracture ; Linear elasticity ; Euler-Bernoulli beam ; DIC - Digital Image Correlation ; User friendly ; Object oriented programming ; Mesh Generation},
  HAL_ID = {hal-04571962},
  HAL_VERSION = {v1},
}
```

## 📘 Projects and Publications

### 📝 Scientific Publications

- Noel M. et al., *Parameter identification for phase-field modeling of brittle fracture
  in spruce wood* - Engineering Fracture Mechanics,
  https://doi.org/10.1016/j.engfracmech.2025.111304

### 🧪 Research Projects

- [Material parameters of a phase-field model used to simulate brittle fracture of spruce specimens.](https://gitlab.univ-eiffel.fr/collaboration-msme-fcba/spruce-params)
- [Stochastic phase-field modeling of spruce wood specimens under compression.](https://gitlab.univ-eiffel.fr/collaboration-msme-fcba/spruce-stochastic)

## 🤝 Contributing

**EasyFEA** is an emerging project with a strong commitment to growth and improvement.
Your input and ideas are invaluable to me. I welcome your comments and advice with open
arms, encouraging a culture of respect and kindness in our collaborative journey towards
improvement.

To learn more about contributing to EasyFEA, please consult the
[Contributing Guide](https://github.com/matnoel/EasyFEA/blob/main/CONTRIBUTING.md).
