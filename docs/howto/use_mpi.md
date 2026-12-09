(howto-mpi)=

# Run simulations in parallel with MPI

**MPI parallelism** distributes the mesh and linear system across multiple processes to
accelerate large simulations. Every {py:class}`~easyfea.simulations._Simu` in the
{py:mod}`easyfea.simulations` namespace (except {py:class}`~easyfea.simulations.DIC`)
supports it — no changes to your script are required. It is built on
[`mpi4py`](https://mpi4py.readthedocs.io) and
[`petsc4py`](https://petsc4py.readthedocs.io): when running with more than one rank,
EasyFEA partitions the mesh at the element level with [gmsh](https://gmsh.info/),
assembles the distributed linear system, and solves it with [PETSc](https://petsc.org).

```{note}
`petsc4py` is **required** for parallel execution. EasyFEA raises an assertion
error at simulation construction time if it is not available.
```

______________________________________________________________________

## Install petsc4py

### With pixi (recommended)

[pixi](https://pixi.sh) installs prebuilt `petsc` (MUMPS and SuperLU_DIST included),
`petsc4py`, `mpi4py` and `openmpi` from conda-forge: nothing to compile, no system MPI,
and a single MPI by construction. In a clone of EasyFEA, the pixi environment has all of
it:

```bash
pixi shell
python -c "from petsc4py import PETSc; print(PETSc.Sys.getVersion())"
mpirun -n 4 python -m mpi4py my_simulation.py
```

`pixi shell` installs the environment on first use, then opens a shell in it; leave it
with `exit`.

Linux and macOS only: conda-forge has no PETSc build for Windows, use
[WSL2](https://petsc.org/release/install/windows/).

### With conda

The same packages, without pixi:

```bash
conda install -c conda-forge petsc petsc4py mpi4py openmpi
```

Take all of them from conda-forge: a conda PETSc with a pip `mpi4py` loads two MPI
libraries and fails at run time.

### Build from source

Use this where the site MPI is the one to use (a cluster, `module load openmpi`) or for
custom PETSc options. [`petsc`](https://pypi.org/project/petsc/) and
[`petsc4py`](https://pypi.org/project/petsc4py/) are published as source only, so both
are compiled during the install, a few minutes. They are built against the MPI installed
on the machine, which must provide `mpicc` and `mpifort`, and need a BLAS and LAPACK:

```bash
brew install open-mpi              # macOS
sudo apt install libopenmpi-dev libopenblas-dev liblapack-dev    # Debian, Ubuntu
module load openmpi                # cluster, where the site MPI is the one to use
```

```bash
python -m pip install mpi4py "cython<3.3" setuptools numpy
export PETSC_CONFIGURE_OPTIONS="--with-debugging=0 --download-mumps --download-scalapack --download-parmetis --download-metis --download-superlu_dist"
python -m pip install petsc
python -m pip install --no-build-isolation petsc4py
```

- `PETSC_CONFIGURE_OPTIONS` selects the external packages: here MUMPS and SuperLU_DIST,
  the two direct solvers that run in parallel. Without them only `cg` + `gamg` and
  PETSc's built-in LU are available. See [Tune the linear solver](#mpi-tune-solver).
- `petsc` and `petsc4py` are installed by two separate commands, and
  `--no-build-isolation` lets the second import the first to locate PETSc.
- `cython` is capped: `petsc4py` 3.25.4 does not compile with Cython >= 3.3.

To change the options afterwards, rebuild both with `--force-reinstall --no-cache-dir`,
otherwise pip reinstalls the wheel it built from the previous ones.

```{warning}
Install a single MPI. The wheels [`mpich`](https://pypi.org/project/mpich/) and [`openmpi`](https://pypi.org/project/openmpi/) provide `mpicc` and `mpirun` but no `mpifort`, so alongside a system MPI the build mixes both — `mpicc` from the wheel, `mpifort` from the system — and stops at `Error configuring SCALAPACK with CMake`. `mpi4py` needs no such wheel: it binds to the MPI found at run time.
```

### Check the installation

```bash
python -c "from petsc4py import PETSc; print(PETSc.Sys.getVersion())"
python -c "from petsc4py import PETSc; print([(p, PETSc.Sys.hasExternalPackage(p)) for p in ('mumps', 'superlu_dist')])"
```

______________________________________________________________________

## Run a script in parallel

Any EasyFEA script runs in parallel without modification. Use `mpirun` (or `mpiexec`)
with the desired number of processes:

```bash
mpirun -n 4 python -m mpi4py my_simulation.py
```

`-m mpi4py` aborts every rank when one raises, instead of leaving the others blocked.

`mpirun`, `mpi4py` and PETSc must come from the same MPI. Launching processes with the
`mpirun` of another one aborts with
`Runtime environment uses unsupported PMI version PMIx`:

```bash
mpirun --version | head -1
python -c "from mpi4py import MPI; print(MPI.Get_library_version().splitlines()[0])"
```

```{tip}
Start with a small number of ranks (2–4) to verify correctness before scaling
up. Partitioning overhead dominates on coarse meshes.
```

```{note}
Each rank prints timing and progress output independently. To avoid cluttered
terminal output, set `verbosity=False` at simulation construction time (the
default) and use `simu.set_results_iteration_summary(...)` to control progress
reporting.
```

### Run independent simulations

To run several serial simulations at once, one per rank (a parameter sweep), set
`EASYFEA_MPI=off`. EasyFEA then ignores the launcher: no partition, any solver, and the
script spreads the cases over the ranks with `mpi4py` itself:

```python
from mpi4py import MPI

comm = MPI.COMM_WORLD
for E in list_E[comm.Get_rank() :: comm.Get_size()]:
    simu = simulations.Elastic(mesh, models.elastic.Isotropic(3, E=E, v=0.3))
    ...
    simu.save(f"results/E{E}")
```

```bash
EASYFEA_MPI=off mpirun -n 4 python my_sweep.py
```

Each rank writes the files of a serial run: give each case its own folder.

______________________________________________________________________

## How parallelism works in EasyFEA

EasyFEA uses **element-level domain decomposition**: each rank owns a disjoint subset of
elements, plus a layer of **ghost elements** at partition boundaries. Ghost elements are
copies of elements owned by a neighbouring rank; they are needed so that each rank can
assemble the full stiffness contribution of every shared node without inter-rank
communication during assembly. Node coordinates are distributed with the elements: a
rank holds the coordinates of the nodes its own elements use, and no others.

The parallel execution proceeds as follows for each solve:

1. Each rank assembles only its owned (and ghost) elements into their global sparse
   matrices (K, C, M) and load vector (F).
2. PETSc solves the distributed system $\Arm \, \xrm = \brm$ with the solver set per
   problem (see {ref}`mpi-tune-solver`).
3. Each rank's owned DOFs are right; its ghost DOFs are copied from their owners by one
   exchange with the neighbouring ranks only (`_FunctionSpace.Scatter_forward`). A rank
   holds the values of its own nodes, owned and ghost, and no others.

Each element group ({py:class}`~easyfea.fem._GroupElem`) stores its partition: the
global id and owner rank of each element (`_global_elements`, `_element_owners`) and the
rank's nodes with their owners (`_global_nodes`, `_node_owners`). The mesh stores
nothing and derives `mesh.global_nodes`, `mesh.is_partitioned` and `mesh.comm` from its
groups. A pickled or saved mesh loads detached: `is_partitioned` False, `comm` None.

### Iteration saving

{py:meth}`~easyfea.simulations._Simu.save_iter` stores only the primary unknowns per
iteration (e.g. displacement for elastic simulations, displacement and damage for
phase-field). Derived quantities such as stress and strain are not stored — they are
recomputed on demand by `Result()`.

An iteration is its rank's local state: the rank's numbering, ghost rows included. The
partition stays in the mesh: each rank writes its mesh to
`Rank{r}/Meshes/mesh{k}.pickle` when it becomes current, never in `save_iter`, and an
iteration names the mesh it was solved on. Reading an iteration back
({py:meth}`~easyfea.simulations._Simu.set_iter`, `Result(..., iter=i)`) on the same
number of ranks gives each rank its own state. Serially, a run saved over N ranks is
assembled into the whole from its N rank meshes; on another rank count it raises.

Editing the mesh with a folder set, once iterations are saved on it, starts a new mesh
index: earlier iterations keep the mesh they were solved on. Without a folder, an edit
is in place and in-memory iterations see it.

Iteration results are kept in **memory** by default. To write them to **disk** and
prevent memory issues, provide a folder at construction time or set it afterward:

```python
# at construction time
simu = simulations.Elastic(mesh, mat, folder="path/to/folder")

# or after construction
simu.folder = "path/to/folder"
```

Iteration results will then be saved in `path/to/folder/Rank{r}/Results` as
`results*.pickle` files (`path/to/folder/Results` in serial).

### Saving simulation

{py:meth}`~easyfea.simulations._Simu.save` writes one pickle file per rank
(`path/to/folder/Rank{r}/simulation.pickle`), each rank holding its own partition, with
the iterations kept in memory. Under `mpirun` on as many ranks,
{py:func}`~easyfea.simulations.load_simu` gives each rank its partition back, so a run
resumes where it was saved; on another rank count it raises. Serially, it reads every
`Rank{r}/` folder and returns the whole simulation: `Result`, `set_iter`, Matplotlib and
PyVista work on the whole mesh, e.g. on a laptop after a cluster run.

### Phase-field convergence

For phase-field simulations, energy-based convergence criteria (`conv_option=1` or
`conv_option=2`) reduce partial energy contributions across all ranks via `Allreduce`
before evaluating the stopping criterion. The convergence flag is therefore consistent
across ranks and produces results identical to a serial run.

______________________________________________________________________

(mpi-tune-solver)=

## Tune the linear solver

The default depends on the problem: `cg` + `gamg` for a scalar one, a direct LU
(`superlu_dist`, else `mumps`) for a vector one, `cg` + `gamg` again when no parallel
direct solver is installed. For large meshes or specific problem types, it can be tuned
via the advanced method
{py:meth}`~easyfea.simulations._Simu._set_solver_petsc4py_options`.

A direct factorization is requested with `ksp_type="preonly"` and `pc_type="lu"`, the
factorization itself being performed by `solver_type`. MUMPS and SuperLU_DIST both run
serial and parallel, so the same call is used for any number of ranks:

```python
simu._set_solver_petsc4py_options(ksp_type="preonly", pc_type="lu", solver_type="mumps")
```

```{note}
{py:meth}`~easyfea.simulations._Simu._set_solver_petsc4py_options` is an
advanced API (single-underscore prefix). Use it when the default solver is too
slow or fails to converge.
```

______________________________________________________________________

## Post-process results

### Reduce your own quantities

The solve is handled for you, but **anything your script computes itself is
partition-local until you reduce it**. A `.sum()` over elements, a `.min()` over
quadrature points, a `.max()` over a node tag: each returns this rank's share, silently
and without error. {py:mod}`easyfea.utilities.mpi` (`from easyfea import mpi`) provides
the reductions over the mesh's communicator `mesh.comm`, which is `None` when the rank
holds the mesh whole (serial, gathered, loaded) and then nothing is reduced, so the
script is written once and runs under any number of ranks:

```python
from easyfea import mpi

volume = mpi.reduce_sum(vol_e[elements].sum(), mesh.comm)   # an integral over the mesh
min_det_f = mpi.reduce_min(np.linalg.det(F_e_q).min(), mesh.comm)
```

Two traps worth knowing:

- **Ghost elements are counted twice.** A sum over elements must run over the *owned*
  ones only, or every partition-boundary element contributes from both its ranks.
  `mesh._get_owned_part()` selects them; `group_elem._global_elements` maps local rows
  to global indices. A `min` or `max` needs no such care — a duplicate cannot change an
  extremum.
- **A signed sum must be reduced before it is rectified.** `abs(local.sum())` reduced is
  not `abs(global.sum())`.

For an energy, {py:meth}`~easyfea.simulations._Simu.compute_energy` does this correctly
already, and {py:meth}`~easyfea.simulations._Simu.compute_resultant` for the force on a
boundary; {py:meth}`~easyfea.simulations._Simu.compute_reaction` gives the rank's rows:

```python
energy = simu.compute_energy("K", u) + simu.compute_energy("M", v)
force = simu.compute_resultant(dofs_upper)   # not np.sum(simu.compute_reaction(dofs_upper))
```

Reductions that are not a scalar operation go through `mpi.allgather` — reduce locally
first, then gather one candidate per rank, never the raw data:

```python
coord = mesh.group_elem.coord                 # dense, this rank's nodes, no empty rows
apex = min(
    mpi.allgather(coord[np.argmin(coord[:, 2])], mesh.comm), key=lambda point: point[2]
)
```

### Plotting and in-memory post-processing

Each rank holds only its local mesh partition. To post-process or visualize results on
the complete global mesh, call {py:meth}`~easyfea.simulations._Simu._gather` after the
solve loop:

```python
simu._gather()  # the full mesh and current state on rank 0; other ranks untouched

if RANK == 0:
    viz.matplotlib.plot(simu, "uy")
```

Rank 0 receives the current state placed by global id: u, v, a of each problem, the
internal and nodal external variables, the heterogeneous parameters (one value per
element) and the iterations kept in memory; it then runs as a serial simulation.
`set_iter` reads every saved iteration whole, assembled from the `Rank{r}/Meshes/` and
`Rank{r}/Results/` files, so `create_movie_simu` works after `_Gather`.

Explicit calls to {py:meth}`~easyfea.simulations._Simu._gather` are only necessary for
in-memory post-processing within the script, and to avoid spawning multiple figures or
deadlocking non-root ranks.

### Export to ParaView

{py:func}`~easyfea.io.paraview.save_simu` supports fully parallel export. Each rank
writes its own `.vtu` piece; rank 0 additionally writes the `.pvtu` parallel descriptor
and the `.pvd` timeline. ParaView reads the `.pvd` and assembles all pieces
automatically.

```python
from easyfea import io

# Call directly after the solve loop — do NOT call _gather() first.
io.paraview.save_simu(simu, folder, num_samples=200)
```

```{warning}
Do **not** call {py:meth}`~easyfea.simulations._Simu._gather` before {py:func}`~easyfea.io.paraview.save_simu` in MPI mode.
After `_Gather`, rank 0 holds the full global mesh while other ranks still hold their partitions.
{py:func}`~easyfea.io.paraview.save_simu` would then write the full mesh once (rank 0) and each partition again (other ranks), producing duplicate elements and corrupted fields in ParaView.
{py:func}`~easyfea.io.paraview.save_simu` raises an exception if `simu.is_gathered` is `True` to prevent this.
```

______________________________________________________________________

## Known limitations

- **Serial-only solvers.** Setting any solver other than `petsc` raises in MPI mode.
  `petsc4py` is the only supported solver when `SIZE > 1`.

- **Beam simulations.** {py:class}`~easyfea.simulations.Beam` simulations are not
  supported in MPI mode: the section properties of a
  {py:class}`~easyfea.models.beam.Isotropic` beam are computed serially, and a
  partitioned section raises `NotImplementedError`.

- **DIC analyses.** {py:class}`~easyfea.simulations.DIC` analyses are not yet supported
  in MPI mode.

- **Topology optimisation.** The mesh-independence sensitivity filter (Sigmund, 1998)
  builds a full $N_e \times N_e$ element-distance matrix from all element centroids at
  once. With domain decomposition, each rank holds only a subset of centroids, making
  the global filter construction impossible without an explicit gather step.

- **Interactive visualization.** PyVista interactive windows and `plt.show()` calls
  could be guarded by `if RANK == 0:` after calling
  {py:meth}`~easyfea.simulations._Simu._gather`, to avoid spawning multiple figures or
  deadlocking non-root ranks.
