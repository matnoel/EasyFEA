# Changelog

This document describes the changes made to the project.

## 9.0.0 (unreleased):

### PEP 8 naming (issue #80)

- **Breaking:** every name follows PEP 8, with no deprecation alias and no shim:
  `PascalCase` classes, `snake_case` everything else. Methods are verbs (`get_`,
  `compute_`, `assemble_`, `add_`...), properties are nouns, booleans start with `is_`
  or `has_`.
  - Methods and properties: `Simulations.Elastic.Solve()` is `solve()`, `Calc_Energy` is
    `compute_energy`, `Bc_Neuman` is `bc_neumann` (typo fixed), `isNonLinear` is
    `is_nonlinear`.
  - Keywords: `planeStress` is `plane_stress`, `nodeValues` is `at_nodes`, `tolConv` is
    `tol_conv`, `useBinary` is `use_binary`, `N` of `save_simu` is `num_samples`. A
    plotting option under its old name raises `ValueError`.
  - Counts are `num_*`: `Ne`, `Nn`, `nPg`, `nPe`, `Ndof`, `Niter` are `num_elements`,
    `num_nodes`, `num_quadrature_points`, `num_nodes_per_element`, `num_dofs`,
    `num_iterations`. A local is `ne`, `nn`, `nq`, `dpn`, `npe`.
  - The Gauss-point suffix `_pg` is `_q` (`B_e_pg` is `B_e_q`, `from_pg` is `from_q`).
  - Getters are named in words: `Get_B_e_pg` is `get_strain_matrix`, `Get_jacobian_e_pg`
    is `get_jacobian`, the derivatives are `get_shape_derivatives(matrix_type, order)`.
    `get_jacobian` is the determinant, `_get_jacobian_matrix` the matrix.
  - Math symbols keep their notation (`C`, `S`, `Iy`, `Iz`, `Gc`, `Sxx`, `dN`...).
- **Breaking:** modules and packages are lower case, in a `src` layout:
  `from easyfea import fem, simulations, io, viz`, `viz.matplotlib.plot(...)`,
  `io.gmsh.save_mesh(...)`. `Folder` is `paths`, `Terminal` is `terminal`, `_mpi` is the
  public `utilities.mpi` (the only module that imports `mpi4py`, checked by
  import-linter). Reinstall with `pip install -e .` after pulling.
- **Breaking:** enum members are upper case: `MatrixType.RIGI`, `SolverType.PETSC`,
  `PhaseField.SplitType.BOURDIN`. A lookup by the old string no longer works, and `str`
  of a member is upper case.
- **Breaking:** result strings are lower case: `"stress"`, `"strain"`,
  `"strain_energy"`, `"psip"`, `"thermal_rate"`. Symbols keep their notation (`"Svm"`,
  `"ux"`). There is no case-insensitive fallback.
- **Breaking:** simulation record keys are snake_case (`index_mesh`,
  `dict_dofs_values`), so a pickle or results folder saved before this change no longer
  loads. v8 saves stay readable with EasyFEA 8.
- **Breaking:** every public function starts with a verb. `Mesh.get_nodes_conditions` is
  `get_nodes_where`; `need_update()` is `request_update()`; `Mesher.mesh_1d`, `mesh_2d`,
  `mesh_beams` are `create_mesh_1d`, `create_mesh_2d`, `create_mesh_beams`,
  `mesh_extrude` is `create_mesh_extrusion`, `mesh_revolve` is `create_mesh_revolution`,
  `mesh_import_mesh` is `create_mesh_from_file`, `mesh_import_part` is
  `create_mesh_from_part` (likewise on `Geom`), `mesh_optim` is `optimize_mesh`;
  `symmetry` is `mirror`; `results_*` are `get_results_*` and `set_results_*`;
  `solver_set_*` are `set_solver_*`; `movie_simu` and `movie_func` are
  `create_movie_simu` and `create_movie_func`; `Field.evaluate_e` and `evaluate_n` are
  `evaluate_at_elements` and `evaluate_at_nodes`; `locates_sol_e` is `locate_sol`;
  `Term.scaled(coef)` is `with_scale`; `PhaseField.folder` is `get_folder`;
  `walpole_decomposition` is `compute_walpole_decomposition`; `Tic.n_tic` and
  `Tic.resume` are `get_n_tic` and `get_summary`; `results_dir` and `rank_dir` are
  `get_results_dir` and `get_rank_dir`; `integrate_e` is `integrate_over_elements`;
  `interpolate_e_q` is `interpolate_at_quadrature_points`; `Behavior.virgin_internals`
  is `create_virgin_internals`; `FeArray.from_q` and `from_e` are
  `from_quadrature_values` and `from_element_values`; `measure_e`, `length_e`, `area_e`
  and `volume_e` are `element_measures`, `element_lengths`, `element_areas` and
  `element_volumes`.
- **Breaking:** classes spell "hyperelastic" and "inelastic" as one word, like the
  modules: `HyperElastic` is `Hyperelastic`, `IncompressibleHyperElastic` is
  `IncompressibleHyperelastic`, `InElastic` is `Inelastic`, `hyper_elastic_potential` is
  `hyperelastic_potential`.
- **Breaking:** `Mesh` selectors are verbs: `nodes_line` is `get_nodes_line` (likewise
  `nodes_point`, `nodes_circle`, `nodes_cylinder`, `nodes_domain`, `nodes_conditions`,
  `nodes_tags`, `elements_nodes`, `elements_tags`); `add_surf_load` is
  `add_surface_load`; `bc_init` is `reset_bc`; `bc_dofs_nodes` is `get_nodes_dofs`;
  `bc_dofs_known_unknown` is `get_known_and_unknown_dofs`; `assembly()` is `assemble()`;
  `ElemType.get_1d()`, `get_2d()`, `get_3d()` are `ElemType.get_list_elem_type(dim)`.
- **Breaking:** `Gauss` is `Quadrature`, `get_gauss` is `get_quadrature`,
  `Gauss.gauss_factory` is `Quadrature.create`, and the boundary-condition evaluation
  option `"gauss"` is `"quadrature"`: the rule is not always a Gauss rule.
- **Breaking:** `get_reference_shape_derivatives` and `get_shape_derivatives` take an `order`
  in place of one getter per order. `_Simu.Get_u_v_a` and `Results_Reshape_*` are
  private. `Niter` is `num_iterations`, the number of saved iterations.
- **Breaking:** `FeArray.broadcast` always returns a FeArray, a scalar included; a
  scalar coefficient that may stay a float is `FeArray.broadcast_coef(value, ne, nq)`.
- Ruff `N` (pep8-naming) is on; `import-linter` forbids `mpi4py` outside
  `utilities.mpi`.

### Simulation state (issue #79)

- **Breaking:** a simulation's state is one `SimuState` per simulation, local to each
  rank. Its internal variables are keyed by `ElemType`.
- **Breaking:** `_Set_solutions` is renamed `_Set_dofsValues`.
- **Breaking:** simulation pickles, results folders and mesh pickles saved before 9.0.0
  no longer load.
- A saved iteration is the rank's local state; the partition lives in the mesh, written
  to `Meshes/` when it becomes current.

### Beam formulations (issue #78)

- **Breaking:** the beam element is chosen per beam, as a `BeamFormulation` value:
  `Models.Beam.Isotropic(..., formulation=Models.Beam.Formulations.Timoshenko)`
  (`EulerBernoulli` by default). `Simulations.Beam(useTimoshenko=)` and
  `EulerBernoulli.__name__` are removed.
- A formulation is two functions, the local `N` and `B`, wrapped in
  `BeamFormulation(N, B)`; the family rotates them to global dofs, integrates `K` and
  `M` and computes the internal forces.
- Every formulation's `B` has all the generalized strain rows (2D: `ux'`, `rz'`, `gy`;
  3D: `ux'`, `rx'`, `ry'`, `rz'`, `gy`, `gz`), 0 on a strain the element lacks. The
  `"Strain"` result gives them all, `gy` and `gz` included.
- The shear correction factors `ky` and `kz` are public on the beam: Cowper's value at ν
  = 0 by default, settable.
- Euler-Bernoulli `Ty` and `Tz` are recovered from equilibrium, `-dM/dx`.
- Beams are serial-only: under `mpirun` run with `EASYFEA_MPI=off`.
- **Breaking:** `Simulations.Beam` keeps the plain `SEGn` mesh: the
  `EULER_BERNOULLI2..5` and `TIMOSHENKO2..5` element groups are removed, so a beam
  simulation saved before 9.0.0 no longer loads.
- **Breaking:** `_Beam.Get_D()` takes no argument and returns every generalized strain's
  stiffness, shear included; a formulation reads its rows.
- **Breaking:** `Models.Beam.BeamStructure` is removed: pass the beam or the list of
  beams to `Simulations.Beam`. `simu.structure` becomes `simu.list_beam`; internal
  forces and stresses are read with `simu.Result`.
- **Breaking:** `Bilinear.BeamBending`, `BeamShear`, `BeamStiffness` and `BeamMass` are
  removed: use the formulation's `Compute_K_e` and `Compute_M_e`.
- Fix: a beam inclined at an angle other than a multiple of 90° in 2D, or skew in 3D,
  was rotated by its frame transposed. Its results change.
- Fix: the Timoshenko `"Strain"` result's γ is the assumed strain the stiffness uses, so
  it equals `Ty / kGA`; it was off on `SEG3` under a distributed load.

## 8.1.0 (December 1, 2026):

### 2D stress and strain (issue #76)

- Fixes: `Svm` in plane strain and `Evm` in plane stress took the out-of-plane component
  as 0. Their values change, the stress most near incompressibility.
- `Szz` and `Ezz` are 2D results. Hyperelastic `Szz` includes the active stress, and the
  pressure when incompressible.
- **Breaking:** 2D `Stress`, `Strain` and `Piola-Kirchhoff` have 6 components,
  `xx, yy, zz, yz, xz, xy` as in 3D: `[..., 2]` is now `zz`, read `xy` with `[..., 5]`.
- **Breaking:** results needing an undefined out-of-plane component are no longer
  offered (`Result` raises `ValueError`):
  - `Szz`, `Svm`, `Stress` in plane strain: the `Amor`, `He`, `AnisotStrain*` and
    `AnisotStress*` splits, `Zhang` unless z is a symmetry axis, the `Stress` split with
    ν < 0, and a (3, 3) `Anisotropic` stiffness.
  - `Ezz`, `Evm`, `Strain` in plane stress: every split except `Bourdin`, and except
    `Zhang` when z is a symmetry axis.
- Paraview writes 2D `Green-Lagrange` components in VTK order: they were mislabelled.
- Elastic, hyperelastic, inelastic and phase-field models give `Compute_Sigma_3D` and
  `Compute_Epsilon_3D`.

### Time schemes (issue #77)

- Fix: `HHT`, `Midpoint` and `EulerExplicit` take the external load (Neumann and `F`
  terms) at their evaluation point, weighted as u: `(1-α)Fⁿ⁺¹ + αFⁿ`, `(Fⁿ + Fⁿ⁺¹)/2`
  and `Fⁿ`. Results change under a load varying in time.
- The first step, and the first after `Set_Iter`, uses `Fⁿ⁺¹`.
- Custom schemes inherit `Evaluate_load(F_n, F_np1)`, weighted as their `Evaluate`.

### Custom simulations

- **Breaking:** `Term(constant=True)` takes only arrays, scalars and tuples of scalars
  as arguments, and no lambda, nested function, `partial` or unhashable callable as
  operator (`TypeError`).
- Saved simulations no longer store their cached computed values: smaller files.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v8.0.2...v8.1.0

## 8.0.2 (November 25, 2026):

### Fixes

- `simu._Gather()` and `Load_Simu(..., gather=True)` no longer fail when a rank's
  partition misses a tag or an element group (e.g. a boundary it does not touch):
  `KeyError: 'top'` after an MPI run of `CardiacElastoDynamics/BiVentricular.py`. (#73)
- `Matplotlib.Plot` with nodal values honours `clim`: the colour scale no longer resets
  to each frame's min and max (fixed scale in `Movie_simu`).

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v8.0.1...v8.0.2

## 8.0.1 (November 23, 2026):

### Assembly speed-up

- The CSR map (once per mesh) comes from two counting sorts instead of a search and a
  per-row sort.
- Linear simplices (`SEG2`, `TRI3`, `TETRA4`) compute `J`, `detJ`, `J⁻¹` and `∂N/∂x`
  once per element, shared by every matrix type, then view them on the Gauss points.
- The element sum scatters each contribution straight into the CSR data on int32 slots
  and skips zero-weight slots (`C`, `M` of a static problem).
- `Linear.V` contracts the load and the source part in one `einsum`.

### Timing

- `Tic` reports "Matrix" for the assembly of `A` and `b`, and "Solver" for the system
  solve; its summary prints on rank 0 only.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v8.0.0...v8.0.1

## 8.0.0 (November 23, 2026):

### MPI (issue #73)

- A rank holds only its partition, as a serial mesh in local ids (ghosts included):
  `mesh.coord`, `connect`, tags, dof vectors, results and matrices have the rank's size,
  so `Result(...)[nodes]` lines up as in serial. `mesh.globalNodes` gives each node's
  global id: read a whole-mesh nodal file with `values[mesh.globalNodes]`.
- Every simulation solves over the ranks as in serial: PhaseField, Thermal, Beam and
  WeakForms join Elastic, HyperElastic and InElastic. DIC, `Mesh.Merge` and beam
  connections refuse a partitioned mesh.
- **Breaking:** `Reduce_sum`, `Reduce_min`, `Reduce_max`, `Allgather` take a required
  `comm` → `Reduce_sum(value, mesh.comm)`.
- **Breaking:** `Calc_Reaction(dofs)` returns the rank's rows; for the total use
  `simu.Calc_Resultant(dofs)`, identical on every rank.
- PETSc keeps its matrix and solver between solves (LU factors included): a step with an
  unchanged `A` costs a solve, not a factorisation.
- `Movie_simu`, and GLTF, USD, Vizir `Save_simu`, need a gathered simulation, as
  `Plot_Energy`. Paraview `.pvd` timesteps are the iteration indices.

### Saved iterations (issue #73)

- Under MPI each rank saves its own rows in `Rank{r}/`; `Load_Simu` resumes on the same
  number of ranks, and a serial `Load_Simu` reads the whole run.
- **Breaking:** runs saved per rank before 8.0 (`_rank{r}` files) are no longer read;
  partitioned `Mesh.Save` writes `folder/Rank{r}/filename.pickle`.
- Beam simulations and WeakForms using a module-level `@BiLinearForm`/`@LinearForm` can
  be saved.

### Linear system (issue #74)

- **Breaking:** `TimeSchemes` package replaces `AlgoType` and `simu.algo` →
  `Solver_Set_Hyperbolic_Algorithm(dt, TimeSchemes.Hyperbolic.HHT, alpha=0.1)`. `HHT`
  now damps (the former `AlgoType.hht` did not); custom schemes subclass a scheme.
- **Breaking:** `Get_K_C_M_F` removed → `Assembly(problemType)` returns `K, C, M, F`.
- **Breaking:** `Calc_Energy(slot, ...)` takes `"K"` (strain) or `"M"` (kinetic), not a
  matrix.
- **Breaking:** `mesh.orphanNodes` removed: dofs in no element are known 0, with a
  warning if loaded or constrained.
- `Need_Update(problemType=None)` marks one problem stale, every one by default.
- Lagrange conditions raise unless the solver factors a saddle point (pypardiso, scipy,
  PETSc direct).

### Solve pipeline (issue #75)

- **Breaking:** new `EasyFEA.Solvers` package → `from EasyFEA.Solvers import ...`
  (`EasyFEA.Simulations.Solvers` removed).
- **Breaking:** custom simulations: `Get_terms(self, x, problemType=None)` gets the
  trial solution; read it with `Get_u_v_a(problemType, x)` (node values). Operators no
  longer receive `u` or `elements` implicitly.
- **Breaking:** Newton settings → `simu.Solver_Set_Nonlinear_Strategy(Newton(...))`, per
  problem; any `strategy(problem, backend, x0)` callable plugs in (e.g. a line search).
  Non-convergence raises `NotConvergedError`.
- **Breaking:** `Get_x0` removed → `Solve(x0=...)` gives a nonlinear start.
- Custom simulations: `Get_dof_n` and the `Results_*` methods have defaults; extend them
  only to add results.
- **Breaking:** `Result` raises `ValueError` on an unknown name. Beam rotations are
  `urx, ury, urz`; IncompressibleHyperElastic pressure is `pressure`.
- **Breaking:** `Mesh_Optim(DoMesh, criterion, ...)` takes a callable criterion;
  `Mesh_Optim_ZZ1` and `ZZ1` results removed → see
  `examples/LinearizedElasticity/MeshOptim1.py`.
- Fixes: a Dirichlet dof given twice under Newton; energies and loads after Newton or
  `Set_Iter` read the committed solution; WeakForms on mixed meshes no longer singular.
- **Breaking:** `TrialSolution` is renamed `UnknownValues`.
- Internal: `Problem`, `Term`, assembly and DOF layout live in `Simulations/Problem/`;
  `Solvers/_problem_protocol._Problem` replaces `Solvers.NonlinearProblem`, which is no
  longer exported. `Simulations.Term` and `Simulations.ProblemType` are unchanged.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v7.3.0...v8.0.0

## 7.3.0 (November 13, 2026):

### MPI

- Elastic, Newmark and Newton solved over the ranks match the serial solve. A solver
  other than `petsc` raises, as do `PhaseField` `BoundConstrain` (`lsq_linear` is
  serial) and the `Solve` of a gathered simulation; `Plot_Energy` needs a gathered one.
- `EASYFEA_MPI=off` runs one serial simulation per rank, writing one results file per
  rank.
- The Newton residual norm over the ranks is the root of the summed squares. Under PETSc
  no orphan diagonal is written: it reads only the owned rows.
- `Mesh` element sums (mass, center) count each element once over the ranks; groups
  store `isPartitioned` and `Mesh.center` is the rank's.
- `PhaseField` energies take their zero shortcut on a reduced value, so a disk
  `Set_Iter` no longer hangs.
- `print(simu)` prints on rank 0 only and never communicates: partitioned results are
  rank 0's, under a warning.
- `use_mpi.md` launches with `python -m mpi4py`, so an uncaught exception aborts every
  rank.

### Visualization

- `Vizir._Write_element_solution_file`: values constant over each element, written as a
  degree 0 `HOSolAt`. Every dim-2 group takes the mean of the main-dimension elements
  holding all its nodes, so a boundary face gets its element's value; main-dimension
  groups too on a 3D mesh.
- `Vizir` opens a solution file through one context manager writing its header, warp
  vector and end.

### API

- `Simu.Get_K_C_M_F` returns the assembled matrices, not copies; the time-scheme `A` is
  summed on the values when `C` and `M` share `K`'s pattern.
- Assembling a complex system raises: `b` and `x` are real ndarrays; the CSR column and
  `asCsrMatrix` are gone.
- `BiLinearForm` rows are test functions, columns trial functions.

### Development

- CI: the MPI job installs BLAS and LAPACK and builds `petsc` and `petsc4py` with `uv`,
  cached, so the solves run.
- `ruff format` replaces `black`.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v7.2.0...v7.3.0

## 7.2.0 (November 5, 2026):

### Function spaces and incompressible hyperelasticity

- `Simulations.IncompressibleHyperElastic`: static, perfectly incompressible
  hyperelasticity, displacement and pressure solved together on a Taylor–Hood pair; the
  README and the documentation now list `compressible` and `incompressible` hyperelastic
  simulations (issue #71).
- `Mesh._With_FunctionSpace(problemType, order)`: a field on other elements than the
  geometry's. Not with `Beam`, which raises, or the external variables of `InElastic`
  (issue #71).
- `Simulations.WeakForms` runs on such a space: a `Field` on a group of the mesh stands
  for its elements in the space, and a `Field` of another mesh raises (issue #71).
- `Mesh.Nodes_*(..., problemType=)` selects a field's nodes on such a space, and
  `Plot_BoundaryConditions` draws them. Without it the selection stays on the geometry,
  with a warning the first time a space adds nodes (issue #71).
- `HyperElastic.Result("J")`: the mean of `det(F)` on each element (issue #71).

### Visualization

- `Matplotlib.Plot_BoundaryConditions` draws a non-zero value as an arrow, as `PyVista`
  does; a zero value stays a marker. In both viewers an arrow stays outside the
  material: it starts on its node when it points out of the material, and ends there
  otherwise (issue #71).
- `Plot_Tags` writes each name on its tag, in both viewers, with see-through surfaces in
  3D. It names the mesh's two highest dimensions by default, `dimElems` picks others,
  and lines are always drawn. With `useColorCycler=True` only the highest surfaces or
  volumes drawn and their names take the colors. `Matplotlib.Plot_Tags` draws volumes.
  Removed `plotLegend`, the names being on the tags (issue #71).
- `PyVista.Plot_BoundaryConditions` draws a scalar condition on every node once, as
  Matplotlib does (issue #71).

### API

- Removed `NonLinear.GonzalezStressTensor` and `NonLinear.TimeQuadratureStressTensor`,
  with `HyperElastic.StressType` and `Solver_Set_Stress`: `HyperElastic` samples the
  stress pointwise.
- `PhaseField.U` and `PhaseField.D` replace `PhaseField.ProblemTypes`;
  `PhaseField.problemType` is now `U`, so `add_*`, `Calc_Reaction` and `Get_dofs`
  default to the displacement problem, `add_volumeLoad` included (issue #71).
- Saves written by earlier versions (`Load_Simu`, `Load_Mesh`) are not supported: rerun
  them (issue #71).
- A simulation declares the class attribute `problemTypes`, whose first entry is its
  `problemType`; it replaces `Get_problemTypes()`. `U` names the displacement problem of
  every simulation (`T` on `Thermal`), one `ProblemType("displacement")` for all but
  `WeakForms` (issue #71).
- `Fold_terms` and `_Construct_local_matrix_system` return the local system by slot:
  `{"K": {(rows, cols): {groupElem: K_e}}, "C": ..., "M": ..., "F": {rows: {groupElem: F_e}}}`
  (issue #71).

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v7.1.0...v7.2.0

## 7.1.0 (October 19, 2026):

### Point location and projection

- Point location is vectorized: candidate elements from bounding spheres, reference
  coordinates by an exact inverse map for affine elements (nodes fit `x = ξ J + b`) or
  Newton otherwise, and a point shared by several elements goes to the one it is deepest
  in. Used by `Calc_projector`, `Evaluate_dofsValues_at_coordinates` and DIC (LV mesh
  `Calc_projector`: 28 s → 0.36 s). Curved and distorted elements invert the
  isoparametric map, not its linearization.
- `Calc_projector` extrapolates new nodes outside the old mesh by default
  (`extrapolate=True`), raises when a node gets no reference coordinates, and loses
  `linkCorners`.
- `GroupElem.Get_F_e_pg` and `Get_invF_e_pg` become the private `_Get_J_e_pg` and
  `_Get_invJ_e_pg`, `J[k, d] = ∂x_d/∂ξ_k`. `_Get_nearby_nodes`, `_Get_nearby_elements`
  and `_Get_Mapping` are removed.

### Visualization and IO

- `IO.Gmsh.Save_simu` writes `simu.msh` (+ `simu.msh.opt`) instead of `simu.pos`: nodal
  model views on every node, high-order elements drawn curved.
- `PyVista.Plot(plotMesh=True)` draws each element outline through its mid-side nodes
  (boundary faces only in 3D), as Matplotlib does, instead of VTK's subdivided edges.
- `IO.Paraview.Save_simu` honours `elementFields` and raises `ValueError` on an
  unavailable requested field.
- `IO.GLTF`: a list of arrays gets one buffer view per array.

### API

- `Models.InElastic`: `MaterialPoint.Update` runs one strain-driven step at one point,
  in 2D or 3D.
- Exported: the protocols `IO.MeshSaver`, `IO.MeshLoader`, `IO.SimuSaver` and
  `Viz.Viewer`; `FEM.Get_Pmat`, `FEM.Apply_Pmat`, `Models.InElastic.PointUpdate`; in
  `Utilities`, the MPI reductions, `rank0_only`, `MPI_RANK`, `MPI_SIZE`, `Updatable`.

### Fixes

- FEM: `LinearForm.Assemble` assembles the element vectors (it failed on any mesh);
  `Field` puts the shape function on the active dof, so vector forms no longer couple
  components; `Field` reflected `-`, `/` and `@` keep the operand order;
  `Calc_regulation_projector` keeps every node's row; `_GroupElem.surfaces` normals
  point outward; `TRI15.triangles` drops a duplicated triangle; `Get_Elements_Nodes`
  drops only the nodes beyond the mesh; `Get_dofs_nodes` raises on an unknown direction;
  `Mesh.inDim` is read from the current coordinates.
- Mesher: geo `CircleArc` major arcs no longer take the minor way; physical groups work
  with the geo factory; an unknown `refineGeom` type raises `TypeError`.
- Geoms: `CircleArc` with `P` goes through `P`; `Circle_Coords` rejects `R` below half
  the chord; `Angle_Between` handles one colinear row; `AsCoords` pads 2D rows.
- Models: Miehe's Lode angle no longer gives NaN on a double eigenvalue.
- Simulations: Beam `add_connection_hinged` in 3D frees the given rotations, a list of
  beams builds its structure; PhaseField `Result('uz')` reads z, `str()`, `Save` and
  `Save_Iter` work before any iteration; WeakForms `Result('vx')`/`('ax')` read v and a;
  Thermal 2D matrices scale with the thickness; `SolverType.LGMRES` no longer passes
  `maxiter=None`; DIC keeps a pixel in the element its reference coordinates come from
  and rebuilds its factorizations after load or copy; `_Simu.center` sums over elements
  and Gauss points.
- IO: text files are written as UTF-8, so the GLTF viewer no longer fails on Windows.
- MPI: `import EasyFEA` under `mpirun` no longer needs petsc4py; creating a simulation
  in parallel raises `ModuleNotFoundError` without it.
- Viz: PyVista `_Plotter` honours `off_screen`, `Plot_Geoms` draws a `Point`; Matplotlib
  `Plot_Energy` and `Plot_Iter_Summary` handle one-row figures and empty summaries.

### Development

- Test suite rewritten on the user-facing API (issues #69, #70): shared fixtures and
  exact references, parametrized cases and subtests, no plots.
- CI: branch-coverage gate (`fail_under = 74`) on the installed package; `mpi`-marked
  tests run by `make test-mpi` in their own job; a headless display on Ubuntu and
  Windows, so PyVista movies render.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v7.0.0...v7.1.0

## 7.0.0 (October 10, 2026):

7.0.0 breaks the API in many places, and no aliases are kept. Read the **breaking**
items before upgrading.

### Package layout and import time

- Front-ends leave `Utilities` (**breaking**, no alias): the viewers `Matplotlib` and
  `PyVista` move to `EasyFEA.Viz`, file formats to `EasyFEA.IO`, one module per format
  family (`Gmsh`, `Medit`, `Ensight`, `PyVista`, `Paraview`, `Vizir`, `USD`, `GLTF`).
  `from EasyFEA import Matplotlib, PyVista, IO` keeps working; `Paraview`, `Vizir`,
  `USD` and `GLTF` are read as `IO.Paraview`, ... and no longer imported from the root
  or `EasyFEA.Utilities`. `import EasyFEA` loads neither pyplot nor pyvista (issue #67).
- `MeshIO` is removed: `Gmsh_to_EasyFEA`/`EasyFEA_to_Gmsh` become
  `IO.Gmsh.Load_mesh`/`Save_mesh`, likewise for Medit and Ensight; the PyVista
  conversions and `Surface_reconstruction` move to `IO.PyVista`. The node-order tables
  are renamed `_GMSH_` to `_EASYFEA_` (`DICT_EASYFEA_TO_VTK_INDEXES`, ...) (issue #67).
- Meshes and geometries no longer draw: `Geom.Plot` and `Geom.Plot_Geoms` become
  `Matplotlib.Plot_Geoms`, `Mesh.Get_Paired_Nodes` loses `plot` (the drawing is
  `Plot_Paired_Nodes` in the `Homog1` example), `Mesher.Save_simu` becomes
  `IO.Gmsh.Save_simu` (with its own `openGmsh`) and `Tic.Plot_History` becomes
  `Matplotlib.Plot_Tic_History` (issue #67).
- `Matplotlib.Plot_Geoms` and `PyVista.Plot_Geoms` take `*geoms`, each a geom or a list
  of geoms, so their options are keyword-only (**breaking** for a positional `ax`)
  (issue #67).
- A failed meshing no longer opens a window: the `MeshError` carries the geometries in
  `.geoms`, to draw with `PyVista.Plot_Geoms(error.geoms)` (issue #67).
- `EasyFEA.BUILDING_GALLERY` is replaced by the `EASYFEA_BUILDING_GALLERY` environment
  variable, read at call time: the flag set by `docs/conf.py` used to be read too early
  to take effect (issue #67).
- IO formats share one signature per capability (**breaking**), checked by mypy against
  the `MeshSaver`, `MeshLoader` and `SimuSaver` protocols:
  `Save_mesh(mesh, folder, name, *, useBinary=None)`, `Load_mesh(path)` and
  `Save_simu(simu, folder, N, *, results=())`, which returns what it wrote (the `.pvd`,
  `simu.pos`, the folder of `.glb`/`.usdz` files, or the `vizir4` command). Paraview's
  `nodeFields` becomes `results`; USD and GLTF `Save_mesh` take `name` instead of
  `filename`; `Gmsh.Save_simu` requires `folder`, samples `N` iterations and spells
  `edgecolor`. `useBinary=None` keeps each format's default, an unsupported value raises
  `ValueError` (Ensight is text only, USD and GLTF binary only) (issue #68).
- `Matplotlib` and `PyVista` share one signature per function (**breaking**), checked by
  mypy against the `Viewer` protocol: `Plot`, `Plot_Mesh`, `Plot_Nodes`,
  `Plot_Elements`, `Plot_BoundaryConditions`, `Plot_Tags`, `Plot_Geoms`, `Movie_simu`,
  `Movie_func`. One spelling per option, grouped as object (`deformFactor`), field
  (`result`, `coef`, `nodeValues`), colorbar (`cmap`, `nColors`, `clim`,
  `colorbarTitle`, `plotColorbar`, `verticalColorbar`), style (`color`, `edgecolor`,
  `linewidth`, `alpha`, `plotMesh`, `plotNodes`, `nodeSize`) and annotation (`title`,
  `label`, `showId`, `showGrid`, `plotLegend`, `bounds`). Renamed: Matplotlib `lw`,
  `ncolors`, `colorbarLabel`, `facecolors`, `Movie_Simu`, `Plot_Geoms(name=)`; PyVista
  `verticalColobar`, `show_grid`, `point_size`, `useLegend` (now `showId`, inverted),
  `Plot_Geoms(line_width=)`. After the leading arguments, options are keyword-only; `ax`
  and `plotter` stay backend options. `Matplotlib.Movie_func(func, N, folder, ...)`
  takes `fig` as an optional keyword; both `Movie_simu` and `Movie_func` take `fps`, by
  default 10 for a gif and 24 for a movie (Matplotlib used 30) (issue #68).
- The view covers everything drawn in a figure: a second `Plot_*` on the same `ax` or
  `plotter` no longer shrinks a 3D Matplotlib view to its own object, and PyVista refits
  its camera. `bounds=(xmin, xmax, ymin, ymax, zmin, zmax)` fixes the view; a PyVista
  movie keeps the view of its first frame (issue #68).
- `Plot`'s extra keywords reach the backend's draw call, but its own spelling of a
  shared option (`lw`, `line_width`, `n_colors`, ...) raises `ValueError` (issue #68).
- `import EasyFEA` takes about 0.2 s instead of 0.9 s: pyplot, pyvista, pxr, petsc4py,
  meshio and scipy.optimize load on first use. Optional dependencies are detected with
  `importlib.util.find_spec`, without importing them (issue #66).

### Constitutive laws

- `FEM.Kinematics(groupElem, displacement, matrixType)` replaces `HyperElasticState`
  (**breaking**). Every law reads the strain measures it needs from it, computed once
  and cached: elastic `Compute_Sigma(kinematics)` and `Compute_Psi(kinematics)` replace
  `Calc_Epsilon_e_pg`, `Calc_Sigma_e_pg` and `Calc_Psi_e_pg`; phase field
  `Compute_Sigma(kinematics, d)`, `Compute_C(kinematics, d)` and
  `Compute_psi(kinematics)` replace `Calc_Sigma_e_pg`, `Calc_C` and `Calc_psi_e_pg`;
  hyperelastic `Compute_W`, `Compute_dWde` and `Compute_d2Wde` take a `Kinematics`;
  inelastic behaviors `Integrate(kinematics, z, dt)`; beams `Compute_Epsilon`,
  `Compute_InternalForces` and `Compute_Sigma(kinematics)`. A simulation's strain or
  stress is an `FeArray` on a single element group, `{groupElem: FeArray}` on several
  (issue #63).
- Elastic laws write only their 3D material-frame Kelvin `C` (**breaking**): `_Elastic`
  rotates it, reads Voigt input, applies the 2D hypotheses, inverts and caches. `C` and
  `S` are read-only, `Set_C` loses `update_S`, `Anisotropic` loses `axis1`/`axis2`, and
  the transversely isotropic and orthotropic axes are settable parameters. 3D
  `Anisotropic` honours `useVoigtNotation`, and a 2D `Anisotropic` with out-of-plane
  axes no longer gives a silently wrong `C`; `Anisotropic.Walpole_Decomposition` raises
  (issue #65).
- The Kelvin–Mandel helpers live in one module (**breaking**): `Models` keeps only
  `Get_Pmat` and `Apply_Pmat`. `KelvinMandel_Matrix`, `Project_vector_to_matrix`,
  `Project_matrix_to_vector`, `Project_Kelvin`, `Result_strain_or_stress_field_e` and
  `Reshape_variable` are removed (issue #65).
- Heterogeneous parameters on meshes with several element groups: one model per group,
  each in its own `Term(..., groupElem=g)` (see the how-to *Create models*) (issue #62).
- `print(model)` lists the declared parameters, including heterogeneous ones.
  `HyperElastic.Available_Laws` lists `CiarletGeymonat` and `HolzapfelOgden`. Beam `E`
  and `v`, and the per-branch parameters of `Maxwell` and `Chaboche`, reject arrays.

### Finite element arrays

- One lift, `FeArray.broadcast(value, Ne, nPg, tensor_shape)` (**breaking**):
  `tensor_shape` is required, and a shape that does not fit raises instead of being
  guessed. `asfearray(x, True)`, `FeArray(x, broadcastFeArrays=True)` and
  `Models.Reshape_variable` are removed (issue #64).
- A plain array in `@` or `TensorProd` with an `FeArray` is a constant tensor at every
  point (it used to raise, or silently sum over Gauss points when `nPg == n`). Integer
  indexing on the element or Gauss axis returns a plain `ndarray`; `Norm()` without
  `axis` reduces over the tensor axes only (issue #64).

### Fixes

- `Get_Elements_Tag` and `Get_Nodes_Tag` raise `KeyError` on an unknown tag instead of
  returning an empty array (**breaking**).
- Newton solves the `problemType` it was given, tolerates a zero first residual, raises
  on a NaN or infinite residual (superlu_dist used to crash) and on non-convergence
  under `python -O`.
- MPI partition: nodes are owned through main-dimension elements only, and ghosts come
  from every element touching an owned node.
- Phase field: the psi+ history is stored per element group on mixed meshes;
  `lsq_linear` is chosen in the damage solve; the unlisted `Wdef_e` result that crashed
  is dropped.
- `Mesh.Merge` keeps element and node tags; the `Mesh.coord` setter notifies observers;
  `Get_Nodes_Point` falls back on a distance tolerance; `Get_normals` rejects node index
  `Nn`.
- Paraview reads `Ne` from each iteration's mesh; GLTF and USD `Save_simu` check they
  were given a simulation; PyVista rotation arrows are drawn and normalised; the time
  unit is right at exact boundaries (60 s, 1 h).
- Type annotations across the package, and mypy now sees through the `requires_*` and
  `rank0_only` decorators.

### Development

- `make lint` runs import-linter (pinned in the `lint` extra): a `layers` contract in
  `pyproject.toml` fails on a new upward import between
  `Viz > IO > Simulations > Models > FEM > Geoms > Utilities`; its `ignore_imports` (3
  left) may only shrink (issue #66).
- Tests run in parallel by default (`pytest -n auto`); the `dev` extra adds
  pytest-xdist.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v6.0.0...v7.0.0

## 6.0.0 (October 1, 2026):

- Inelastic materials are written on a contract (**breaking**): a
  `Models.InElastic._Behavior` declares its `Internals` and writes `Update(eps, z, dt)`
  and `Stress(eps, z)` at one 3D point in `jax.numpy`; EasyFEA lifts them to every Gauss
  point, derives the tangent by `jax.jacfwd`, handles plane strain and plane stress, and
  commits the internal state at every converged `Solve` (`Save_Iter` only records it, so
  it can be skipped on some steps). `Newton`, `Trace`, `Deviator`, `Von_Mises_stress`
  help write one. A behavior takes only its elastic model, `_Behavior(elastic)`: `dim`,
  `planeStress` and `thickness` are the model's, `C` its 3D stiffness even in 2D, and
  modifying the model rebuilds the kernel. External variables, such as a temperature,
  are declared as `Externals` and set with `simu.Set_external(T=...)`.
- Shipped behaviors: `Plasticity(elastic, surface, hardening)`, `Norton`, `Chaboche`
  with N back-stresses, and `Maxwell` with N branches. Surfaces (`Yield.VonMises`,
  `Hill`, `DruckerPrager`) and hardening (`IsotropicHardening.Perfect`, `Linear`,
  `Voce`, `Swift`) are plain callables.
- The numpy `Behavior(dim, elastic, yieldSurface, hardening, kinematic, rate, branches)`
  is removed, with `KinematicHardening`, `ViscoPlastic` (`Perzyna` is Norton with
  `A = 1/eta`) and `ViscoElastic` (**breaking**). `Chaboche`'s back-stresses are one
  `alpha` of shape `(N, 6)`, not `alpha0`, `alpha1`, ...; `Simulations.InElastic` no
  longer reports a free energy.
- Inelastic behaviors need jax: `pip install EasyFEA[jax]`. The README lists the
  optional dependencies by extra (`viz`, `io`, `jax`).
- Boundary surfaces of 3D meshes built with the OCC factory are oriented outward, so
  their normals may flip sign.
- Fixed the weights of the 6-point triangle quadrature rule, truncated to about 14
  digits.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v5.0.0...v6.0.0

## 5.0.0 (September 24, 2026):

- A `constant=True` term is reused while its arguments keep the same values, checked
  against a copy taken when it was built, instead of hashed, so array arguments such as
  `material.C` or an array `rho` are cached too, and an in-place write is seen.
  `Elastic` (including Rayleigh damping), `Thermal` and `HyperElastic`'s mass declare
  every solution-independent term constant.
- A `constant=True` term refuses a bound-method operator, and a list, dict, set or
  identity-compared object argument (**breaking**).
- `Term.Scaled(coef, slots=None)` returns a copy multiplied by `coef`, outside the
  cache, so Rayleigh damping reuses the stiffness and mass integrations.
- The term cache is dropped on a mesh notification, and a simulation observes a mesh
  assigned after construction.
- `Simu.Add_terms`, `Simu.Terms_Init` and `Term.Set` are removed (**breaking**): a
  simulation is extended by subclassing it and composing `Get_terms`, and a value that
  changes between steps is a parameter of that subclass (see
  `examples/CardiacElastoDynamics/utils.py`). A simulation saved with added terms
  reloads without them.
- Python 3.10 to 3.14 are supported: 3.9, end-of-life since October 2025, is dropped
  (**breaking**) and 3.14 is added. Annotations use `X | Y` instead of `Union` and
  `Optional`.
- Docs: the gallery keeps its interactive scenes. `docs/requirements.txt` requires
  `trame-vtk>=2.11.15` and `pyvista>=0.49`, and the build fails instead of silently
  falling back to static images. The how-to's `RigidContact` declares itself nonlinear.
- `CREDITS.md` credits JAX and mpi4py.
- Contributors: `make format` and `make lint` run black, ruff and mdformat at the
  versions pinned in the `lint` extra; CI runs `make lint`. All tracked Markdown is
  formatted with mdformat, wrapped at 88 columns.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v4.0.0...v5.0.0

## 4.0.0 (September 8, 2026):

- The local matrix system is declared, not built (issue #55)
  - `Construct_local_matrix_system` is replaced by `Get_terms`, returning a
    `list[Simulations.Term]` (**breaking**). A `Term` names one operator and a string of
    slot letters (`KCMFR`) saying where each array that operator returns belongs;
    `Simulations.Fold_terms` folds the list into the `{groupElem: (K_e, C_e, M_e, F_e)}`
    the assembler consumes.
  - The internal-force sign convention is now uniform (**breaking**): `R` is an
    *internal* force and reaches `F` negated, so `NonLinear.FollowingPressure` and
    `NonLinear.PenaltyContact` — which returned a positive force — now match the other
    nonlinear operators. `F` is reserved for genuine external loads.
  - Every operator a `Term` can tag now takes `elements` **before** `matrixType`
    (**breaking**): a positional `matrixType` must become a keyword. Array arguments
    stay full-group and the result is exact zero outside `elements`.
  - The five `NonLinear` stress operators no longer apply `material.thickness`
    (**breaking**); `_Simu.thickness` is applied by the fold, so thickness has one
    owner.
  - A single-slot term gets its residual from the fold — `-K·u_t`, `-C·v_t`, `-M·a_t`.
    Multi-slot terms return their own.
  - `Simu.Add_terms(*terms, problemType=None)` extends a simulation without subclassing
    it, `Terms_Init` clears them, and a term is its own handle: `Term.Set(**kwargs)`
    updates a value that changes between steps, such as a follower pressure or a
    penalty.
  - `constant=True` builds a contribution once and reuses it across Newton iterations
    and time steps.
  - Three mistakes that used to pass silently now raise: a `tag` on an operator that
    takes no `elements`, a slot count differing from the number of arrays returned, and
    a contribution whose rank does not match its slot.
- Renamed `Models.ModelType` to `Simulations.ProblemType` (**breaking**) and exported
  it, which the move had left out.
- `FEM.LinearForm.Integrate_e` and `FEM.Operators.Linear.V` return a flat
  `(Ne, nPe·dof_n)` array instead of `(Ne, nPe·dof_n, 1)` (**breaking**). Results are
  unchanged.
- `Simulations.WeakForms(isNonLinear=True)` now assembles a residual instead of raising.
- MPI: rewrote the petsc4py installation guide, fixed the PETSc option handling in
  `Simulations.Solvers`, and handled progress output and a missing `mpi4py` under an MPI
  launcher.
- Docs: rewrote the "create a custom simulation" how-to around the term list, and made
  the `FEM` operator catalogue one line per operator again.
- Pinned ruff's rule set in `pyproject.toml` and let it infer the target version from
  `requires-python`. Tests and examples run on coarser meshes.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v3.5.1...v4.0.0

## 3.5.1 (August 21, 2026):

- Added `jax` dependency in `.readthedocs.yaml`.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v3.5.0...v3.5.1

## 3.5.0 (August 21, 2026):

- Added `AlgoType.hht_newmark`, the HHT-Newmark time-integration scheme of Doyen, Ern &
  Piperno (SIAM J. Sci. Comput. 33(1), 2011). Unlike the existing
  generalized-alpha-style `AlgoType.hht`, which blends mass, damping and stiffness all
  by `(1-alpha)`, this keeps the mass term at the full step and only shifts the
  stiffness (internal force) and external load — the discretization the paper proves
  second-order and unconditionally stable for `alpha` in `[0, 1/3]`. `beta` and `gamma`
  are derived from `alpha` rather than left free, since the stability/accuracy proof
  only covers that specific pair.
- Added `Models.HyperElastic.AutoDiff` (issue #53): a hyperelastic law declared from its
  potential `W(C)` alone, differentiated by `jax` (`pip install easyfea[jax]`) instead
  of a hand-written `Compute_dWde`/`Compute_d2Wde`. Checked against every shipped law's
  own closed-form derivatives; see `examples/Hyperelasticity/AutoDiffPotential.py`.
- Examples: the cardiac elastodynamics examples (`BiVentricular.py`,
  `MonoVentricular.py`) now share their material setup through `Get_material` in
  `examples/CardiacElastoDynamics/utils.py`.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v3.4.1...v3.5.0

## 3.4.1 (August 18, 2026):

- Fixed the Python 3.9 import: `FEM/_mesher.py` used `typing.ParamSpec`, which needs
  3.10, so `import EasyFEA` failed on 3.9 in 3.3.0 and 3.4.0.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v3.4.0...v3.4.1

## 3.4.0 (August 18, 2026):

- Renamed the 3.3.0 materials-with-history API (**breaking**, no aliases kept):
  `Simulations.Behaviour` is now `Simulations.InElastic`, `Models.Behaviour` is now
  `Models.InElastic.Behavior`, and `Yield`, `IsotropicHardening`, `KinematicHardening`,
  `ViscoPlastic`, `ViscoElastic` and `MaterialPoint` all moved under `Models.InElastic`.
  The examples moved from `examples/Behaviour/` to `examples/Inelasticity/`.
- Fixed a division by zero in the spectral return at Gauss points where nothing flowed;
  it was masked out of the result but emitted `RuntimeWarning`s on every 3.3.0 solve.
- Examples: assertions now check only analytic, mesh-independent quantities;
  `ThickCylinder` runs one mesh and one pressure ramp instead of a refinement study;
  removed `SpringBack`, which had no closed form to check against.
- Docs: `autodoc_default_options` set `"imported-members": False`, which Sphinx reads as
  `True` since `bool_option()` maps any value to true, so every module documented the
  names it imported. Removed, together with the fifteen `:exclude-members:` lists that
  existed to undo it.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v3.3.0...v3.4.0

## 3.3.0 (August 17, 2026):

- Materials with history (issue #48)
  - Added a small-strain, quasi-static framework for materials whose stress depends on
    the *history* of strain — plasticity, viscoplasticity and viscoelasticity — with
    `Simulations.Behaviour` and `Models.Behaviour`. With no internal variables it
    reproduces `Simulations.Elastic` to machine precision.
  - A behaviour is assembled from independent pieces rather than chosen from a list: an
    elastic law, plus any of a yield surface (`Models.Yield`: von Mises, Hill,
    Drucker-Prager), isotropic hardening (`Models.IsotropicHardening`: linear, Voce,
    Swift), a back-stress (`Models.KinematicHardening`: Prager, Armstrong-Frederick,
    Chaboche), a rate law (`Models.ViscoPlastic`: Norton, Perzyna) and Maxwell branches
    (`Models.ViscoElastic`). Hardening lives in the free energy rather than inside the
    yield function, so N surfaces and M hardening laws are N + M objects instead of N ×
    M.
  - Two local solvers, chosen automatically; `solver="newton"` forces the general one.
    The **implicit solve** advances every internal variable by backward Euler and solves
    one system per Gauss point over the state increments and `dGamma`, with the
    consistent tangent read off the converged local Jacobian. The **spectral return**
    applies when the yield surface is quadratic (`phi^2 = sig:P:sig`) with homogeneous
    `C` and no kinematic hardening or viscous branches: diagonalising `C^1/2 P C^1/2`
    once per material reduces the local problem to one scalar unknown, for *any* linear
    elasticity rather than isotropic only. Where both apply they agree to machine
    precision on stress, state and tangent, which is a test.
  - `Models.MaterialPoint` drives a behaviour at a single Gauss point with no mesh and
    no solver, holding the un-driven components stress- or strain-controlled — the same
    code path assembly uses.
  - `Behaviour.Integrate` takes the total strain and, optionally, the strain the
    increment started from (`epsOld`), supplied by the solver and never stored, so the
    state stays exactly the history variables. This matches MFront's `eto`/`deto`,
    Abaqus' `STRAN`/`DSTRAN` and NEML's `e_n`, and leaves room for local sub-stepping.
  - `_Elastic.Get_sqrt_C_S` now handles a `C` of any shape, including material
    properties given per Gauss point, and computes the square root by a batched `eigh`
    rather than `np.unique` + `sqrtm` — faster even when only two distinct matrices
    exist. It also fixes a cache keyed on `sqrt_C` alone, which crashed after setting
    `S`, and a first call that returned the live cache where later calls returned a
    copy.
  - Added ten examples in `examples/Behaviour/`, each checked against a closed form
    rather than against itself: uniaxial hardening curves, the Bauschinger effect,
    Chaboche superposition, Prony relaxation and Norton creep, Hill's thick cylinder,
    elastoplastic beam bending and the shape factor 3/2, a 3D tensile specimen,
    springback, and a relaxing perforated plate.
- `FeArray` refactor (issue #52)
  - A field's tensor rank is now `ndim - 2`, always, and is never re-read from a shape
    coincidence: a `(Ne, nPg)` FeArray is a scalar field even when `Ne`, `nPg` and the
    tensor width collide. This fixes four separate places that each guessed a field from
    its shape, including reductions that read the result shape rather than the axis.
  - All override logic moved into `__array_ufunc__` and `__array_function__`, as NumPy
    recommends, instead of also overriding operator special methods. `out=` / `where=`
    are stripped to stop the recursion they caused, and FeArray is stripped from
    arguments before delegating so `np.einsum`'s `optimize=` path cannot re-enter the
    protocol.
  - `FeArray.broadcast` is the single entry point for lifting a constant to a field;
    `Reshape_variable` delegates to it. `asfearray` now refuses `ndim < 2` rather than
    silently returning a plain array, and `zeros` / `ones` accept a shape tuple.
- Mesher and Geoms
  - `Mesher`: public 1D meshing, a geometry view on failure, a testable partitioner, and
    transfinite counts decided per curve and sized by the geometry that produced it.
  - `Geoms`: points are exposed as read-only views so a geometry cannot desync, and
    point-in-geometry questions are answered directly instead of re-derived.
  - Surface reconstruction now works for a mesh holding several groups of elements.
- Tags and mesh I/O
  - Tags are stored as node sets, each in its own gmsh entity. Previously
    `gmsh:geometrical` was left unset, so every element landed in entity 0 and every tag
    read back by `Mesher.Mesh_Import_mesh` covered the whole mesh. Tags are sorted on
    the numbers they contain, so `V2` comes before `V10`.
  - Every tag now survives a round trip through meshio: `EasyFEA_to_Gmsh` writes
    `gmsh:physical`, reading picks that array rather than letting a zeroed
    `gmsh:geometrical` overwrite it, a name that is not `P{i}`/`L{i}`/`S{i}`/`V{i}` no
    longer raises, and an unnamed reference 0 no longer invents a tag on a mesh that had
    none.
- MPI
  - `Save_Iter` writes one file per rank, sliced to the local dofs.
  - Added reduction helpers, `Calc_Energy` and `_globalElements`; partition arrays are
    sorted and results are stored with the nodes they cover.
- `HyperElastic`: `active_stress` accepts a per-element or per-Gauss-point field, and
  speed/acceleration field accessors were added.
- `_Eigen_values_vectors_projectors`: uses `np.divide` for the guarded division.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v3.2.2...v3.3.0

## 3.2.2 (August 4, 2026):

- Generalized `TimeQuadratureStressTensor` to non-midpoint schemes via a `coefK`
  argument.
- Updated `simu.Result` for phasefield and hyperelastic simulations.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v3.2.1...v3.2.2

## 3.2.1 (August 3, 2026):

- Cached the global sparse-matrix assembly so repeated assemblies (every Newton
  iteration and time step) reuse a precomputed reduction map instead of rebuilding the
  CSR from scratch — element-agnostic, with results unchanged to floating-point
  round-off (~1e-16 relative).
  - `Simulations/_simu.py`: `__Assemble_csr` caches, per
    `(dof_n, isMatrix, Ndof, contributing groups)`, a map from each element entry to its
    slot in the global CSR data (`__Get_csr_map`, via `@cache_computed_values`). The
    scatter then becomes a single `np.bincount` into scipy's own canonical pattern —
    about 13x faster than the previous `csr_matrix((data, (rows, cols)))` re-sort,
    cutting the `MonoVentricular` matrix-assembly time by ~40%. The map is stored as
    `int32` and is rebuilt only when the groups / `Ndof` / `dof_n` change or the mesh is
    reset.
  - `Simulations/_hyperelastic.py`: the dynamic mass matrix `thickness · ∫ρ N·N`,
    constant across a solve, is now cached (`__Mass_e`, via `@cache_computed_values`)
    instead of rebuilt every Newton iteration; a heterogeneous (array) `ρ` falls back to
    a direct recompute.
  - `examples/CardiacElastoDynamics/MonoVentricular.py`: the constant Robin
    surface-penalty tangents (`top` / `epi`) are built once and reused
    (`_Get_Robin_surface_penalty`, via `@cache_computed_values`), leaving only the
    state-dependent residual contractions in the assembly loop.
  - The geometry-derived caches (CSR reduction maps and mass matrices) are cleared
    together on mesh change / `_Gather`, so they never go stale or accumulate across a
    remesh.
- The complete non-linear residual — internal, inertia and damping forces — is now
  assembled into `F_e` inside `Construct_local_matrix_system`, and
  `NonLinear.KelvinVoigtDamping` returns its viscous residual alongside the
  configuration tangent and damping matrix. For a non-linear problem the solver no
  longer re-adds the time-scheme history terms (`−C·v_t`, `−M·a_t`); a custom simulation
  must therefore return the complete residual `−R(u)` in the `F_e` slot. See the updated
  "create a custom simulation" and pipeline how-tos.
- `NonLinear.TimeQuadratureStressTensor`: updated the adaptive-quadrature convergence
  criterion.
- `PyVista.Plot`: added a `scalar_bar_kwargs` argument to customise the scalar bar.
- Updated the "create a geometry" how-to for the `copy=True` argument.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v3.2.0...v3.2.1

## 3.2.0 (July 29, 2026):

- Energy-conserving stresses for `HyperElastic` dynamics
  - The internal force can now be sampled by an energy-conserving stress, so a free (no
    external load, no damping) `AlgoType.midpoint` run keeps the total energy `KE + W`
    constant where the default `pointwise` stress drifts. `HyperElastic.StressType` and
    `Solver_Set_Stress` select `pointwise` (default), `gonzalez`, or `quadrature`; both
    non-default stresses require `AlgoType.midpoint`.
  - `Operators/NonLinear.py`: new `GonzalezStressTensor` — the energy-momentum
    discrete-gradient stress `Ŝ = S̄ + α Δe`, which conserves `KE + W` exactly, for any
    law, from a single stress evaluation.
  - `Operators/NonLinear.py`: new `TimeQuadratureStressTensor` — the PK2 stress averaged
    along the step's strain path `∫₀¹ ∂W/∂e(eⁿ + s Δe) ds`, integrated by a
    Clenshaw-Curtis rule (`__clenshaw_curtis`); a discrete gradient up to the quadrature
    error, which converges spectrally in `nPoints` (`1, 2, 3` recover the midpoint,
    trapezoid and Simpson rules). Intermediate nodes are `_StrainPathState`, a
    strain-only state no displacement produces.
  - `Operators/NonLinear.py`: new `__AdaptiveTimeQuadratureStressTensor` — passing
    `quadTol` instead of a fixed `nPoints` refines the rule element by element until
    each element's own integrated energy defect `∫ (S:Δe − ΔW)² dΩ ≤ quadTol² ∫ ΔW² dΩ`
    is met, spending points only where the step is nonlinear; the per-step point count
    is saved to the results as `quadNPoints`.
  - `Operators/NonLinear.py`: new `ActiveStressTensor` — the fiber active stress
    `τ (T̂ ⊗ T̂)` is assembled by its own operator and no longer folded into
    `Compute_dWde`, which stays exactly `∂W/∂e` (the invariant the energy-based schemes
    rely on).
  - Added the `examples/Hyperelasticity/Hyperelas5.py` example comparing the stress
    schemes on a free-vibrating cantilever (energy drift, cost, and adaptive point
    count).
- Updated the Newton-Raphson convergence options.
- `PyVista._setCameraPosition`: added `bounds` arguments.
- Updated `examples/CardiacElastoDynamics/MonoVentricular.py` and minor `_group_elem.py`
  cleanups.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v3.1.0...v3.2.0

## 3.1.0 (July 1, 2026):

- Contact (issue #47)
  - Added a frictionless penalty-contact framework for unilateral contact against a
    rigid obstacle, solved as a non-linear problem with Newton-Raphson.
  - `Operators/NonLinear.py`: new `PenaltyContact` operator returning the contact
    tangent/residual `(K_e, F_e)` from a precomputed signed normal gap `gap_e_pg` and
    outward unit normal `normal_e_pg` sampled at the contact-surface Gauss points.
  - `FEM/_group_elem.py`: added `_GroupElem._Get_gap_and_normal`, which projects the
    deformed contact-surface Gauss points onto a rigid obstacle to produce the gap and
    normal consumed by `PenaltyContact`.
  - Added examples in `examples/Contact/`.
  - Removed the obsolete `examples/LinearizedElasticity/Contact1.py` example.
- Cardiac elastodynamics (issue #42)
  - Added the `BiVentricular` example
    (`examples/CardiacElastoDynamics/BiVentricular.py`)
  - Exposed the viscoelastic (Kelvin-Voigt) arguments in the `CardiacElastoDynamics`
    constructor and updated its shared `utils.py`.
- Created a new LinearizedElasticity example according to discussion #49.
- `FeArray`: added a `reshape` override that preserves the `(Ne, nPg)`
  element/Gauss-point leading axes when possible and otherwise degrades to a plain
  ndarray, and exposed `ravel` as a reduction.
- `Utilities/_tic.py`: timing now uses `MPI.Wtime` when MPI is available and
  `time.perf_counter` otherwise, instead of `time.time()`.
- `NonLinear.FollowingPressure`: updated the einsum contractions.
- `PyVista.Plot_BoundaryConditions`: added a `opacity` argument.
- `_mesher._Organise_Surfaces`: reworked the surface-organisation logic.
- Minor `_group_elem.py` and `Normalize` cleanups.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v3.0.0...v3.1.0

## 3.0.0 (June 24, 2026):

**Breaking changes:**

- Split the `Display` module into two focused modules, with no backward-compatibility
  shim (issue #46). Update `from EasyFEA import Display` to
  `from EasyFEA import Matplotlib, Terminal` and rename the calls accordingly.
  - `Matplotlib` (renamed from `Display`): all matplotlib plotting — `Plot`,
    `Plot_Mesh`, `Plot_BoundaryConditions`, `Plot_Tags`, `Plot_Energy`,
    `Plot_Iter_Summary`, the `Movie_*` functions, `Save_fig`, `Init_Axes`, the
    matplotlib re-exports, and the `requires_matplotlib` guard (e.g. `Display.Plot`
    becomes `Matplotlib.Plot`).
  - `Terminal` (new): console helpers `MyPrint`, `MyPrintError`, `Section`, and `Clear`
    (e.g. `Display.Clear` becomes `Terminal.Clear`).

**Performance:**

- Sped up FEM operator assembly, cutting the cardiac MonoVentricular matrix-assembly
  time by ~41% with results equivalent to within 1e-13; all changes are
  element-agnostic.
  - `Operators/NonLinear.py` and `Operators/Bilinear.py`: fused the einsum contractions
    (collapsing the Gauss-point sum and dropping the large intermediates); the geometric
    tangent now exploits the block structure `Sig = I_dim (x) sig` (textbook
    `Ksigma = g (x) I_dim`), removing the dense 9x9 `Sig` build and the wide
    contraction.
  - `Models/HyperElastic/_laws.py` (HolzapfelOgden): common-subexpression elimination of
    the isotropic/anisotropic terms, dropped the identically-zero
    `dWdI{4,6,8} * d2I{4,6,8}dC` contributions, and fibers are normalized once in the
    constructor.
  - `Models/HyperElastic/_state.py`: the state no longer re-normalizes directions (now
    pre-normalized by the material), and `__Build_De` is built loop-free.
  - Added the `Normalize(array, axis=-1)` free function to `EasyFEA.FEM`.

**Examples:**

- Migrated every example (`Beam`, `CardiacElastoDynamics`, `DIC`, `Hyperelasticity`,
  `LinearizedElasticity`, `MachineLearning`, `Meshes`, `PhaseField`, `Thermal`,
  `WeakForms`, `HelloWorld`) to the new `Matplotlib` / `Terminal` API (issue #46).

**Documentation:**

- Updated the README, the beginner's guide, and the how-to / API pages for the
  `Matplotlib` / `Terminal` split.
- Refreshed the "Create a custom simulation" guide for the multi-element-group
  `Construct_local_matrix_system` API (now returning `{groupElem: (K_e, C_e, M_e, F_e)}`
  over `mesh.Get_list_groupElem()`, with the `Get_*` integration helpers accessed on
  `groupElem`), added an "Extend an existing simulation" section based on the
  `MonoVentricular` example, and cross-linked the FEM `Operators` catalogue.

**Other:**

- Updated the `zorder` and `alpha` arguments in the matplotlib plotting functions.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v2.0.0...v3.0.0

## 2.0.0 (June 23, 2026):

Meshes can now contain **several element groups of the same (main) dimension**, so
mixed-element meshes are supported end-to-end — for example a contour meshed with
`Mesh_2D([], ElemType.QUAD4)` in
`https://easyfea.readthedocs.io/en/stable/examples/Meshes/Mesh2_2D.html` that gmsh fills
with `QUAD4 + TRI3` (issue #44).

**Breaking changes:**

- `mesh.groupElem`, `mesh.elemType`, and `mesh.connect` now raise `AmbiguousGroupError`
  when more than one group shares the main dimension (they cannot return a single value
  for a mixed mesh). Iterate `mesh.Get_list_groupElem(mesh.dim)` instead.
- Removed `mesh.Get_rows_e`, `mesh.Get_columns_e`, and `mesh.nPe`; use the corresponding
  members on each `groupElem` (the assembly path already loops per group).
- Renamed `Display.Plot_Result` to `Display.Plot`.

**Multi-element-type support (issue #44):**

- Reworked the writers to loop over `mesh.Get_list_groupElem(dim)`, concatenating
  per-element results in `mesh.Ne` order: `Display.Plot`, the PyVista export (`MeshIO`),
  `Mesher.Save_Simu`, and the `Paraview` VTU/PVTU export (both serial and MPI).
- Made the mesh utilities multi-group aware: `Elements_Nodes`,
  `Evaluate_dofsValues_at_coordinates`, `Get_meshSize`, `Get_Quality`, and the MPI
  `_Gather` (coordinates are now gathered across every group). The generic result path
  `simu._Get_values` and the per-element stress/strain computations now assemble per
  group via `groupElem.Locates_sol_e`.
- Updated the core `Mesh` functions and meshing helpers to operate on the list of
  element groups and removed the internal `mesh.__groupElem` shortcut.

**Display:**

- Refactored the `Display` functions; renamed `Display.Plot_Result` to `Display.Plot`
  and reworked `Plot_Mesh` together with the handling of the `result`, `plotMesh`, and
  `plotDim` arguments.

**MPI:**

- Improved MPI behavior in the simulations and in `Solvers.py` (issues #26 and #44).

**Other:**

- `NonLinear.FollowingPressure`: updated the argument order.
- Removed `optimize="optimal"` in `EasyFEA/FEM/_linalg.py`.
- Added the `Homog5` example to the documentation gallery, added a mesh-creation
  assertion in `_beam.py`, and fixed documentation warnings.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v1.11.0...v2.0.0

## 1.11.0 (June 15, 2026):

- Created the `EasyFEA.FEM.Operators` module, gathering the element-level operators that
  integrate a form over the Gauss points (issue #43).
  - `Bilinear`: `UV`, `GradUGradV`, `GradU_A_GradV`, `LinearizedElasticity`,
    `MassAlongNormal`, and the beam operators `BeamBending`, `BeamShear`,
    `BeamStiffness`, `BeamMass`.
  - `Linear`: `V`.
  - `NonLinear`: `SecondPiolaKirchhoffStressTensor`, `KelvinVoigtDamping`,
    `FollowingPressure`.
  - Refactored the simulations to assemble their element matrices through these
    operators.
- Introduced finite-strain viscosity and active stress in hyperelasticity (issue #42).
  - Kelvin-Voigt viscosity `material.eta` (large-strain `Σ_visco = η·Ė`), delivered
    through `NonLinear.KelvinVoigtDamping`, which returns both the damping matrix and
    the configuration tangent so the gap is closed without touching the time-scheme
    coefficient mechanism.
  - Fiber active stress `material.active_stress` along a direction registered with
    `material.Set_active_stress_vec`.
- Added the `CardiacElastoDynamics` example (`MonoVentricular.py`): a passive + active
  hyperelastic left-ventricle simulation reproducing *Benchmark i: monoventricular
  mechanics* of the cardiac elastodynamics benchmark (Comput. Methods Appl. Mech.
  Engrg.), with analytic and `cardiac_benchmark_toolkit` (`vtu`) fiber/sheet sources
  (issue #42).
- Refactored `Construct_local_matrix_system` and made `HyperElasticState` operate on a
  `groupElem`; the velocity is now passed explicitly to `KelvinVoigtDamping` instead of
  being stored on the state (issue #44).
- Added `FeArray` reduction methods and an `integrate` helper, and fixed a
  `FeArray.broadcast` ambiguity on per-element tensors via `tensor_ndim`.
- Fixed a shared mutable-default-dictionary bug in the `Save_Iter` functions that leaked
  iteration keys across calls and across simulations in the same process.
- Fixed bugs in `phaseField._Calc_Sigma_e_pg`, in the `LinearizedElasticity` examples,
  in `groupElem._Get_Mapping` / `Get_pointsInElem` (local connectivity), and in the
  `Mesher` MPI partitioning (snapshot connectivity before `gmsh.partition`).
- Fixed an `mpi4py` deadlock on plain `python` and a `petsc4py` double-initialization
  warning.
- Updated `Mesher.Mesh_Import_mesh` to reconstruct physical groups from gmsh entities
  and to accept a `meshOrder` argument; renamed `wedge` to `penta` in
  `MeshIO.DICT_ELEMTYPE_TO_ENSIGHT`.
- Documentation: added an `Operators` section to the FEM API and a "from element
  operators to the global system" section to the solve-pipeline guide; improved the
  introduction docstrings of every simulation; referenced `CardiacElastoDynamics` in the
  docs and READMEs.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v1.10.1...v1.11.0

## 1.10.1 (May 31, 2026):

- Fixed flaky `test_Evaluate_dofsValues_at_coordinates_2D` and `_3D`: replaced the
  unseeded random-node sample with a vectorized `assert_allclose` over all nodes
  (tolerance now reflects Newton inverse-mapping precision).
- Loosened machine-precision tolerances in `TOLS_TIP` and `TOLS_DISTRIB` (beam tests)
  from `1e-12` to `1e-11` to absorb harmless float noise.
- Updated documentation and example READMEs to reference Timoshenko beams alongside
  Euler-Bernoulli, with a pointer to `Beam2` as the worked Timoshenko example.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v1.10.0...v1.10.1

## 1.10.0 (May 31, 2026):

- Created `euler_implicit` and `euler_explicit` hyperbolic algorithms.
- Continued work on Timoshenko beams (issue #39).
  - Replaced Jouravski's formula with Cowper's (1966) shear correction factor in
    `_Get_shear_correction_factor`.
  - Prevented shear locking for Timoshenko elements.
  - Updated shear correction factor docstrings.
  - Updated links to fem object.
- Fixed bug in `hyperelastic._Calc_W` function.
- Created `simu.__Get_Ndof` function and refactored `simu._Get_*_n` functions to use it.
- Simplified `simu._Solver_Apply_Dirichlet` function.
- Removed `_ScipyLinearDirect` function.
- Updated the default element type in `Mesh_Beams` function.
- Improved `Matrix System Solvers` documentation in `docs/api/simulations.md`.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v1.9.2...v1.10.0

## 1.9.2 (May 21, 2026):

- Created the `CiarletGeymonat` hyperelastic law.
- Fixed bug for `hht` algorithm in `simu._Solver_Evaluate_u_v_a_for_time_scheme`
  function.
- Created `simu.__Bc_check_inputs` function.
- Updated the argument position in `simu.Solver_Set_Hyperbolic_Algorithm`.
- Improved `FeArray` functions.
- Updated the `_Write_solution_file` function in `Vizir.py`.

**Full Changelog:** https://github.com/matnoel/EasyFEA/compare/v1.9.1...v1.9.2

## 1.9.1 (May 5, 2026):

- Improved how invalid characters are handled by `EasyFEA/Utilities/Display.py` function
- Removed pyvista version restriction and close
  https://github.com/pyvista/pyvista/issues/8628.
- Removed hard-coded elemType in `EasyFEA/Utilities/MeshIO.py`

## 1.9.0 (May 4, 2026):

- Worked on issue #38 and improved static and dynamic Euler-Bernoulli beam simulations.
  - Introduced new tests and examples.
  - Examples now compute Ty, Mz and N when needed.
  - Set scipy as the default solver for beam simulations.
  - Create beam.add_lineLoad override.
- Started working on timoshenko beams in #39.
- Refactored `GroupElemFactory` with `GROUP_CLASS_MAP`
- Removed bug in `Display.Movie_Simu` introduced in #21 updates.
- Updated `simu.Result` behavior for not implemented results.
- Updated parabolic and hyperbolic time schemes when the simulation is using Lagrange
  multipliers.
- Improved display function behavior with inDim calculation.
- Updated `simu.Calc_Reaction` and return just dofs values in seq mode.
- Removed `MPI_COMM` in `solvers._PETSc` function.
- Improved `simu.__Bc_Integration_Dim` function.
- Fixed bug in `MeshIO._Set_Tags` function.
- Updated PyVista.Plot_Tags function
- Created a mesh.Merge function,
- Updated tol to `1e-12` in `tests/Models/phasefield_test.py`
- Updated optionTex in `EasyFEA/Utilities/Display.py`
- Updated pyvista to version (\<=0.47.3) until the following issue is fixed:
  https://github.com/pyvista/pyvista/issues/8628

## 1.8.5 (April 22, 2026):

- Improved solver behavior when simulations are using Lagrange boundary conditions.
- Simplified homogenization examples.
- Set petsc4py options by default in EasyFEA/Simulations/\_simu, even if petsc4py is not
  available.

## 1.8.4 (April 20, 2026):

- #26 Improved mpi behavior:
  - Removed coordGlob array in mesh and groupElem.
  - Add ghost cells and ghost points in EasyFEA/Utilities/Paraview.py
- Fixed a bug in Meshio.\_GroupElem_to_PyVista function.
- Updated phase field examples.
- Created Save and Load functions for mesh object.
- Created Folder_test.py

## 1.8.3 (April 7, 2026):

- Migrated CI/CD and ReadTheDocs to `uv` for dependency management.
- Improved performance of `_phasefield.__Spectral_Decomposition` in 2D and 3D.
- Fixed rounding errors in `_phasefield.__Spectral_Decomposition` in 3D.
- Updated `mesher.Save_Simu` function.
- Improved `mesher._Mesh_Get_Mesh` profiling (#26).

## 1.8.2 (April 1, 2026):

- Improved `simu._Solver_Set_PETSc4Py_Options` function (#26).
- Updated the meshSize in Hyperelasticity examples.

## 1.8.1 (March 29, 2026):

- Improved Sphinx documentation.
- Renamed `isHollow` to `isFilled` across all geometry classes (`Domain`, `Circle`,
  `Points`, `Contour`), with an inverted default value (`False`). Specifically,
  `isHollow=True` becomes `isFilled=False`, and `isHollow=False` becomes
  `isFilled=True`.
- Improved the CONTRIBUTING guide.
- Fixed a bug in `simu.folder` and `simu.Load_Simu`.

## 1.8.0 (March 28, 2026):

- Resolved issue [#26](https://github.com/matnoel/EasyFEA/issues/26): Implemented full
  MPI support for distributed-memory parallel simulations using `petsc4py`.
  - Created `EasyFEA/Utilities/_mpi.py` with MPI utility functions (`Concatenate_array`,
    `Sync_dofsValues`).
  - Added `rank0_only` decorator and applied it to public functions in `Display`,
    `PyVista`, and `Paraview` modules.
  - Implemented `simu._Gather` and `mesh.Gather` functions to assemble distributed
    results on rank 0.
  - Added `Folder.Rank_Dir` function for rank-specific output directories.
  - Refactored the `Paraview` module to handle MPI results with per-rank `.vtu` files.
  - Improved PETSc solver options and pipeline; set GAMG as the default preconditioner.
  - Fixed memory leaks in the PETSc solver using `PETSc.garbage_cleanup()`.
  - Updated the Newton–Raphson algorithm for MPI context.
  - Fixed bugs in `simu.Save_Iter`, `simu.folder` setter, `_mpi.Concatenate_array`, and
    `solver.__Get_unique_dofs`.
- Improved Sphinx documentation by adding a comprehensive how-to section.
- Merged PR [#36](https://github.com/matnoel/EasyFEA/pull/36) with updates: Improved
  `examples/README.rst`.
- Resolved issue [#37](https://github.com/matnoel/EasyFEA/issues/37): Added examples in
  docstrings.
- Created `MeshIO.Merge` function to combine multiple meshes.
- Added `simu.Get_dofs` function.
- Exported `AlgoType` in `EasyFEA/__init__.py`.
- Improved `FeArray` implementation.
- Improved `simu._Solver_Apply_Dirichlet` and `simu.__Solver_Get_Dirichlet_A_x`
  functions.
- Updated `simu.Results_Set_Iteration_Summary` behavior.
- Improved `EasyFEA/Models/_phasefield.py` and related phase-field examples.
- Improved `mesher._Mesh_Generate`.
- Refactored `EasyFEA/Utilities/_tic.py` to prevent memory issues.
- Removed the `numba` optional dependency.
- Fixed a bug in `PyVista.Plot_Elements`.

## 1.7.4 (March 8, 2026):

- Removed `additionalPoints` from `examples/LinearizedElasticity/Homog4.py`.
- Added Git LFS tracking for `*.png` files.
- Resolved issue #8: Added DIC examples.

## 1.7.3 (March 4, 2026):

- Updated Sphinx Gallery and model viewer.
- Fixed a bug in the `mesh.Get_Node_Values` function when the mesh contains orphan
  nodes.
- Improved and closed issue #35: Export EasyFEA results to USD format.
- Added Git LFS tracking for `*.msh` files.
- Fixed periodic boundary conditions in `Homog4.py` and introduced `Homog5.py`.

## 1.7.2 (February 14, 2026):

- Updated the `_requires` module.
- Resolved issue **#34** to enable export of EasyFEA results to **GLB** format.
- Resolved issue **#35** to enable export of EasyFEA results to **USD** format.
- Implemented an interactive gallery using the **GLB** format and the **model-viewer**
  component.

## 1.7.1 (January 30, 2026):

- Updated the `Mesh.Nodes_*` methods.
- Removed the `groupElem.assembly_e` property.
- Added a `SwapOrientation` option for the crack plugin.
- Clarified the `groupElem._Get_sysCoord_e` method.
- Created the `PyVista.Plot_Arrows` function.
- Updated surface normals for 3D elements:
  - Ensured consistent coordinate usage across element groups.
  - Utilized all coordinates in the `MeshIO.Surface_reconstruction` function.
  - Guaranteed outward-facing normals for all mesh faces in `groupElem._Get_sysCoord_e`.
- Updated Sphinx documentation:
  - Updated `docs/html_theme_options`.
  - Reset Geoms instance numbering and ensured `BUILDING_GALLERY` is set to `False`
    during gallery construction.
  - Updated LaTeX options in the documentation.
  - Removed `\begin{alignat}` from `.. math::` environments.
- Updated optional dependencies:
  - Marked `meshio` as an optional dependency.
  - Marked `imageio` as an optional dependency.
  - Added `io` to optional dependencies.
  - Added `viz` to optional dependencies.
  - Updated optional dependencies in `.github/workflows/tests.yaml`.
  - Marked `matplotlib` and `pyvista` as optional dependencies.

## 1.7.0 (January 18, 2026):

- Updated EasyFEA api and sphinx documentation.

## 1.6.5 (January 10, 2026):

- Fixed bug in `mesh_test.py`.
- Updated `imageio[ffmpeg]` to `imageio-ffmpeg` in README.
- Added `tol` parameter in `groupElem._Get_coord_Near` method.
- Removed `jupyter` and `zip` outputs from docs examples.
- Fixed issue #31: Created `Folder.Results()` function and removed `Folder.RESULTS_DIR`.
- Updated links and warnings in docstrings.
- Switched from `reStructuredText` to `Markdown` in Sphinx documentation.
- Added mathematical formulations for simulations.

## 1.6.4 (January 5, 2026):

- Updated sphinx documentation.
- Updated `ElasOrthotropic` implementation.
- Defined `ElasOrthotropic.Walpole_Decomposition` method.
- Updated how `Walpole_Decomposition` functions are checked during unitests.
- Create `mesh.Calc_regulation_projector`.
- Updated mpi4py and numba as optional dependencies.

## 1.6.3 (January 2, 2026):

- Updated the `Result_in_Strain_or_Stress_field` function and its calls to replace
  `field_e` with `field_e_pg`.
- Added `Field.Evaluate_e` and `Field.Evaluate_n` methods to evaluate functions on
  elements or nodes.
- Added the `von_mises_stress` function in `examples/WeakForms/LinearElasticity1.py`.
- Fixed a bug in the `Display.Plot_Result` function when `nodeValues=False`.
- Clarified the `Mesher._Mesh_Get_Mesh` function and moved the `_gmsh_interface.py`
  module to `_gmsh.py`.
- Began work on issue [#26](https://github.com/matnoel/EasyFEA/issues/26): Solve
  simulations using petsc4py and MPI.
- Added the `Gauss._Gauss_factory_nPg` function and refactored Gauss point construction.
- Updated the `Paraview.__Make_pvd` function to use relative paths for accessing VTU
  files.
- Improved the `MeshIO` module.
- Renamed `mesh.coordGlob` to `mesh.coord`.
- Created `examples/LinearizedElasticity/Homog4.py`.
- Implemented the `ElasOrthotropic` model.
- Fixed issue [#27](https://github.com/matnoel/EasyFEA/issues/27): Corrected bug in
  `PhaseFieldSimu._Calc_Psi_Ext` method.
- Updated iteration printing in Display, Paraview, and PyVista functions.
- Addressed issue [#29](https://github.com/matnoel/EasyFEA/issues/29): Clarified the
  `Simu.add_pressureLoad()` function.
- Updated the `simu.add_neumann` function.
- Resolved issue [#28](https://github.com/matnoel/EasyFEA/issues/28): Added topology
  optimization example.
- Enhanced the Sphinx documentation.

## 1.6.2 (November 20, 2025):

- Updated homogenization examples.
- Improved documentation.
- Removed pandas dependency.
- Enhanced `Tic.Plot_History` functions.
- Updated the `mesh.Evaluate_dofsValues_at_coordinates` function.
- Refactored mesh functions in `_gmsh_interface.py`.
- Updated functions in `EasyFEA/fem/_forms.py` used by
  `EasyFEA/simulations/_weak_forms.py`.

## 1.6.1 (November 9, 2025):

- Updated the thermal simulation description.
- Refactored the use of time schemes for nonlinear problems.
- Clarified the names and descriptions of the simulation solver functions.

## 1.6.0 (November 8, 2025):

- Updated the `Display` and `PyVista` functions.
- Updated the construction of `dict_tags` in the `_Meshio_to_EasyFEA` function.
- Improved the `hyperelastic` simulation to handle `hyperbolic` problems.
- Organized and enhanced the documentation scripts.
- Improved `hyperelastic` models for `2D` simulations under the plane strain assumption.

## 1.5.5 (November 5, 2025):

- Updated the solver parameter in the `phasefield` model.
- Added an assertion in `_Simu.Get_K_C_M_F` to detect multiple problem types.
- Updated `PositiveParameter` to `PositiveScalarParameter` in some models
  [#23](https://github.com/matnoel/EasyFEA/issues/23).
- Renamed `_pyVistaMesh` to `_pvMesh` in `EasyFEA/utilities/PyVista.py`.
- Updated `PyVista._setCameraPosition` with its docstrings and modified how the function
  is called.
- Added the `I6` and `I8` invariants in `EasyFEA/models/_hyperelastic.py`.
- Added `VectorParameter` and `_CheckIsVector` in `EasyFEA/utilities/_params.py`.
- Updated the behavior of `TensorProd` and `Project_Kelvin` functions for `FeArray`.
- Updated vector checks in `EasyFEA/models/_hyperelastic.py`.
- Created the `HolzapfelOgden` hyperelastic law in
  `EasyFEA/models/_hyperelastic_laws.py`.
- Updated FEM solvers:
  - Updated the `Newton_Raphson` algorithm.
  - Removed the `simu.solverIsIncremental` option.
  - Updated `newmark`, `midpoint`, and `hht` acceleration formulations to displacement
    formulations.
  - Updated `Set_Rayleigh_Damping_Coefs` to ensure the matrix is updated in
    `EasyFEA/simulations/_elastic.py`.
  - Revised the use of the `Newton_Raphson` algorithm in nonlinear simulations.
  - Updated the `Newton_Raphson` algorithm to print the residual L2 norm (with applied
    boundary conditions).
- Updated the `TensorProd` function in `EasyFEA/fem/_linalg.py`.
- Updated hyperelastic chain rules to ensure cross-term derivatives used in `d2W`
  utilize tensor products.
- Refactored the `HyperElastic` static class into a `HyperElasticState` class for
  improved performance and code readability.
- Applied the `cache_computed_values` decorator to replace outdated caching methods in
  `EasyFEA/fem/_group_elems.py` and `EasyFEA/models/_hyperelastic.py`.
- Fixed a bug in the first derivatives of anisotropic invariants `I4`, `I6`, and `I8`.
- Fixed a bug in the penalization solver.
- Added the bulk modulus term to the `MooneyRivlin` hyperelastic law.
- Added the bulk modulus term to the `Saint-Venant-Kirchhoff` hyperelastic law.

## 1.5.4 (October 23, 2025):

- Fixed issue [#23](https://github.com/matnoel/EasyFEA/issues/23): Descriptors are now
  used to simplify property creation in classes.
- Fixed issue [#24](https://github.com/matnoel/EasyFEA/issues/24): Introduced the
  `Construct_matrix_system` function and removed all `Assembly` functions. This reduces
  the amount of code required for each simulation.
- Fixed a bug in the `_Create_Lines` dispatch methods.
- Updated the `_Write_solution_file` function in `utilities.Vizir.py`.
- Fixed a bug in `Get_pointsInElem` caused by `nan` values in normalized arrays.
- Added the `mesh.Evaluate_dofsValues_at_coordinates` function.
- Added the `HolzapfelOgden` hyperelastic law in the
  `examples/HyperElastic/HyperElasticLaws.py` script.
- Removed the `useNumba` property from `simu` and `models`.
- Removed the `dim` argument from the `Thermal` model.
- Updated functions in `EasyFEA/utilities/_params.py`.
- Clarified tests for `phasefield`.

## 1.5.3 (October 1, 2025):

- Added the `I8` invariant to the `examples/HyperElastic/HyperElasticInvariants.py`
  script.
- Fixed issue [#22](https://github.com/matnoel/EasyFEA/issues/22): Implemented
  `singledispatch` methods in `_gmsh_interface.py`, `geoms/_utils.py`, `_simu.py` and
  `PyVista.py` to improve code readability.
- Introduced the `BUILDING_GALLERY` option and updated the `Display.Clear` function to
  ensure the `Tic` history is initialized when `BUILDING_GALLERY = True`.

## 1.5.2 (September 11, 2025):

- Fixed a bug in the `Mesh.Translate`, `Mesh.Rotate`, and `Mesh.Symmetry` functions.
- Added the `MeshIO.EasyFEA_to_Ensight` and `MeshIO.Ensight_to_EasyFEA` functions.
- Fixed a bug in the matrix order in the `Paraview.Save_simu` function.
- Added a `depth` option to the `Folder.Dir` function.
- Updated the docstrings for weak forms.
- Fixed a bug in the `Vizir.__Write_HOSolAt_Solution` function.
- Added a `concatenate` option to the `Field.Get_coords` function.
- Added the `groupElem.Get_normals_e_pg` function.
- Updated `mesh.Get_normals` to use the `groupElem.Get_normals_e_pg` function.
- Fixed the path used in the Sphinx documentation.
- Fixed a bug in `Mesh.Nodes_Tags`.

## 1.5.1 (July 23, 2025):

- Improved documentation by adding more animated GIFs
- Updated `MeshIO.Surface_reconstruction`.
- Updated `Material.WeakForms` docstrings.
- Fixed issue [#21](https://github.com/matnoel/EasyFEA/issues/21):
  - Clarified `Display.py` and `PyVista.py` modules.
  - Improved `Plot_Tags` functions.
- Improved mesh and element group tagging.
- Fixed bug in `_Additional_Points()`.
- Switched `GroupElemFactory` `_Create` and `Create`.

## 1.5.0 (July 16, 2025):

- Updated Python version in README.md.
- Updated Display module according to modifications in
  [#19](https://github.com/matnoel/EasyFEA/issues/19).
- Updated Vizir module.
- Updated MeshIO docstrings.
- Fixed mypy and ruff type issues.
- Renamed `linesVector_e` to `rowsVector_e` and `linesScalar_e` to `rowsScalar_e` in
  simulations and group of elements.
- Fixed issue [#20](https://github.com/matnoel/EasyFEA/issues/20): Users can now perform
  finite element analysis by simply providing weak form functions.
  - Renamed Materials to Models.
  - Created `Field`, `BilinearForm`, `LinearForm`, `Materials.WeakForms`, and
    `Simulations.WeakFormSimu`.
  - Created 2 Poisson and 2 linear elasticity examples with tests.
- Improved the documentation by providing as many animated GIFs as possible.

## 1.4.8 (July 7, 2025):

- Updated meshio's fork dependency in `pyproject.toml` [dev].
- Fixed mypy types.

## 1.4.7 (July 7, 2025):

- Updated visualization modules: `Vizir.py`, `PyVista`, and `Display.py`.
- Added new topological information (`Nedge`, `Nvolume`) for each element group.
- Added `surfaces` and `edges` data for each element group.
- Created `MeshIO.Surface_reconstruction()` method.
- Added meshio tests covering surface reconstruction and import functionality.
- Updated meshio's fork dependencies in:
  - `.github/workflows/tests.yaml`
  - `docs/requirements.txt`
  - `pyproject.toml` [dev]
- Added MeshIO import functions in FEM API documentation.
- Improved convergence criteria in `_Solver_Solve_NewtonRaphson`.
- Updated mesh used in `test_PhaseField` function.
- Moved `ModelType.Is_Non_Linear` to `simu._Solver_problemType_is_non_linear`.

## 1.4.6 (July 2, 2025):

- Updated links in `docs/index.rst` and `README.md`.
- Renamed `weightedJacobian_e_pg` to `wJ_e_pg` in scripts.
- Updated `Solvers.py` dependencies.
- Reordered tensor ordering in `Paraview.py`.
- Fixed issue [#17](https://github.com/matnoel/EasyFEA/issues/17): Fixed Newton-Raphson
  algorithm and added a new hyperelastic example.
- Fixed issue [#18](https://github.com/matnoel/EasyFEA/issues/18): Updated `MeshIO.py`
  to import `EnSight` meshes.

## 1.4.5 (June 25, 2025):

- Fixed issue [#16](https://github.com/matnoel/EasyFEA/issues/16): Enabled Paraview
  functionality without a simulation object.
- Updated documentation links to reference external research projects.

## 1.4.4 (June 21, 2025):

- Fixed issue [#15](https://github.com/matnoel/EasyFEA/issues/15): You can now create
  meshes simply by using geometric objects.
- Enhanced docstrings, documentation and examples.

## 1.4.3 (June 16, 2025):

- Added an interface to Vizir (see issue
  [#9](https://github.com/matnoel/EasyFEA/issues/9)).
- Applied `black` code formatting across the codebase (see issue #10).
- Integrated continuous integration using GitHub Actions (see issues
  [#11](https://github.com/matnoel/EasyFEA/issues/11),
  [#13](https://github.com/matnoel/EasyFEA/issues/13), and
  [#14](https://github.com/matnoel/EasyFEA/issues/14)).
- Added comprehensive documentation (see issue
  [#5](https://github.com/matnoel/EasyFEA/issues/5)).
- Fixed tkinter issue in CI for py3.12 on windows. (see:
  https://github.com/matnoel/EasyFEA/actions/runs/15673958144/job/44150031408)

## 1.4.2 (June 7, 2025):

- Direct dependency on meshio@ git+https://github.com/matnoel/meshio.git cannot be
  included in PyPI.

## 1.4.1 (June 7, 2025):

- Updated project dependency to https://github.com/matnoel/meshio.git
- Fixed issue [#9](https://github.com/matnoel/EasyFEA/issues/9): add vizir output format
- Fixed issue [#10](https://github.com/matnoel/EasyFEA/issues/10): format the code with
  black
- Fixed bug in gauss quadrature for prisms
- Fixed issue [#11](https://github.com/matnoel/EasyFEA/issues/11): add continuous
  integration with github-actions
- Fixed issue [#14](https://github.com/matnoel/EasyFEA/issues/14): test types with mypy.
- Added new badges in the readme file.

## 1.4.0 (April 24, 2025):

- Fixed issues [#6](https://github.com/matnoel/EasyFEA/issues/6) and
  [#7](https://github.com/matnoel/EasyFEA/issues/7).
- Organized the `tests/` directory.
- Updated hyperbolic solvers (`hht`, `newmark`, `midpoint`).
- Created a linear algebra module for the `Trace`, `Det`, `Inv`, `TensorProd`,
  `Transpose`, and `Norm` functions.
- Updated the `MeshIO` interface. Removed unnecessary node reordering, which is now
  handled by the https://github.com/matnoel/meshio fork.
- Replaced `simu.Get_directions()` with `simu.Get_unknowns()`.
- Clarified the `groupElem.Get_F_e_pg()` function.
- Created `simu` functions to access Neumann boundary condition values.

## 1.3.4 (March 28, 2025):

- Moved `Display._Init_obj()` to `_simu._Init_obj()`.
- Updated the `Display.Plot_Result()` and `PyVista.Plot()` functions.
- Updated the `Modal1.py` and `Modal2.py` examples.
- Clarified the `_GroupElem.Get_F_e_pg()` and `_GroupElem.Get_invF_e_pg()` functions.

## 1.3.3 (March 22, 2025):

- Created the MeshIO interface.
- Updated the Geoms module.
- Created the params check functions.

## 1.3.2 (March 16, 2025):

- Updated pyproject.toml (name = "easyfea") to comply with PyPI distribution format
  specifications.
- Enhanced Gmsh_Interface to support linked surface creation by adding pointTags to the
  addSurfaceFilling function in Gmsh.

## 1.3.1 (February 28, 2025):

- Updated Folder functions (New_File -> Join(mkdir=True), Get_Path() -> Dir())
- Removed colors in Display.Plot_Tags()
- Updated the method for setting up a tag in a mesh (\_Set_Nodes_Tag and
  \_Set_Elements_Tag).
- Removed the old trick to generate the mesh with gmsh recombine
- Updated Gmsh_Interface tests (test_mesh_isOrganised).
- Enhanced examples.

## 1.3.0 (February 24, 2025):

- Implemented new element types: QUAD9, SEG5, TRI15, HEXA27, PRISM18.
- Enhanced Gmsh_Interface for QUAD and HEXA elements.
- Standardized shape functions.
- Updated Paraview_Interface and PyVista_Interface.
- Updated Gauss points quadrature.
- Migrated from unittest to pytest.
- Enhanced examples.

## 1.2.7 (February 7, 2025):

- Enhanced Gmsh_Interface.
- Finite element shape functions were renamed to improve code readability.
- NEW YEAR.

## 1.2.6 (November 7, 2024):

- Enhanced the Digital Image Correlation (DIC) analysis module.
- Enhanced examples.
- Updated docstrings.
- Updated Display functions.

## 1.2.5 (September 27, 2024):

- Updated phase field solver.

## 1.2.4 (September 22, 2024):

- Updated docstrings.
- Updated Display functions.
- Updated PyVista_Interface functions.
- Added \_Elas.Get_sqrt_C_S() function.
- Updated He split for heterogeneous material properties.
- Added Save_pickle() and Load_pickle() functions.
- Updated Gmsh_Interface for cracks.
- Updated Folder functions.

## 1.2.3 (September 11, 2024):

- Ensures compatibility with python 3.9 and 3.10.

## 1.2.2 (September 10, 2024):

- Updated docstrings.
- Updated simulations/\_phasefield.py solver.
- Updated Bc Config.
- Updated tests.
- Updated \_Additional_Points().
- Updated Mesh_Beams().

## 1.2.1 (August 17, 2024):

- Updated docstrings.

## 1.2.0 (August 14, 2024):

- Added the resetAll option in Set_Iter() to simplify the update process after iteration
  activation.
- Enhanced clarity in phase field functions, including both simulation and material
  aspects.
- Improved display options for geometric objects.
- Improved display functions.
- Provided clearer functionality in mesh and group element.
- Updated the interface with Gmsh.
- Improved phasefield examples.
- Enhanced the Digital Image Correlation (DIC) analysis module.

## 1.1.0 (June 29, 2024):

- Updated gmsh interface functions.
- Added controls when calling certain functions.
- Updated geometric objects to modify parameters after creation.
- Added a banner to the project.
- Added CT.py damage simulation.

## 1.0.3 (May 16, 2024):

- Minor adjustments to README.md

## 1.0.2 (May 14, 2024):

- Minor adjustments to object printing.
- Reorganization of save functions in the simulation recording and loading process.
- Modification of the PETSc interface for the new version.
- Implemented minor refinements in Solvers.py to ensure correct canonical values of
  matrix A in Ax=b equations, thus avoiding potential bugs when using PETSc or
  pypardiso.
- Renamed functions in fem/\_gauss.py to improve clarity and consistency.
- Updated function names in Display.py to improve readability.
- Updated copyright information to reflect the latest changes.
- Added a contribution guide to facilitate community participation and collaboration.
- Creation of a citation file.

## 1.0.1 (April 13, 2024):

- Update library dependencies.

## 1.0.0 (April 13, 2024):

- First version.
