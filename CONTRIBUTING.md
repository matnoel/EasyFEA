Contributors are welcome! **easyfea** is an emerging project and your ideas are
invaluable. Please keep our exchanges respectful and kind.

# Set up

1. Fork https://github.com/matnoel/easyfea on GitHub, then clone your fork.

2. Install [pixi](https://pixi.sh) and open the development environment:

   ```bash
   cd easyfea
   pixi shell
   ```

   The first time, this installs easyfea in editable mode with every tool needed to
   test, format and lint. Leave the shell with `exit`.

   In your IDE, select `.pixi/envs/default/bin/python` as the interpreter.

# Contribute

Inside `pixi shell`:

```bash
git checkout -b my_new_feature
# ... edit, then test
pytest
pixi run format              # the Lint check fails on unformatted code
git add ... && git commit -m "Update ..."
git push -u origin my_new_feature
```

Then open a pull request at https://github.com/YOURNAME/easyfea.

# Update your copy of the main base of your patch

1. To update the **main** of your fork to the same state as the **main** of the
   **easyfea** repository:

   - inform your local git repository once of the existence of the remote repository:
     `git remote add upstream https://github.com/matnoel/easyfea`
   - make sure you're on the right branch: `git checkout main`
   - **rebase** your current branch on top of the matnoel/easyfea **main**:
     `git pull --rebase upstream main`

2. To update a branch with patches onto the updated **main** branch:

   - `git checkout my_new_feature`
   - `git rebase main`, this may generate rebase/merge-conflicts you should resolve now.
     If you get lost, you can always use `git rebase --abort` to abort the rebase
     attempt.
   - after a rebase of a branch with commits which was already pushed to a remote, you
     have to force-push: `git push --force`

# Running tests

Inside `pixi shell`:

```bash
pytest                       # whole suite, in parallel
pytest -n0 tests/fem/...     # one file, serially (e.g. under a debugger)
pytest --cov                 # with branch coverage; fails below `fail_under` (pyproject.toml)
pixi run test-mpi            # the `@pytest.mark.mpi` tests, on 3 ranks (Linux, macOS)
pixi run lint                # the checks of the Lint job
```

Plain `pytest` skips the MPI tests: `pixi run test-mpi` runs them. The environment
brings PETSc prebuilt with MPI, except on Windows.

# Writing tests

## What gets a test

Every name a user can reach: what a package `__init__` imports, what a public submodule
it imports defines (e.g. `io.gmsh.load_mesh`), and all their methods and properties,
`_single` ones included.

Everything else (`__private` names, helpers no package exports) is internal. It gets no
test of its own: it is tested through the names that use it.

## Rules

1. **One test file per source file, one prefix per name.** The test file mirrors the
   module that defines the name, and each test starts with the name it tests:

   ```python
   # src/easyfea/fem/_group_elem.py  ->  tests/fem/group_elem_test.py
   def test_group_elem__get_mapping_inverts_a_distorted_element(): ...
   ```

   Use `test_<name>_<behaviour>`, or `test_<class>_<member>_<behaviour>` for a method or
   a property, all in snake_case (`GroupElem` reads `group_elem`); drop the class's
   leading `_`, keep the member's. A method several classes inherit is tested once, in
   its defining module's file, looping over the subclasses that override it. Shared
   meshes go in `tests/conftest.py` (fixtures) or `tests/_builders.py` (functions); one
   package's own stay in it.

2. **Loop with `subtests` over `parametrize`.** When the same check applies to several
   cases, write one test that loops over them. Each case still passes or fails on its
   own, so one failure never hides the others:

   ```python
   def test_mesh_area_is_positive(subtests):
       for elem_type in ElemType.get_list_elem_type(2):
           with subtests.test(elem_type=elem_type):
               ...
   ```

   Reach for `parametrize` only when each case needs its own expensive setup.

   Looping over every element type costs time, so do it only where the result really
   depends on the element type:

   - `tests/fem`, when the value comes from element-specific code;
   - `tests/io` and `tests/viz`;
   - the boundary-condition methods of the simulations;
   - `Beam`.

   Anywhere else, one element type is enough.

3. **Test through the public API.** A test sees easyfea the way a user does: it builds
   its objects and checks its results with the names listed above, never with internal
   ones. Assert on `simu.assemble()` or `mesh.area`, not on a `__private` attribute;
   import from `easyfea.fem`, not from `easyfea.fem._mesh`. Then refactoring the
   internals never breaks a test. If a check seems to need an internal name, either that
   name deserves to be public, or another public result can be checked instead.

4. **Check exact values, without solving.** Compare to a result known in closed form (a
   bar in tension, a linear heat slab), or to the assembled system (`Assembly`). When a
   test needs a solution, set it with `_set_dofs_values` rather than calling `Solve`.
   Solve only when the solve itself is under test (`Solve`, `SolverType`,
   `Solver_Set_*`, `DIC.solve`, …), on at most 4 elements, or for a `Beam` closed form.
   Full simulations are covered by the examples, which the documentation build runs.

5. **Plots only in `tests/viz/`.**
