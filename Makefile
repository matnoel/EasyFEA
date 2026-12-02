MD = $(shell git ls-files '*.md')

.PHONY: format lint test-mpi

format:
	ruff check --fix .
	ruff format .
	mdformat $(MD)

lint:
	ruff format --check .
	ruff check .
	lint-imports
	mdformat --check $(MD)

MPI_TESTS = $(shell grep -rlF "mark.mpi" tests --include="*_test.py" | sort)

test-mpi:
	mpirun -n 2 pytest -m mpi -n0 -p no:cacheprovider $(MPI_TESTS)
	mpirun -n 4 pytest -m mpi -n0 -p no:cacheprovider tests/Simulations/simu_test.py -k "ghost_rows or mesh_file or serially or after_Gather or after_a_restart"
