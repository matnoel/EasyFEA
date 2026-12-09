MD = $(shell git ls-files '*.md')

.PHONY: format lint test-structure test-mpi

format:
	ruff check --fix .
	ruff format .
	mdformat $(MD)

lint:
	ruff format --check .
	ruff check .
	lint-imports
	mdformat --check $(MD)

test-structure:
	pytest -m structure -n0 -p no:cacheprovider

MPI_TESTS = $(shell grep -rlF "mark.mpi" tests --include="*_test.py" | sort)

test-mpi:
	mpirun -n 3 pytest -m mpi -n0 -p no:cacheprovider $(MPI_TESTS)
