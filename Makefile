MAIN_PROGRAM := main.py

FLAKE8_FLAGS += --color always
FLAKE8_FLAGS += --exclude .mypy_cache,.pytest_cache,.ruff_cache,.venv
MYPY_FLAGS += --color-output
MYPY_FLAGS += --warn-return-any
MYPY_FLAGS += --warn-unused-ignores
MYPY_FLAGS += --ignore-missing-imports
MYPY_FLAGS += --disallow-untyped-defs
MYPY_FLAGS += --check-untyped-defs
RUFF_FORMAT_CHECK_FLAGS += --color always
RUFF_CHECK_FLAGS += --color always
TY_CHECK_FLAGS += --color always

RM := rm -rf

all: install run

install:
	uv install

run:
	uv run $(MAIN_PROGRAM)

debug:
	uv run python -m pdb $(MAIN_PROGRAM)

test:
	uv run pytest

clean:
	uvx ruff clean
	$(RM) .mypy_cache/
	$(RM) .pytest_cache/
	$(RM) .ruff_cache/
	$(RM) .venv/


	find . -type d -name "__pycache__" -exec $(RM) {} +

LINT_TARGET ?= src

lint:
	uv run flake8 $(FLAKE8_FLAGS) $(LINT_TARGET)
	uv run mypy $(MYPY_FLAGS) $(LINT_TARGET)

lint-strict:
	uvx flake8 $(FLAKE8_FLAGS) .
	uvx mypy $(MYPY_FLAGS) --strict .
	uvx ruff format --check $(RUFF_FORMAT_CHECK_FLAGS)
	uvx ruff check $(RUFF_CHECK_FLAGS)
	uvx tmake lint LINT_TARGET="src/chunkers src/corpus.py"y check $(TY_CHECK_FLAGS)

format:
	uvx ruff check --fix --select=I001
	uvx ruff format

build:
	uvx --from build pyproject-build --outdir ./

.PHONY: all install run debug test clean lint lint-strict format build
