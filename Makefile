# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
# scandalous's front door. `make` runs what CI runs: the lockfile is current, ruff, every script compiles, every test.
# Nothing here touches a scanner: the tests are offline and use fakes.
#   make             lock-check + lint + compile + test
#   make test        the tests (TESTS='-k mesh' for a selection)
#   make lock        re-resolve uv.lock after changing pyproject.toml
#   make cad-regress every saved scan in the scans folder through to its CAD model again, against the saved baseline
#                    (local only: the scans are not in git; no API call). `make cad-baseline` saves a new baseline.
# The check environment is .venv-check, so it never disturbs the .venv that bin/scandalous runs from.
.DEFAULT_GOAL := all
.PHONY: all sync lock lock-check lint compile test cad-regress cad-baseline

export UV_PROJECT_ENVIRONMENT ?= .venv-check
export UV_PYTHON_DOWNLOADS ?= never
export QT_QPA_PLATFORM ?= offscreen
TESTS ?=

all: lock-check lint compile test

sync:
	uv sync --frozen

lock:
	uv lock

lock-check:
	uv lock --check

lint: sync
	uv run --frozen ruff check --quiet .

compile: sync
	uv run --frozen python -m compileall -q app scandalous plugins tools tests

test: sync
	uv run --frozen pytest -q -p no:cacheprovider $(TESTS)

cad-regress: sync
	uv run --frozen python tools/cad_regress.py

cad-baseline: sync
	uv run --frozen python tools/cad_regress.py --save
