.PHONY: install install-dev lint format typecheck test docker-build docker-run

PYTHON ?= python
IMAGE ?= diploma-mvp:cpu
ARGS ?= --help

install:
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

typecheck:
	mypy

test:
	QT_QPA_PLATFORM=offscreen $(PYTHON) -m pytest -q --cov=core --cov-report=term-missing

docker-build:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm $(IMAGE) $(ARGS)
