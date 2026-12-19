.PHONY: install dev test lint format typecheck smoke build clean

install:
	pip install -e .

dev:
	pip install -e ".[dev,eval]"

test:
	pytest -q

lint:
	ruff check .

format:
	ruff format .

typecheck:
	mypy src/jepa_lite

smoke:
	jepa-lite smoke --device cpu

build:
	python -m build

clean:
	rm -rf build dist src/*.egg-info .pytest_cache .mypy_cache .ruff_cache
