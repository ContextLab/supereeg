init:
	pip install -e ".[dev]"

test:
	pytest

docs:
	python -m sphinx -b html docs docs/_build/html

.PHONY: init test docs
