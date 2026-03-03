.PHONY: test lint integration_tests format

test:
	python -m pytest tests/unit_tests -v

integration_tests:
	python -m pytest tests/integration_tests -v -m integration

lint:
	ruff check langchain_marcopolo tests
	ruff format --check langchain_marcopolo tests
	mypy langchain_marcopolo --ignore-missing-imports

format:
	ruff check --fix langchain_marcopolo tests
	ruff format langchain_marcopolo tests
