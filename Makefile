.PHONY: install data data-mlflow test notebook all

install:
	pip install -e ".[dev,notebook]"

data:
	PYTHONPATH=src python -m atelier.sim.cli --config config/default.yaml

data-mlflow:
	PYTHONPATH=src python -m atelier.sim.cli --config config/default.yaml --mlflow

test:
	python -m pytest -q

notebook: data
	cd notebooks && jupyter nbconvert --to notebook --execute --inplace 01_sanity_checks.ipynb

all: data test notebook
