.PHONY: install data data-mlflow test notebook step2 step3 all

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

step2:
	PYTHONPATH=src python -m atelier.step2
	cd notebooks && jupyter nbconvert --to notebook --execute --inplace 02_spend_models.ipynb

step3:
	PYTHONPATH=src python -m atelier.step3
	cd notebooks && jupyter nbconvert --to notebook --execute --inplace 03_causal_uplift.ipynb

all: data test notebook step2 step3
