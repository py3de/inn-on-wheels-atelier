.PHONY: install data data-mlflow test notebook step2 step3 step4 step5 app docker all

install:
	pip install -e ".[dev,notebook]"
	python -m spacy download en_core_web_md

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

step4:
	PYTHONPATH=src python -m atelier.step4
	cd notebooks && jupyter nbconvert --to notebook --execute --inplace 04_client_taste.ipynb

step5:
	PYTHONPATH=src python -m atelier.copilot.evaluate
	cd notebooks && jupyter nbconvert --to notebook --execute --inplace 05_advisor_copilot.ipynb

app:
	streamlit run app/advisor_app.py

docker:
	docker build -t inn-on-wheels-copilot .
	docker run --rm -p 8501:8501 inn-on-wheels-copilot

all: data test notebook step2 step3 step4 step5
