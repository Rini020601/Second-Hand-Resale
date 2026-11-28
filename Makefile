.PHONY: train api ui test all

PYTHON := .venv/bin/python

train:
	PYTHONPATH=src $(PYTHON) -m resale_engine.scripts.train --n-listings 10000

api:
	PYTHONPATH=src .venv/bin/uvicorn resale_engine.api.main:app --host 127.0.0.1 --port 8000 --reload

ui:
	PYTHONPATH=src .venv/bin/streamlit run app/dashboard.py --server.port 8501

test:
	PYTHONPATH=src .venv/bin/pytest -v
