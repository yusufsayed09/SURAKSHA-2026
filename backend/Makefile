.PHONY: data features train evaluate export test

PYTHON ?= .venv/Scripts/python.exe

data:
	$(PYTHON) -m ml.ingest.run_ingest

features:
	$(PYTHON) -m ml.datasets.clean_events
	$(PYTHON) -m ml.datasets.build_landslide_susceptibility
	$(PYTHON) -m ml.datasets.build_landslide_nowcast
	$(PYTHON) -m ml.datasets.build_flood_nowcast

train:
	$(PYTHON) -m ml.models.train --trials 50

evaluate:
	$(PYTHON) -m ml.models.evaluate
	$(PYTHON) -m ml.models.explain

export:
	$(PYTHON) -m ml.models.evaluate --export

test:
	$(PYTHON) -m pytest ml/tests tests/test_ml.py -v
