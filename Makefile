PY ?= python

all: phase1 test

phase1:            ## download data, build tables, figures and reports/phase1.pdf
	$(PY) src/run_phase1.py

test:              ## unit tests for weighted statistics and recodes
	$(PY) -m pytest -q tests

notebook:          ## re-execute the walkthrough notebook in place
	$(PY) notebooks/execute_notebook.py

.PHONY: all phase1 test notebook
