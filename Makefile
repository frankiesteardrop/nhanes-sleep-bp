PY ?= python

all: phase1 phase2 phase3 test

phase1:            ## download data, build tables, figures and reports/phase1.pdf
	$(PY) src/run_phase1.py

phase2:            ## probability and distributions -> reports/phase2.pdf
	$(PY) src/run_phase2.py

phase3:            ## sampling, estimation and inference (design-based) -> reports/phase3.pdf
	$(PY) src/run_phase3.py

test:              ## unit tests for weighted statistics and recodes
	$(PY) -m pytest -q tests

notebook:          ## re-execute the walkthrough notebook in place
	$(PY) notebooks/execute_notebook.py

.PHONY: all phase1 phase2 phase3 test notebook
