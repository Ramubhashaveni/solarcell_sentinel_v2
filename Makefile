# Prefer a local .venv, then the shared v1 environment used by this workspace, then python3.
VENV_PY := $(firstword $(wildcard .venv/bin/python ../_extract/solarcell_sentinel/.venv/bin/python))
PYTHON ?= $(if $(VENV_PY),$(VENV_PY),python3)

.PHONY: pipeline smoke app report test clean

pipeline:            ## full run: models, validation, figures, bundle
	$(PYTHON) run_pipeline.py

smoke:               ## fast 4k-row run without heavy models or figures
	$(PYTHON) run_pipeline.py --sample 4000 --no-heavy --no-figures

app:
	$(PYTHON) -m streamlit run app.py

report:
	$(PYTHON) build_report.py

test:
	$(PYTHON) -m pytest

clean:
	rm -rf .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
