PY ?= .venv/bin/python
BIN = .venv/bin

.PHONY: setup demo test test-report lint serve dashboard bench packs clean

setup:            ## create .venv and install with dev + quant extras
	python3 -m venv .venv && $(BIN)/pip install -U pip && $(BIN)/pip install -e ".[dev,quant,llm]"

demo:             ## full synthetic run (~1-2 min) -> reports/report.md
	$(BIN)/redline run

test:
	$(BIN)/pytest -q

test-report:      ## tests + coverage -> reports/tests.json (used by `redline tailor`)
	$(PY) scripts/test_report.py

lint:
	$(BIN)/ruff check src tests dashboard && $(BIN)/mypy

serve:
	$(BIN)/redline serve

dashboard:
	$(BIN)/streamlit run dashboard/app.py

bench:            ## needs `make serve` running in another terminal
	$(BIN)/redline bench-api

packs:            ## write all 48 role x level packs from the latest metrics into reports/packs
	$(BIN)/redline tailor --all reports/packs

clean:
	rm -rf data reports/*.json reports/*.md
