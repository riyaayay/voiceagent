PYTHON ?= python
PYTHONPATH := src

.PHONY: run test bench serve

run:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/run_demo.py

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest

bench:
	BENCH_CALLS=100000 PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/bench.py

serve:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m uvicorn voiceaudit.api:app --host 0.0.0.0 --port 8000
