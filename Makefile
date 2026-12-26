# HYBRID-CTRL harness targets
PYTHON ?= python
PYTEST ?= $(PYTHON) -m pytest
RESULTS ?= results

.PHONY: help install install-dev test smoke smoke-shade smoke-bash smoke-selective eval clean

help:
	@echo "make install        - install core package (numpy, pyyaml)"
	@echo "make install-dev    - install with dev extras (pytest)"
	@echo "make test           - run harness unit + smoke tests"
	@echo "make smoke          - CPU smoke test on all three environments"
	@echo "make eval           - full synthetic-pipeline runs on all three environments"

install:
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTEST) -q tests/test_harness.py

smoke-shade:
	$(PYTHON) scripts/run_eval.py --config configs/shade_arena.yaml --smoke-test --output-dir $(RESULTS)/smoke/shade_arena

smoke-bash:
	$(PYTHON) scripts/run_eval.py --config configs/bash_arena.yaml --smoke-test --output-dir $(RESULTS)/smoke/bash_arena

smoke-selective:
	$(PYTHON) scripts/run_eval.py --config configs/selective_sabotage_long_horizon.yaml --smoke-test --output-dir $(RESULTS)/smoke/selective_sabotage_long_horizon

smoke: smoke-shade smoke-bash smoke-selective

eval:
	$(PYTHON) scripts/run_eval.py --config configs/shade_arena.yaml --output-dir $(RESULTS)/shade_arena
	$(PYTHON) scripts/run_eval.py --config configs/bash_arena.yaml --output-dir $(RESULTS)/bash_arena
	$(PYTHON) scripts/run_eval.py --config configs/selective_sabotage_long_horizon.yaml --output-dir $(RESULTS)/selective_sabotage_long_horizon

clean:
	rm -rf $(RESULTS) .pytest_cache **/__pycache__ src/*.egg-info
