PYTHON ?= python
DATA ?=
DATA_V1 ?=
WEIGHTS ?= ens2_weights.tar
WORKERS ?= 8
ARGS = $(if $(DATA),--data $(DATA)) $(if $(DATA_V1),--data-v1 $(DATA_V1)) --workers $(WORKERS)

check:
	ruff check src scripts tests
	bandit -q -r src scripts
	pytest

audit:
	pip-audit -r requirements.txt

# full path: features, every net, LightGBM models, decoders, zip, comparison with ens2.zip
reproduce:
	PYTHON=$(PYTHON) sh scripts/reproduce.sh $(ARGS)

# weights path: the shipped nets (WEIGHTS) instead of training them; everything else as above
reproduce-weights:
	PYTHON=$(PYTHON) sh scripts/reproduce.sh $(ARGS) --weights $(WEIGHTS)

# inference path: only the nets of WEIGHTS; their predictions are recomputed, no net is trained
reproduce-inference:
	PYTHON=$(PYTHON) sh scripts/reproduce.sh $(ARGS) --weights $(WEIGHTS) --nets-only

.PHONY: check audit reproduce reproduce-weights reproduce-inference
