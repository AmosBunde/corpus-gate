# CorpusGate make targets. The contract for this file is README section 8.
#
# Targets whose stage has not landed yet exit nonzero with the milestone
# that delivers them, so a chained invocation fails loudly instead of
# pretending success.

PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip
RUFF ?= .venv/bin/ruff
PYTEST ?= .venv/bin/pytest
UVICORN ?= .venv/bin/uvicorn
MODEL_BACKEND ?= local
VARIANT ?= echo
PORT ?= 8000
RUN ?= latest
EMBEDDER ?= local
UI_PORT ?= 3000

define not_yet
	@echo "make $(1) lands in milestone $(2); nothing ran." >&2; exit 2
endef

.PHONY: venv install lint format test \
        eval-set ingest retrieval-bench eval-base rag eval agent finetune gate smoke \
        judge agreement scoreboard fetch-corpus serve ui

venv:
	python3 -m venv .venv

install:
	$(PIP) install -e ".[dev,serve]"

lint:
	$(RUFF) check .

format:
	$(RUFF) format .
	$(RUFF) check --fix .

test:
	$(PYTEST)

# ---- Eval gate (milestone M1) -------------------------------------------

eval-set:
	$(PYTHON) -m corpusgate.evals.schema --complete

eval:
	$(PYTHON) -m corpusgate.evals.runner --variant $(VARIANT)
	$(PYTHON) -m corpusgate.evals.judge score --run latest $(if $(JUDGE_BACKEND),--backend $(JUDGE_BACKEND),)

smoke:
	$(PYTHON) -m corpusgate.evals.smoke

eval-base:
	$(call not_yet,eval-base,M2)

gate:
	$(PYTHON) -m corpusgate.evals.gate --candidate $(CANDIDATE) $(if $(PROMOTE),--promote,)

judge:
	$(PYTHON) -m corpusgate.evals.judge score --run $(RUN) $(if $(JUDGE_BACKEND),--backend $(JUDGE_BACKEND),)

agreement:
	$(PYTHON) -m corpusgate.evals.judge agreement --run $(RUN)

scoreboard:
	$(PYTHON) -m corpusgate.evals.scoreboard

# ---- Ingestion and variants (milestones M2 to M4) -----------------------

fetch-model:
	mkdir -p models
	curl -L -o models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
	curl -L -o models/qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf"
	echo "dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db  models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf" | sha256sum -c -
	echo "539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a  models/qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf" | sha256sum -c -

fetch-corpus:
	$(PYTHON) -m corpusgate.ingest.fetch --manifest corpus/manifest.json --dest corpus/raw

ingest:
	$(PYTHON) -m corpusgate.ingest.parse
	$(PYTHON) -m corpusgate.ingest.chunk
	$(PYTHON) -m corpusgate.retrieval.index --embedder $(EMBEDDER)

retrieval-bench:
	$(PYTHON) -m corpusgate.evals.retrieval_bench $(if $(MODES),--modes $(MODES),)

rag:
	$(call not_yet,rag,M2)

agent:
	$(call not_yet,agent,M3)

finetune:
	$(PYTHON) -m corpusgate.finetune.train $(if $(DRY_RUN),--dry-run,)

# ---- Serving (stubbed in M0 by issue #8, completed in M5) ---------------

serve:
	MODEL_BACKEND=$(MODEL_BACKEND) $(UVICORN) corpusgate.serve.app:app --host 0.0.0.0 --port $(PORT)

ui:
	cd ui && npm install && npm run dev -- --host --port $(UI_PORT)
