# The way into a fresh checkout, before its Python environment exists. Everything else is `uv run lms`.
.DEFAULT_GOAL := doctor

# OFFLINE=1 keeps every layer off the network: uv reads this variable, and so do our scripts and Blender.
ifeq ($(OFFLINE),1)
export UV_OFFLINE := 1
endif

# Never `uv run` here: it would create the environment that doctor is asked about.
CANDIDATES := $(or $(UV_PROJECT_ENVIRONMENT),.venv)/bin/python python3.15 python3.14 python3.13 python3.12 python3.11 python3
.PHONY: doctor prepare
doctor:  # looks, and changes nothing
	@for python in $(CANDIDATES); do \
	  if "$$python" -c 'import tomllib' >/dev/null 2>&1; then exec "$$python" -B -m lms.preparation.doctor; fi; \
	done; \
	echo "No Python 3.11 or newer was found, so only this much is known:"; \
	for tool in uv c++ curl; do command -v $$tool >/dev/null && echo "  ok        $$tool" || echo "  missing   $$tool"; done; \
	command -v uv >/dev/null && echo "  -> make prepare" || echo "  -> install uv: https://docs.astral.sh/uv/, then make prepare"; \
	exit 1

prepare:
	@command -v uv >/dev/null || { echo "uv is missing; install it: https://docs.astral.sh/uv/"; exit 1; }
	uv sync --locked --inexact
	@uv run --no-sync lms prepare
