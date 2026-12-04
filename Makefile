# Campus Video Analytics Platform — Task Runner (`make <target>`)
# Works from any terminal without manually activating `.venv`.

.DEFAULT_GOAL := help

ifeq ($(OS),Windows_NT)
  VENV_BIN := .venv/Scripts
  SYS_PY   := python
else
  VENV_BIN := .venv/bin
  SYS_PY   := python3
endif

PYTHON  := $(VENV_BIN)/python
FLASK   := $(VENV_BIN)/flask
ALEMBIC := $(VENV_BIN)/alembic
PYTEST  := $(VENV_BIN)/pytest
CVA     := $(VENV_BIN)/cva

HOST ?= 127.0.0.1
PORT ?= 5050

.PHONY: help install install-ml start prod dev routes health db-create migrate db-status seed db-setup encrypt configure-env test check clean

help: ## Show available make commands
	@awk 'BEGIN {FS = ":.*## "; printf "\nUsage: make <target> [HOST=127.0.0.1] [PORT=5050]\n\nTargets:\n"} /^[a-zA-Z0-9_-]+:.*## / {printf "  %-14s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## Create .venv and install locked base dependencies + editable package
	@if command -v uv >/dev/null 2>&1; then \
		uv venv --python 3.13 .venv; \
		uv pip install --python $(PYTHON) -r requirements.lock; \
		uv pip install --python $(PYTHON) -e .; \
	else \
		$(SYS_PY) -m venv .venv; \
		$(PYTHON) -m pip install --upgrade pip; \
		$(PYTHON) -m pip install -r requirements.lock; \
		$(PYTHON) -m pip install -e .; \
	fi
	rm -rf src/*.egg-info

install-ml: ## Install optional GPU/ML training & evaluation extras ([ml,cvat])
	@if command -v uv >/dev/null 2>&1; then \
		uv pip install --python $(PYTHON) -e ".[ml,cvat]"; \
	else \
		$(PYTHON) -m pip install -e ".[ml,cvat]"; \
	fi
	rm -rf src/*.egg-info

start: migrate ## Apply pending migrations and start the Flask web dashboard (default: http://127.0.0.1:5050)
	$(FLASK) --app video_analytics.dashboard.app run --host $(HOST) --port $(PORT)

prod: migrate ## Apply pending migrations and start production WSGI server via Waitress (CVA_ENV=production)
	$(PYTHON) -m video_analytics.dashboard.wsgi --host $(HOST) --port $(PORT)

dev: migrate ## Apply pending migrations and start the Flask web dashboard with auto-reload
	$(FLASK) --app video_analytics.dashboard.app run --host $(HOST) --port $(PORT) --reload

routes: ## List all registered Flask domain blueprint routes
	$(FLASK) --app video_analytics.dashboard.app routes

health: ## Print workstation hardware, DB dialect, CVAT, and disk health JSON
	$(PYTHON) -m video_analytics.cli health

db-create: ## Create the target PostgreSQL database if it does not exist yet
	$(PYTHON) -c "from video_analytics.storage.session import ensure_database_exists; print('created:', ensure_database_exists())"

migrate: ## Apply all Alembic database migrations (upgrade head)
	$(ALEMBIC) upgrade head

db-status: ## Show current Alembic migration revision
	$(ALEMBIC) current

seed: ## Seed default RBAC roles, object classes, camera, models, and counting lines
	$(PYTHON) -m video_analytics.cli seed

db-setup: db-create migrate seed ## Create DB, run migrations, and seed defaults in one step

encrypt: ## Encrypt a password into an ENC(v1$...) token for .env
	$(PYTHON) -m video_analytics.cli encrypt-secret

configure-env: ## Interactive zero-leak .env configurator (mode 0600)
	$(PYTHON) -m video_analytics.cli configure-env

test: ## Run the full pytest test suite
	$(PYTEST) -v

check: ## Compile-check Python sources and run pytest
	$(PYTHON) -m compileall -q src scripts
	$(PYTEST) -q

clean: ## Remove local Python/pytest cache directories
	rm -rf .pytest_cache src/*.egg-info
	find src scripts tests -type d -name "__pycache__" -exec rm -rf {} +
