SHELL := /bin/sh

UV ?= uv
PYTHON ?= .venv/bin/python
SERVER ?= ./start.sh
HOST ?= 127.0.0.1
PORT ?= 8000
MCP_URL ?= http://$(HOST):$(PORT)/mcp
PROJECT ?= mini_project
PROJECT_DIR := projects/$(PROJECT)
PROJECT_MODEL ?= $(PROJECT_DIR)/mini_arm.xml
PROJECT_RUNNER ?= $(PROJECT_DIR)/run_demo.py

.DEFAULT_GOAL := help

.PHONY: help install lock stdio-config \
	server server-http server-headless project-server project-demo http-client

help:
	@printf '%s\n' \
		'Available targets:' \
		'  make install       Install the project' \
		'  make server        Start the MCP server over stdio' \
		'  make stdio-config  Print the client configuration that launches this checkout over stdio' \
		'  make server-http   Start HTTP server with the pendulum viewer' \
		'  make server-headless Start HTTP MCP for external projects (no viewer/preloaded model)' \
		'  make project-server Start HTTP server for PROJECT (default: mini_project)' \
		'  make project-demo  Run PROJECT client (default: mini_project)' \
		'  make project-server PROJECT=my_project PROJECT_MODEL=projects/my_project/model.xml' \
		'  make project-demo PROJECT=my_project PROJECT_RUNNER=projects/my_project/run.py' \
		'  make http-client   Check the running HTTP MCP server'

install:
	$(UV) sync

lock:
	$(UV) lock

server:
	@$(SERVER)

stdio-config:
	@printf '{\n  "mcpServers": {\n    "mujoco": {\n      "command": "%s",\n      "args": ["--viewer", "--sample", "pendulum"]\n    }\n  }\n}\n' "$$(pwd | sed 's/[\\"]/\\&/g')/start.sh"

server-http:
	$(SERVER) --transport streamable-http --host $(HOST) --port $(PORT) --viewer --sample pendulum

server-headless:
	$(PYTHON) -m mujoco_mcp.server --transport streamable-http --host $(HOST) --port $(PORT)

project-server:
	$(SERVER) --transport streamable-http --host $(HOST) --port $(PORT) --viewer --model $(PROJECT_MODEL)

project-demo:
	$(PYTHON) $(PROJECT_RUNNER) --url $(MCP_URL)

http-client:
	$(PYTHON) projects/http_client.py --url $(MCP_URL)
