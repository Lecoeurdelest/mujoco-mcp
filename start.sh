#!/bin/sh
# Use absolute paths so MCP clients can start this server from any directory.
set -eu
project_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ ! -x "$project_dir/.venv/bin/python" ]; then
    printf '%s\n' 'Missing environment. Run: uv sync --extra dev' >&2
    exit 1
fi
if [ "$(uname -s)" = Darwin ]; then
    exec "$project_dir/.venv/bin/mjpython" -m mujoco_mcp.server "$@"
else
    exec "$project_dir/.venv/bin/python" -m mujoco_mcp.server "$@"
fi
