#!/bin/sh
# Use absolute paths so MCP clients can start this server from any directory.
set -eu
script=$0
while [ -L "$script" ]; do
    target=$(readlink "$script")
    case $target in
        /*) script=$target ;;
        *) script=$(dirname -- "$script")/$target ;;
    esac
done
project_dir=$(CDPATH= cd -P -- "$(dirname -- "$script")" && pwd)
if [ ! -x "$project_dir/.venv/bin/python" ]; then
    printf 'No Python environment in %s. Run there: uv sync\n' "$project_dir" >&2
    exit 1
fi
export PYTHONSAFEPATH=1
if [ "$(uname -s)" = Darwin ]; then
    exec "$project_dir/.venv/bin/mjpython" -m mujoco_mcp.server "$@"
else
    exec "$project_dir/.venv/bin/python" -m mujoco_mcp.server "$@"
fi
