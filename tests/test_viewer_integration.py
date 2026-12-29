"""Opt-in GUI check: MUJOCO_MCP_TEST_VIEWER=1 uv run pytest tests/test_viewer_integration.py."""

import asyncio
import json
import os
from pathlib import Path
from tempfile import gettempdir

import anyio
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

pytestmark = pytest.mark.skipif(
    os.environ.get("MUJOCO_MCP_TEST_VIEWER") != "1",
    reason="Requires a logged-in desktop; set MUJOCO_MCP_TEST_VIEWER=1 to open real windows",
)


async def test_native_viewer_over_stdio():
    launcher = Path(__file__).resolve().parents[1] / "start.sh"
    params = StdioServerParameters(
        command=str(launcher), args=["--viewer", "--sample", "pendulum"], cwd=gettempdir(),
        env=dict(os.environ),
    )
    with anyio.fail_after(30):
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as client:
                await client.initialize()

                async def call(name, **arguments):
                    result = await client.call_tool(name, arguments)
                    assert not result.isError, result.content
                    return json.loads(result.content[0].text)

                sessions = await call("mujoco_list_sessions")
                assert sessions["sessions"][0]["viewer_open"]
                await call("mujoco_set_running", session_id="main", running=True, ctrl=[0.5])
                await asyncio.sleep(0.3)
                paused = await call("mujoco_set_running", session_id="main", running=False)
                assert paused["time"] > 0
                assert paused["runtime_error"] is None
                await asyncio.sleep(0.1)
                readback = await call("mujoco_get_state", session_id="main")
                assert readback["qpos"] == paused["qpos"]
                assert readback["time"] == paused["time"]
                await call("mujoco_close_viewer", session_id="main")
                await call("mujoco_open_viewer", session_id="main")
                await call("mujoco_reset", session_id="main")
                final = await call("mujoco_step", session_id="main", nsteps=100, ctrl=[0.5])
                assert final["time"] == 0.2 and final["viewer_open"]
                await call("mujoco_close_session", session_id="main")
