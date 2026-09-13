"""Verify the same generic MCP contract over an isolated, owned HTTP server."""

import asyncio
import json
import socket
import sys

import anyio
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


async def test_headless_http_force_guard_and_snapshot(tmp_path):
    # Never touch the user's existing server on port 8000.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with (tmp_path / "server.log").open("w+") as log:
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "mujoco_mcp.server", "--transport", "streamable-http",
            "--port", str(port), stdout=log, stderr=log,
        )
        try:
            with anyio.fail_after(15):
                while True:
                    assert process.returncode is None, "HTTP server exited during startup"
                    try:
                        _, writer = await asyncio.open_connection("127.0.0.1", port)
                    except OSError:
                        await asyncio.sleep(.025)
                    else:
                        writer.close()
                        await writer.wait_closed()
                        break
                async with streamable_http_client(f"http://127.0.0.1:{port}/mcp") as (read, write, _):
                    async with ClientSession(read, write) as client:
                        await client.initialize()

                        async def call(name, **kwargs):
                            result = await client.call_tool(name, kwargs)
                            assert not result.isError, result.content
                            return json.loads(result.content[0].text)

                        assert (await call("mujoco_list_sessions"))["count"] == 0
                        sid = (await call("mujoco_load_model", sample="box_drop"))["session_id"]
                        await call("mujoco_configure_experiment", session_id=sid, config={"seed": 42})
                        saved = await call("mujoco_get_snapshot", session_id=sid)
                        trial = await call("mujoco_step_guarded", session_id=sid, body_name="box",
                                           force_limit=20, nsteps=1000, record_every=25)
                        assert trial["guard_triggered"] and not trial["viewer_open"]
                        rejected = await client.call_tool("mujoco_step", {"session_id": sid})
                        assert rejected.isError and "latched" in rejected.content[0].text
                        await call("mujoco_restore_snapshot", session_id=sid, snapshot=saved)
                        replay = await call("mujoco_step_guarded", session_id=sid, body_name="box",
                                            force_limit=20, nsteps=1000, record_every=25)
                        assert replay["trace_hash"] == trial["trace_hash"]
                        await call("mujoco_close_session", session_id=sid)
        finally:
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), timeout=5)
                except TimeoutError:
                    process.kill()
                    await process.wait()
