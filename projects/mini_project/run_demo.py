"""Drive a two-link MuJoCo arm through MCP tool calls.

Start the server first, from the repository root:
  ./start.sh --transport streamable-http --viewer --model projects/mini_project/mini_arm.xml
Then run, also from the repository root:
  .venv/bin/python projects/mini_project/run_demo.py

The demo drives the session that shows this arm in the viewer window. On a
server without one it loads the arm into a session of its own and closes it at
the end; other sessions are never touched.
"""

import argparse
import asyncio
import json
import math
import sys
from pathlib import Path

import httpx
from mcp import ClientSession, McpError
from mcp.client.streamable_http import streamable_http_client

MODEL = Path(__file__).resolve().with_name("mini_arm.xml").resolve()
L1, L2 = 0.45, 0.35
CONNECT_SECONDS = 15


async def call(client: ClientSession, name: str, **arguments) -> dict:
    result = await client.call_tool(name, arguments)
    if result.isError:
        raise RuntimeError(result.content[0].text)
    return json.loads(result.content[0].text)


def inverse_kinematics(x: float, y: float) -> tuple[float, float]:
    c = (x * x + y * y - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    if not -1 <= c <= 1:
        raise ValueError(f"Target ({x}, {y}) is outside the arm workspace")
    elbow = math.acos(c)
    shoulder = math.atan2(y, x) - math.atan2(L2 * math.sin(elbow), L1 + L2 * math.cos(elbow))
    return shoulder, elbow


async def move_to(client: ClientSession, sid: str, target: tuple[float, float]) -> dict:
    goal = inverse_kinematics(*target)
    last = {}
    for _ in range(180):
        last = await call(
            client,
            "mujoco_step",
            session_id=sid,
            nsteps=10,
            ctrl=list(goal),
            include=["qpos", "qvel", "sensors", "bodies"],
            precision=4,
        )
    tip = last["sensors"]["tip_pos"]
    print(f"target=({target[0]:+.2f}, {target[1]:+.2f})  tip=({tip[0]:+.3f}, {tip[1]:+.3f})")
    return last


async def drive(client: ClientSession, sid: str) -> None:
    model = await call(client, "mujoco_model_info", session_id=sid)
    joints, actuators = ([item["name"] for item in model[kind]] for kind in ("joints", "actuators"))
    print(f"session={sid}; joints={joints}; actuators={actuators}")

    await call(client, "mujoco_set_running", session_id=sid, running=False)
    await call(client, "mujoco_reset", session_id=sid)

    print("moving the arm through three targets...")
    for target in ((0.48, 0.28), (0.58, -0.20), (0.25, -0.34), (0.48, 0.28)):
        await move_to(client, sid, target)


async def main(url: str) -> None:
    async with streamable_http_client(url) as (read, write, _):
        async with ClientSession(read, write) as client:
            async with asyncio.timeout(CONNECT_SECONDS):
                info = await client.initialize()
            tools = (await client.list_tools()).tools
            print(f"connected to {info.serverInfo.name}; {len(tools)} MCP tools")

            sessions = (await call(client, "mujoco_list_sessions"))["sessions"]
            shown = [s["session_id"] for s in sessions if s["viewer_open"] and Path(s["source"]).resolve() == MODEL]
            if shown:
                await drive(client, shown[0])
                print("done; the session keeps its final state. Press Ctrl+C in the server terminal to stop it.")
                return
            print("no window shows this arm, so the demo loads its own session, without a window")
            sid = (await call(client, "mujoco_load_model", xml_string=MODEL.read_text()))["session_id"]
            try:
                await drive(client, sid)
            finally:
                await call(client, "mujoco_close_session", session_id=sid)
            print(f"done; session {sid} is closed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000/mcp")
    url = parser.parse_args().url
    try:
        asyncio.run(main(url))
    except Exception as error:
        while isinstance(error, ExceptionGroup):
            error = error.exceptions[0]
        if isinstance(error, RuntimeError):
            sys.exit(str(error))
        if isinstance(error, httpx.HTTPStatusError):
            code, host = error.response.status_code, error.request.url.host
            advice = f" Start it with --allowed-host {host}, or connect to 127.0.0.1." if code == 421 else ""
            sys.exit(f"The server at {url} refused the request (HTTP {code}).{advice}")
        if not isinstance(error, (httpx.HTTPError, httpx.InvalidURL, McpError, TimeoutError)):
            raise
        reason = next(iter(str(error).splitlines()), type(error).__name__)
        sys.exit(f"No MCP server answers at {url} ({reason}). Start it first with: make project-server")
