"""Drive a two-link MuJoCo arm through MCP tool calls.

Start the server first:
  ../../start.sh --transport streamable-http --port 8000 --viewer \
  --model projects/mini_project/mini_arm.xml
Then run:
  .venv/bin/python projects/mini_project/run_demo.py
"""

import argparse
import asyncio
import json
import math

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

L1, L2 = 0.45, 0.35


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
        last = await call(client, "mujoco_get_state", session_id=sid)
        q = last["qpos"]
        v = last["qvel"]
        # The model's position actuators accept desired joint angles. The
        # client still reads the live state through MCP before each command.
        ctrl = list(goal)
        last = await call(
            client,
            "mujoco_step",
            session_id=sid,
            nsteps=10,
            ctrl=ctrl,
            include=["qpos", "qvel", "sensors", "bodies"],
            precision=4,
        )
    tip = last["sensors"]["tip_pos"]
    print(f"target=({target[0]:+.2f}, {target[1]:+.2f})  tip=({tip[0]:+.3f}, {tip[1]:+.3f})")
    return last


async def main(url: str) -> None:
    async with streamable_http_client(url) as (read, write, _):
        async with ClientSession(read, write) as client:
            info = await client.initialize()
            tools = (await client.list_tools()).tools
            print(f"connected to {info.serverInfo.name}; {len(tools)} MCP tools")

            sessions = await call(client, "mujoco_list_sessions")
            if not sessions["sessions"]:
                raise RuntimeError("No loaded session. Start the server with --viewer --model mini_arm.xml")
            sid = sessions["sessions"][0]["session_id"]
            model = await call(client, "mujoco_model_info", session_id=sid)
            print(f"session={sid}; joints={model['joints']}; actuators={model['actuators']}")

            await call(client, "mujoco_set_running", session_id=sid, running=False)
            await call(client, "mujoco_reset", session_id=sid)

            print("moving the arm through three targets...")
            for target in ((0.48, 0.28), (0.58, -0.20), (0.25, -0.34), (0.48, 0.28)):
                await move_to(client, sid, target)
            print("done; the MuJoCo window remains open. Close it or press Ctrl+C in the server terminal.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/mcp")
    asyncio.run(main(parser.parse_args().url))
