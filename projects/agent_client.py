import asyncio
import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def parse(result):
    if result.isError:
        raise RuntimeError(result.content[0].text)
    return json.loads(result.content[0].text)


async def main() -> None:
    params = StdioServerParameters(command=sys.executable, args=["-P", "-m", "mujoco_mcp.server"])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            print("tools:", sorted(t.name for t in tools))

            model = parse(await session.call_tool("mujoco_load_model", {"sample": "cartpole"}))
            sid = model["session_id"]
            print("loaded:", model["source"], "actuators:", model["actuators"])

            parse(await session.call_tool("mujoco_reset", {"session_id": sid, "keyframe": "tilted"}))
            u = 0.0
            for _ in range(80):
                state = parse(
                    await session.call_tool(
                        "mujoco_step", {"session_id": sid, "nsteps": 25, "ctrl": [u]}
                    )
                )
                s = state["sensors"]
                u = max(
                    -1.0,
                    min(
                        1.0,
                        2.0 * s["hinge_pos"]
                        + 0.45 * s["hinge_vel"]
                        + 0.12 * s["slide_pos"]
                        + 0.25 * s["slide_vel"],
                    ),
                )
            print(
                f"t={state['time']}s pole_angle={s['hinge_pos']:+.4f} rad "
                f"cart_x={s['slide_pos']:+.4f} m -> balanced"
            )

            parse(await session.call_tool("mujoco_close_session", {"session_id": sid}))


if __name__ == "__main__":
    asyncio.run(main())
