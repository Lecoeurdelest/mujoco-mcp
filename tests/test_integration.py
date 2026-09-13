import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

EXPECTED_TOOLS = {
    "mujoco_load_model",
    "mujoco_model_info",
    "mujoco_reset",
    "mujoco_step",
    "mujoco_get_state",
    "mujoco_set_state",
    "mujoco_list_sessions",
    "mujoco_close_session",
    "mujoco_open_viewer",
    "mujoco_close_viewer",
    "mujoco_set_running",
    "mujoco_step_guarded",
    "mujoco_get_wrench",
    "mujoco_configure_experiment",
    "mujoco_get_provenance",
    "mujoco_get_snapshot",
    "mujoco_restore_snapshot",
}


async def test_stdio_end_to_end():
    params = StdioServerParameters(command=sys.executable, args=["-m", "mujoco_mcp.server"])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            assert EXPECTED_TOOLS == {t.name for t in tools.tools}
            assert all(t.description for t in tools.tools)

            res = await session.call_tool("mujoco_load_model", {"sample": "pendulum"})
            assert not res.isError
            model = json.loads(res.content[0].text)
            sid = model["session_id"]
            assert model["actuators"] == ["hinge_motor"]

            res = await session.call_tool(
                "mujoco_step", {"session_id": sid, "nsteps": 100, "ctrl": [0.5], "precision": 4}
            )
            state = json.loads(res.content[0].text)
            assert state["time"] == 0.2 and state["steps_taken"] == 100

            res = await session.call_tool("mujoco_reset", {"session_id": sid, "keyframe": "up"})
            assert json.loads(res.content[0].text)["time"] == 0.0

            res = await session.call_tool("mujoco_step", {"session_id": "ghost"})
            assert res.isError
            assert "Unknown session" in res.content[0].text

            res = await session.call_tool("mujoco_close_session", {"session_id": sid})
            assert json.loads(res.content[0].text) == {"closed": sid, "remaining": []}


async def test_external_client_experiment_snapshot_and_100_seeded_trials():
    """Transport smoke test, not validation of any project's connector model."""
    params = StdioServerParameters(command=sys.executable, args=["-m", "mujoco_mcp.server"])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            async def call(name, **kwargs):
                result = await session.call_tool(name, kwargs)
                assert not result.isError, result.content
                return json.loads(result.content[0].text)

            sid = (await call("mujoco_load_model", sample="pendulum"))["session_id"]
            await call("mujoco_configure_experiment", session_id=sid, config={"seed": 42})
            saved = await call("mujoco_get_snapshot", session_id=sid)
            first = await call("mujoco_step_guarded", session_id=sid, body_name="pole",
                               force_limit=20, nsteps=10, ctrl=[.5], record_every=2)
            await call("mujoco_restore_snapshot", session_id=sid, snapshot=saved)
            second = await call("mujoco_step_guarded", session_id=sid, body_name="pole",
                                force_limit=20, nsteps=10, ctrl=[.5], record_every=2)
            assert first["trace_hash"] == second["trace_hash"]
            assert (await call("mujoco_get_wrench", session_id=sid, body_name="pole"))["force_N"] == 0
            assert (await call("mujoco_get_provenance", session_id=sid))["source_type"] == "sim"
            await call("mujoco_close_session", session_id=sid)

            sid = (await call("mujoco_load_model", sample="box_drop"))["session_id"]
            for seed in range(100):
                await call("mujoco_configure_experiment", session_id=sid, config={
                    "seed": seed, "sensor_noise_std": {"box_pos": .001},
                    "metadata": {"trial_id": f"transport-smoke-{seed}"},
                })
                trial = await call("mujoco_step_guarded", session_id=sid, body_name="box",
                                   force_limit=1000, nsteps=300, record_every=100)
                assert trial["steps_taken"] == 300 and trial["runtime_error"] is None
                assert 100 < trial["guard"]["peak_force_N"] < 1000
                assert not trial["guard_triggered"]
                assert trial["provenance"]["experiment"]["seed"] == seed
            await call("mujoco_close_session", session_id=sid)
