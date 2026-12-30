# mujoco-mcp

MCP server that lets clients load, inspect, and control MuJoCo models, with an optional native interactive window. Multiple independent named sessions, structured and compact JSON responses, offscreen images, parallel what-if rollouts, deterministic stepping, and real-time viewer playback. Supports stdio and Streamable HTTP. Headless use requires no display or GPU.

## Use from another project (including KaizenHand)

This repository is the **MuJoCo MCP infrastructure**, not the consuming application. It provides physics, contact force/torque, per-step force guarding, seeded conditions/noise, trajectory capture, provenance, and full-state snapshots. The other project owns its MJCF model, control FSM/strategies, retry policy, incident storage, approvals, statistics, dashboard, and physical-rig adapter.

```bash
make install
make server-headless                 # HTTP MCP at http://127.0.0.1:8000/mcp
# If another server is already using 8000:
make server-headless PORT=8001        # http://127.0.0.1:8001/mcp
```

Connect with Streamable HTTP, then load your project's model through `mujoco_load_model(file_path=...)`. No preloaded demo or viewer is required. See the [external-project integration guide](docs/integration.md) for a runnable client, configuration fields, force semantics, trace/snapshot replay, and scope boundaries. Existing servers must be restarted to expose newly added tools; restarting discards their in-memory sessions.

## Connect on this Mac

The project environment is installed in `.venv` with MuJoCo 3.13.0, matching the installed DMG app. The Python package includes its own engine and native viewer. The MCP server opens a window sharing its model and state; it cannot attach to an already-open standalone `MuJoCo.app` window. You can use the same XML/MJB model file in either application.

Start the server in a terminal and leave it running:

```bash
./start.sh --transport streamable-http --port 8000 --viewer --sample pendulum
```

Connect your MCP client with transport **Streamable HTTP** and URL **`http://127.0.0.1:8000/mcp`**. The repository's `.mcp.json` already points to this endpoint for clients that read that format. This is an MCP endpoint, not a browser dashboard. It is reachable from clients on this Mac; a cloud-hosted client cannot reach your Mac's loopback address.

The server starts with session `main`, displaying a paused pendulum. Try these tool calls:

```text
mujoco_list_sessions({})
mujoco_set_running({"session_id":"main","running":true,"ctrl":[0.5]})
mujoco_set_running({"session_id":"main","running":false})
mujoco_step({"session_id":"main","nsteps":100,"ctrl":[0.2]})
mujoco_get_state({"session_id":"main"})
```

Use the MCP play/pause tools for playback. State responses include `viewer_open`, `running`, and `runtime_error`. The window and the tools share one state: a control slider, a dragged body, an equality constraint or a physics option that you change in the window changes the session at once. Files that the window saves, such as screenshots, go to the folder the server was started in or, if that one cannot be used, to a new folder inside the temporary folder, which the log names. Closing the window pauses the session but keeps its state available; `mujoco_open_viewer` reopens it. One window per server is supported; close that viewer before opening another session. Reset pauses playback and clears runtime errors. Sessions are in memory and end when the server stops.

Verify the connection without changing the model:

```bash
.venv/bin/python projects/http_client.py
```

To use your own model at startup:

```bash
./start.sh --transport streamable-http --viewer --model /absolute/path/to/robot.xml
```

`Ctrl+C` stops the server and closes its viewer. Restart with the same command when needed; no login/background service is installed.

For clients that only support **stdio**, run `make stdio-config` and paste its output into the client's MCP configuration. It holds the absolute launcher path of the checkout you run it in; run it again if you move the project. The client then starts its own independent server and viewer when it connects. `projects/mcp-stdio.json` shows the same configuration with a placeholder path.

The launcher automatically uses `mjpython` on macOS, as required by the [native passive viewer](https://mujoco.readthedocs.io/en/stable/python.html#passive-viewer). The DMG app itself does not need to be running.

## Install

```bash
uv sync       # recommended: reproduce the locked environment from uv.lock
# Or install with pip in a Python environment:
pip install .              # runtime
pip install -e .            # editable, for development
```

Requires Python >= 3.11 and MuJoCo >= 3.10; this checkout selects Python 3.12. The MCP SDK is constrained to v1 because this server uses `FastMCP`; v2 has incompatible APIs.

## Run

`uv sync` installs the command inside `.venv`, so call it through `uv run`. After a `pip install` in an activated environment, use `mujoco-mcp` directly.

```bash
uv run mujoco-mcp                                          # stdio (default)
uv run mujoco-mcp --transport streamable-http --port 8000  # HTTP, binds 127.0.0.1
./start.sh --viewer --sample cartpole                      # stdio + native viewer, also on macOS
./start.sh --transport streamable-http --viewer --play     # HTTP + playing pendulum
```

`--host`, `--port` and `--allowed-host` apply to HTTP only; without `--transport streamable-http` the server refuses them instead of ignoring them. Over stdio, stdout carries protocol messages only: the log and whatever the engine or its window prints go to stderr.

## Tools

| Tool | Purpose | Key args |
|---|---|---|
| `mujoco_load_model` | Create a session from a model | exactly one of `sample` \| `file_path` \| `xml_string`; optional `session_id` |
| `mujoco_model_info` | Joints, actuators (type, target, range, gains), sensors, geoms, contact pairs, mocap bodies, cameras, options | `session_id` |
| `mujoco_reset` | Reset to configured experiment start, model default, or keyframe; clear stop/error | `session_id`, `keyframe` (name or index) |
| `mujoco_step` | Advance physics, optionally setting ctrl first | `session_id`, `nsteps` (1–100000), `ctrl`, `include`, `precision` |
| `mujoco_get_state` | Read state without stepping | `session_id`, `include`, `precision` |
| `mujoco_set_state` | Overwrite qpos / qvel / ctrl / time, then `mj_forward`; refuses states the engine cannot simulate | `session_id`, `qpos`, `qvel`, `ctrl`, `time` |
| `mujoco_rollout` | Simulate up to 256 control sequences in parallel from the current state; session unchanged | `session_id`, `candidates`, `hold_steps`, `include`, `precision` |
| `mujoco_render` | PNG image of the scene; no viewer or display needed | `session_id`, `camera` or `azimuth`/`elevation`/`distance`/`lookat`, `width`, `height`, `show_contacts` |
| `mujoco_list_sessions` | Enumerate active sessions | — |
| `mujoco_close_session` | Free a session | `session_id` |
| `mujoco_open_viewer` | Display a session in a native MuJoCo window | `session_id` |
| `mujoco_close_viewer` | Close the window and pause, retaining the model/state | `session_id` |
| `mujoco_set_running` | Play/pause the visible session, optionally update controls | `session_id`, `running`, `ctrl` |
| `mujoco_get_wrench` | All external rigid contacts on a body subtree; world force and torque | `session_id`, `body_name` |
| `mujoco_step_guarded` | Step with force-limit stop and optional trajectory recording | `session_id`, `body_name`, `force_limit` (N), `nsteps` (1–10000), `ctrl`, `record_every`, `trace_include`, `precision` |
| `mujoco_configure_experiment` | Set seeded conditions, friction, bias and observation noise; reset. Notes frictions that have no effect | `session_id`, `config` |
| `mujoco_get_provenance` | Compiled-model/config/code hashes, versions, source label | `session_id` |
| `mujoco_get_snapshot` | Capture unrounded full integration state for continuation | `session_id` |
| `mujoco_restore_snapshot` | Restore matching model/config/engine state and guard status | `session_id`, `snapshot` |

Conventions:

- Each result carries the same payload twice: `structuredContent` (an object, no parsing needed) and a compact JSON text block. `mujoco_render` adds an image block. `ctrl` follows actuator order. For `qpos`/`qvel`, use joint types and `qpos_adr`/`dof_adr` from `mujoco_model_info`: free and ball joints occupy multiple entries.
- `ctrl` is either a full vector in actuator order or `{actuator_name: value}` for a subset; it persists on the session until changed. `mujoco_model_info` gives each actuator's `type`: a `motor` takes a force or torque, a `position` or `velocity` servo a setpoint. For types that do not say it, such as `general`, it lists the force law (`gain`, `bias`, `dynamics`); `disabled: true` marks an actuator whose `ctrl` has no effect. A joint's `actuatorfrcrange` limits the total actuator force on it after gear; `tendon_actuatorfrcrange` scales the forces of a tendon's actuators so that their sum fits, before each `forcerange` and before gear. For a `pid` or `dcmotor` actuator, `slewmax` is how fast its setpoint, or a `dcmotor`'s voltage, moves per second, `imax` caps the integral of the servo's error, and `vmax` caps the voltage that the servo applies. An actuator with several inputs takes them as `name[0]`, `name[1]`, …, and its `ctrl_inputs` say what each one means.
- The engine clamps `ctrl` to `ctrlrange`. When that happens, state replies add `clamped_ctrl`, the values in effect, whatever `include` selects.
- `include` selects state blocks: `qpos`, `qvel`, `ctrl`, `sensors` (the default four), `sensors_raw` (without configured observation noise), `bodies` (world-frame pos/quat), `contacts` (geom pairs, penetration depth, normal force; capped at 20). Wrench/guard calculations use all contacts, not this display cap.
- `precision` (default 5, in guarded stepping 9) rounds state views; wrench values and snapshots are unrounded. Use snapshots for exact continuation, not rounded `get_state` results.
- Unnamed model elements are listed under generated names such as `actuator0` or `geom3`, which every tool accepts. A trailing `_` avoids a clash with a real name.
- A tool that takes arguments refuses unknown ones and names the closest valid one, instead of ignoring them.
- Batch physics into one call: `nsteps=500` is 1 s at the default 0.002 timestep. Avoid step-per-call loops.
- To choose between controls, use `mujoco_rollout` rather than snapshot/step/restore loops. A candidate is a list of ctrl segments, each held for `hold_steps`; its result equals one `mujoco_step(nsteps=hold_steps)` per segment. Diverged candidates are reported individually. Rollouts have no force guard and a total budget of 500,000 steps.
- Pause real-time playback before calling `mujoco_step`. Its returned sensors/body poses are recomputed at the final state. Use `mujoco_set_running(running=true, ctrl=...)` to update controls during playback.
- Force limits apply only during `mujoco_step_guarded`, not ordinary stepping/playback. Once tripped, the stop blocks every stepping path until reset (including experiment reconfiguration) or restoration of a pre-stop snapshot. Detection is at physics-step boundaries and does not guarantee zero overshoot or physical-robot safety.
- A trace or rollout that would hold more than 200,000 numbers is refused and changes nothing; record less often or select fewer blocks.

When a call does not succeed:

- A failed or cancelled call leaves the session as it was. A call that finished before its cancellation arrived returns its normal result instead.
- The exception is stepping into an instability or an engine error. The session is then held at the last good state, `runtime_error` names the failing step and what to change, and stepping needs `mujoco_reset` or a snapshot first.
- A client that stops waiting without cancelling does not stop the call. Compare `steps_taken` from `mujoco_get_state` before repeating it.

## Bundled samples

| Sample | System | Actuators | Keyframes |
|---|---|---|---|
| `pendulum` | torque-limited pendulum | `hinge_motor` | `down`, `up` |
| `cartpole` | cart with unactuated pole | `slide_motor` | `balanced`, `tilted` |
| `arm2` | planar 2-link arm (gravity-free) with tip site sensor | `shoulder_motor`, `elbow_motor` | — |
| `box_drop` | free box falling onto a plane (contact demo) | — | — |

## Embedding in your orchestrator

`projects/agent_client.py` is a complete working loop: it spawns the server over stdio, loads the cartpole, and balances the pole from sensor feedback through nothing but MCP tool calls. Core pattern:

```python
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

params = StdioServerParameters(command=sys.executable, args=["-P", "-m", "mujoco_mcp.server"])
async with stdio_client(params) as (read, write):
    async with ClientSession(read, write) as session:
        await session.initialize()
        tools = (await session.list_tools()).tools
        await session.call_tool("mujoco_load_model", {"sample": "pendulum", "session_id": "sim1"})
        result = await session.call_tool(
            "mujoco_step", {"session_id": "sim1", "nsteps": 500, "ctrl": [0.3]}
        )
```

`sys.executable` works in the environment that has this package. From another environment, use the absolute path of this checkout's `.venv/bin/python`. `-P` keeps Python files in the client's working directory from shadowing the server's imports.

To surface the tools to a Claude (or any tool-calling) model, map them 1:1 and route `tool_use` back through the session. Pass on every content block: `mujoco_render` returns its picture as a second one.

```python
anthropic_tools = [
    {"name": t.name, "description": t.description, "input_schema": t.inputSchema}
    for t in tools
]

def to_anthropic(item):
    if item.type == "image":
        source = {"type": "base64", "media_type": item.mimeType, "data": item.data}
        return {"type": "image", "source": source}
    return {"type": "text", "text": item.text}

result = await session.call_tool(block.name, block.input)
tool_result = {
    "type": "tool_result",
    "tool_use_id": block.id,
    "is_error": result.isError,
    "content": [to_anthropic(item) for item in result.content],
}
```

Errors come back with `isError=true` and an actionable message (valid session ids, actuator order, allowed values) of at most about 2,000 characters, so they are safe to feed straight back to the model.

## Loading your own models

- `file_path`: any MJCF `.xml` (relative includes/assets resolve normally) or compiled `.mjb`, resolved on the machine running the server. An `.mjb` loads only in the MuJoCo version that wrote it. Meshes, textures and height fields are read again on every load, so regenerated files take effect. If the path is a symbolic link, all includes and assets are taken from the folder of the link or, when one is missing there, all of them from the folder of its target; in a chain of links the folders in between come last. The folders are not mixed; `source` in the reply names the file that was used.
- MuJoCo Menagerie: `git clone https://github.com/google-deepmind/mujoco_menagerie`, then `file_path=".../mujoco_menagerie/franka_emika_panda/scene.xml"`.
- `xml_string`: for models generated on the fly by the agent. Relative file names in it are resolved from the folder the server was started in.

## Rendering

`mujoco_render` draws offscreen. macOS and Windows need no setup. On Linux the server selects EGL, or OSMesa when there is no EGL and no desktop session; set `MUJOCO_GL` to override. If neither works, only this tool fails, with an install hint:

```bash
sudo apt-get install -y libegl1 libegl-mesa0 libopengl0
```

Without `camera`, a free camera frames the model and follows bodies that leave the picture, unless you set `distance` or `lookat`. The JSON block returns the `view` it used, ready for the next call, and lists in `out_of_view` the bodies that are too far away to frame. For a model with an orthographic camera, `distance` sets the zoom. `show_contacts` draws contact points and force arrows through translucent bodies; `contact_forces.arrow_m_per_N` is the drawn arrow length per newton. As in the MuJoCo viewer, geoms in groups 3 to 5 (often collision shapes) are not drawn.

## Configuration

| Env var | Default | Effect |
|---|---|---|
| `MUJOCO_MCP_MAX_SESSIONS` | 16 | Max concurrent sessions, a positive whole number; the server refuses to start with anything else |
| `MUJOCO_MCP_MODEL_ROOTS` | unset (any path) | Allowlist of directories `file_path` may load from, separated by `:` (`;` on Windows). It does not restrict includes or assets referenced inside MJCF |
| `MUJOCO_GL` | auto on Linux | Offscreen rendering backend: `egl`, `osmesa` or `glfw` |

## Claude Code / Claude Desktop

For Claude Code, the project's `.mcp.json` connects to the running HTTP server:

```json
{"mcpServers":{"mujoco":{"type":"http","url":"http://127.0.0.1:8000/mcp"}}}
```

For stdio clients such as Claude Desktop, copy the `mujoco` entry that `make stdio-config` prints into the client's MCP configuration. The client then launches its own server; the manually started HTTP server is not used. The launcher uses absolute paths, so it works even if the client starts in a different directory. On a machine without a display, remove `--viewer` from `args`. Point clients at `start.sh` rather than at `make`, which can print lines of its own to stdout.

## Notes

- Deterministic manual stepping: same model + same reset + same ctrl/step sequence reproduces the trajectory. Real-time playback uses wall-clock scheduling and is not a deterministic control interface.
- Tools run on worker threads: a long step or model load in one session does not block others, the connection or `mujoco_list_sessions`, which marks a session with an unfinished call `busy`; a session whose model is still loading is not listed yet. Calls to the same session run in arrival order.
- Every physics step is checked for divergence, a full contact buffer and other engine warnings. The error names the failing step and gives recovery guidance instead of NaN payloads.
- State lives in server memory; run one server process per trusted consumer. stdio has no auth; streamable HTTP binds `127.0.0.1` — put a reverse proxy with auth in front before exposing it. HTTP requests are accepted only for loopback `Host` names; add `--allowed-host NAME` (repeatable) for each other name or address clients or the proxy use, without scheme or port. This prevents DNS rebinding and is not authentication.
- HTTP requests may be up to 64 MiB, enough for large `xml_string` models and rollouts.
