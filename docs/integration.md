# External-project integration

The boundary is: your application makes decisions; this MCP owns MuJoCo model/data sessions and advances physics. No KaizenHand-specific FSM, connector model, incident database, approval workflow, dashboard, or hardware driver is implemented here.

## Start and connect

From this checkout:

```bash
make install
make server-headless PORT=8001
```

Use `http://127.0.0.1:8001/mcp` with a Streamable HTTP MCP client. This URL is not a REST API or dashboard, and localhost is reachable only on the server machine. The headless target starts no viewer and loads no model. Multiple independent sessions are supported; they are shared between clients of the same server, not private per connection. Give each experiment runner its own session, and serialize control calls within that session. Sessions advance concurrently; calls to the same session are executed in arrival order. HTTP requests may be up to 64 MiB.

For stdio, launch `/absolute/path/to/mujoco-mcp/.venv/bin/mujoco-mcp`; the client owns that server's lifetime. Use `start.sh` instead if you need the native viewer on macOS. The server controls its own MuJoCo instance/window, not a previously opened standalone DMG app.

Here is a runnable HTTP client for the bundled contact model. Run it in the checkout's `.venv`, or install the MCP Python SDK in the consuming project's environment: `pip install "mcp>=1.24,<2"` (`streamable_http_client` does not exist in older v1 releases). The 20 N threshold here only demonstrates stopping; it is not a recommended insertion-force limit.

```python
import asyncio

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


async def main():
    async with streamable_http_client("http://127.0.0.1:8001/mcp") as (read, write, _):
        async with ClientSession(read, write) as client:
            await client.initialize()

            async def call(name, **arguments):
                result = await client.call_tool(name, arguments)
                if result.isError:
                    raise RuntimeError(result.content[0].text)
                return result.structuredContent

            model = await call("mujoco_load_model", sample="box_drop")
            # For your model, replace sample= with file_path="/absolute/path/to/scene.xml".
            sid = model["session_id"]
            try:
                await call("mujoco_configure_experiment", session_id=sid, config={
                    "seed": 42,
                    "geom_friction": {
                        "floor": [0.6, 0.005, 0.0001],
                        "box_geom": [0.6, 0.005, 0.0001],
                    },
                    "sensor_noise_std": {"box_pos": 0.001},
                    "metadata": {"trial_id": "contact-demo-42"},
                })
                start = await call("mujoco_get_snapshot", session_id=sid)
                trial = await call("mujoco_step_guarded", session_id=sid,
                                   body_name="box", force_limit=20,
                                   nsteps=1000, record_every=25)
                print("Force guard:", trial["guard"])
                print("Source:", trial["provenance"]["source_type"])
                print("Recorded frames:", len(trial["trace"]))
                # Persist start, trial, provenance and your decisions in YOUR project.
                # A force stop blocks further steps, including ordinary mujoco_step.
                await call("mujoco_restore_snapshot", session_id=sid, snapshot=start)
                replay = await call("mujoco_step_guarded", session_id=sid,
                                    body_name="box", force_limit=20,
                                    nsteps=1000, record_every=25)
                assert replay["trace_hash"] == trial["trace_hash"]
            finally:
                await call("mujoco_close_session", session_id=sid)


asyncio.run(main())
```

For an actuated model, pass `ctrl=[...]` in model actuator order or `ctrl={"actuator_name": value}`. `mujoco_model_info` supplies actuator types, targets and ranges, joint state addresses, sensor names, geom/contact-pair names, mocap bodies and cameras. Check the actuator type before choosing a value: a `motor` takes a force or torque, a `position` or `velocity` servo a setpoint; for a `general` actuator, `gain`, `bias` and `dynamics` give the force that follows from `ctrl`. A joint's `actuatorfrcrange` limits the total actuator force on it after gear; `tendon_actuatorfrcrange` scales the forces of a tendon's actuators so that their sum fits, before each `forcerange` and before gear. Define stable names in the MJCF for anything you want to configure by name; unnamed elements get generated names such as `geom3` that change when the model does.

To compare candidate commands, send them together with `mujoco_rollout`: it simulates them in parallel from the current state and leaves the session untouched. It applies no force limit, so execute the selected command through `mujoco_step_guarded` when contact matters. `mujoco_render` returns a PNG of the current state for visual checks or incident records.

## Timeouts, cancellation and retries

- A failed or cancelled call leaves its session unchanged. A cancelled simulation stops within a fraction of a second; compiling a model cannot be interrupted, but no session is created afterwards.
- Every cancelled call is still answered, and the answer is true: an error that says the call changed nothing, or the normal result when the work was already done. Clients that keep listening can tell the two apart; the others compare `steps_taken`.
- The exception is stepping into an instability or an engine error: the session is held at the last good state, `runtime_error` names the failing step, and stepping needs `mujoco_reset` or a snapshot first.
- A client-side timeout is not always a cancellation. The Python SDK's `read_timeout_seconds` only stops waiting: the call still finishes on the server, and a blind retry steps the session again. Note `steps_taken` before the call and compare it with `mujoco_get_state` before you repeat a step, or allow more time than the call needs.
- Give `mujoco_load_model` an explicit `session_id`. After a client-side timeout, `mujoco_get_state` on that id waits for the load, and a repeated load is refused instead of creating a second session.
- `mujoco_list_sessions` answers while other calls run and marks their sessions `busy`. A session whose model is still loading is not listed yet.

## Reproducible conditions

`mujoco_configure_experiment` accepts a complete configuration, **not a patch**. It validates the configuration before committing, resets the session to its seeded start, and clears prior errors/force stops. Close the viewer first; reopen it afterwards if needed. Omitted options revert to the original loaded model defaults, not the previous experiment. `mujoco_reset` without a keyframe restores this realized seeded start, including actuator bias and mocap poses. An explicit keyframe overrides that start while retaining the configured friction, bias and observation noise.

| Config field | Meaning |
|---|---|
| `seed` | Integer 0…2³²−1, default 0 |
| `joint_offsets` | Named hinge/slide joint → additive initial offset from model `qpos0`; radians/meters |
| `joint_noise_std` | Named hinge/slide joint → nonnegative Gaussian initial-position standard deviation. The draw depends only on `seed` and the joint name, so configuring another joint does not change it |
| `mocap_positions` | Named mocap body → absolute world `[x,y,z]`, meters |
| `mocap_quaternions` | Named mocap body → unit quaternion `[w,x,y,z]` |
| `geom_friction` | Named geom → three nonnegative coefficients `[sliding,torsional,rolling]`; contacts use the torsional one from `condim` 4 and the rolling one at `condim` 6 |
| `pair_friction` | Named explicit contact pair → five nonnegative coefficients `[sliding1,sliding2,torsional,rolling1,rolling2]` |
| `ctrl_bias` | Additive full vector, length `nu`, in each actuator's input units |
| `sensor_noise_std` | Named sensor → nonnegative Gaussian observation standard deviation, in that sensor's units |
| `wrench_force_noise_std` | Gaussian observation noise per world force axis, in N; default 0 |
| `metadata` | Caller-owned string tags such as `trial_id`, `code_commit`, `param_version`; at most 16 KiB of UTF-8 |

For example, a slide-joint position offset of 0.0005 means 0.5 mm; a hinge offset of 0.01745 is approximately 1°. Free/ball-joint offsets are not sampled by this configuration API. For those models, compute a full initial `qpos` in the caller, apply it with `mujoco_set_state`, then capture a snapshot; restore that snapshot between paired runs. `set_state` is not a full integration-state restore. Setting its `time` moves the buffers of delayed or periodically sampled actuators and sensors along, so their delays stay the same.

MuJoCo combines dynamic geom friction according to geom priorities; with equal priority it uses the component-wise maximum, unless the model's `fricmix` option (MuJoCo 4.1 and later) selects the geometric mean or the minimum. Explicit `<contact><pair .../></contact>` entries use their own coefficients. Set both relevant geoms or configure a named pair as appropriate; changing just one geom may not change the effective contact friction. The reply lists such cases in `notes` with the reason: a named geom or flex whose coefficients win or count too, a frictionless contact (`condim` 1), an explicit pair, or a geom that nothing can touch. See the [MuJoCo contact-parameter rules](https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters). This API does not override solver settings or the model's global contact-override flag.

Control bias is added **once** to caller commands, including partial named updates. Returned `ctrl` is the value sent to MuJoCo before its actuator clamping; `clamped_ctrl` (present when clamping changes something) is the value in effect, and `commanded_ctrl` (present when bias is nonzero) is the pre-bias command. Controls persist until changed.

Observation noise does not perturb physical state, `sensordata`, or force-guard decisions. `sensors` contains noisy observations; request `include=["sensors", "sensors_raw"]` to compare them. Draws are deterministic for a given seed, physics-step count, explicit state-edit revision, and channel; repeatedly reading the same state does not draw new noise. Same seed and same command/stepping schedule produce the same observations in the tested environment. Use closed-viewer stepping for experiments; interactive perturbations and wall-clock playback are not reproducible.

## Force, torque and stopping

`mujoco_get_wrench(session_id, body_name)` measures external rigid-geom contacts on the requested non-world body and all descendants. Internal contacts within that subtree are excluded. A flex that touches the subtree is an error, because its contact forces cannot be attributed; a guarded step that meets such a contact changes nothing. Flexes elsewhere in the scene do not matter. With IPC flex contact the engine does not list the contacts with fixed geoms, so a loaded flex right next to a measured fixed body counts as touching it. Sleeping bodies are measured as if awake. Unlike the 20-contact display summary, it considers every contact.

- `force_xyz_N`: raw signed resultant force in world axes, N.
- `torque_xyz_Nm`: raw resultant torque about the requested body's origin, in world axes, N·m; includes contact moments and moment arms.
- `force_N`: sum of the magnitudes of individual external contact forces. Opposed jamming contacts do **not** cancel this scalar. It is not the norm of `force_xyz_N`.
- `observed_force_xyz_N`: resultant plus configured observation noise; only on `get_wrench`.
- `n_contacts`: number of matching contact entries, including entries with zero force.

The engine supplies a contact-local 6D wrench via [mj_contactForce](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-contactforce); this server transforms it into world axes and sums it. This is **contact-only**, not a general wrist F/T reading including joint reactions or all externally applied forces. For modeled force/torque sensors, define them in MJCF and read `sensors`/`sensors_raw`.

`mujoco_step_guarded` checks the raw scalar contact load before stepping and at every physics-step boundary. It retains the maximum force used in integration or recomputed at the new pose, independently of trace sampling. With the RK4 integrator this includes the intermediate stages, so `peak_force_N` can exceed the force at every step boundary. It returns:

```text
guard: {
  force_N, force_xyz_N, torque_xyz_Nm, n_contacts,
  peak_force_N, executed_steps, tripped
}
```

The first load strictly greater than `force_limit` stops further integration. If already overloaded, `executed_steps` is zero. `steps_taken` is the session total, while `executed_steps` belongs to this call. `guard_triggered=true` latches the stop: ordinary stepping, guarded stepping and real-time play all reject subsequent motion. Reset/reconfiguration clears it; restoring a pre-stop snapshot clears it; restoring a stopped snapshot preserves it. Changing `ctrl` or calling `set_state` does not clear the latch.

The force limit is **per guarded call**, not a permanent session-wide monitor. Ordinary `mujoco_step` and playback do not introduce a force limit themselves. External force-sensitive controllers must consistently use guarded stepping and implement their retry limits/SAFE_STOP policy. On a trip or runtime error, stop the trial and record the result; do not automatically reset and continue the same control loop. MuJoCo may advance one timestep before an overload is detected, so this detects violations rather than guaranteeing zero overshoot. It freezes simulation; it is not a physical-robot emergency stop, real-time guarantee, or safety certification.

## Traces, snapshots and provenance

Set `record_every=N` on guarded stepping to capture an in-response trajectory. Zero disables recording. The server checks the worst-case frame count before advancing and caps each call at 2,000 frames and 10,000 physics steps. Increase the interval or split long runs into bounded calls; no background log grows in server memory.

The initial state, every Nth step, terminal state and trip state are included (without duplicate frames). Each frame contains `time`, `steps_taken`, the raw contact `wrench`, the cumulative per-call `peak_force_N` and `guard_triggered`, plus the state blocks named in `trace_include`: `qpos`, `qvel` and `sensors` by default; add `ctrl`, `sensors_raw`, `bodies` (world poses for visual replay) or `contacts` when you need them. State views are rounded to `precision` decimals (default 9); wrench measurements are unrounded. A trace that would hold more than 200,000 numbers is refused, and the session keeps its state.

The response includes `trace_hash`, `provenance`, and final state/guard results. The hash covers the frames only, not the session name or viewer, so two runs with the same start, commands and recording options give the same hash. A trace is suitable for visual replay and plots, not exact physics restoration. A browser renderer still needs the model's geometry/assets from the consuming project.

For continuation, capture `mujoco_get_snapshot` while paused. It serializes the unrounded `mjSTATE_INTEGRATION` vector, including actuator activation, warm-start inputs, controls, applied forces, mocap, and engine-managed integration state, which bodies are asleep and the values the engine keeps for them, the contact forces that IPC flexes carry from step to step, plus step/noise counters and force/error status. Restore only into an identically compiled model, experiment configuration (including metadata), and MuJoCo version. Load the model and reapply the exact configuration before restoring into a new session; the `experiment` object from `mujoco_get_provenance` is that configuration. A physics option changed in the viewer window is part of the model, so set it again there or in the MJCF `<option>`. Store the snapshot unchanged: its `checksum` covers every field, and a snapshot that was altered or truncated is refused. Snapshots from server 0.2.0 carry no checksum and still restore. Snapshots do not bundle MJCF/assets, configuration, viewer state, or the external controller's state; retain those separately. MuJoCo explains why full state and warm-start inputs matter in its [reproducibility documentation](https://mujoco.readthedocs.io/en/stable/computation/index.html#reproducibility). Cross-version/platform bitwise portability is not promised.

`mujoco_get_provenance` returns `source_type="sim"`, the model source, SHA-256 of the compiled model (not just the top-level XML text; asset paths do not count, so a copy in another folder has the same hash, and neither do the visual options that the viewer window can change), engine/server versions, hash of the server's Python source as it was when the server started, configuration and configuration hash. Friction changes alter the model hash. The consuming project's strategy commit and parameter version are not inferred: supply them as metadata and retain them with your incident. Hashes identify content; they are not signed attestations or an append-only audit trail.

The caller owns durable storage. Save returned traces/snapshots and command decisions in its own schema, attach `trial_id`, outcome, retries, and parameter version there, and retain model/assets plus the lockfile. Aggregate force peaks across calls in the caller. Server sessions disappear when closed or when the process exits.

## Requirement boundary

| External project needs | This MCP supplies | Consuming project still owns |
|---|---|---|
| Headless control strategies | Model sessions, actuator commands, deterministic stepping | Connector model, FSM, fixed/spiral/adaptive algorithms |
| Force/retry stops | Per-step raw force detection and latched simulation stop | Threshold justification, retry budget, stop policy |
| Condition grid and paired trials | Seeded starts/noise, friction, bias, snapshots | Grid, seed registry, hold-out split and batch orchestration |
| Failure classification and replay | Force/torque, sensors, body poses, sampled trajectories | Classifier, incident schema/storage, browser geometry/replay |
| Evidence and learn loop | Model/config/code hashes and `sim` source label | Code commit, approval/audit, statistics and claims |
| Physical validation | No hardware control or rig measurements | Rig adapter, calibration, physical safeguards and experiments |

This server supplies generic infrastructure only: it does not satisfy KaizenHand's 100-trial connector/contact-validation gate or demonstrate that a recovery strategy works. That validation must run with the other project's model and controller.

Do not expose this unauthenticated development server publicly; keep it loopback-only or add authentication and network controls outside this process. Model paths/XML must come from trusted callers.
