import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Annotated

import mujoco
import numpy as np
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from .sessions import SessionRegistry
from .viewer import ViewerController
from .contact import contact_wrench, guarded_step
from . import experiments as E

SAMPLES_DIR = Path(__file__).parent / "samples"
DEFAULT_INCLUDE = ("qpos", "qvel", "ctrl", "sensors")
ALLOWED_INCLUDE = ("qpos", "qvel", "ctrl", "sensors", "sensors_raw", "bodies", "contacts")
MAX_CONTACTS_LISTED = 20

REGISTRY = SessionRegistry()

mcp = FastMCP(
    "mujoco_mcp",
    instructions=(
        "MuJoCo physics simulation server with multiple independent named sessions. "
        "Typical flow: mujoco_load_model (sample | file_path | xml_string) -> mujoco_step "
        "with ctrl -> read results from the returned state or mujoco_get_state. "
        "All responses are compact JSON; state views are rounded to `precision` decimals; snapshots are unrounded. "
        "Vector fields (qpos, qvel, ctrl) follow the name order arrays returned by "
        "mujoco_load_model / mujoco_model_info. "
        "Call mujoco_list_sessions first to find preloaded models. "
        "Use mujoco_open_viewer to display a session in a native MuJoCo window, "
        "then mujoco_set_running to play/pause in real time. "
        "Pause before mujoco_step for deterministic stepping. "
        "One viewer window is supported per server process. "
        "For contact-sensitive tasks use mujoco_step_guarded, which latches a stop on excessive force. "
        "mujoco_configure_experiment configures seeded initial conditions and observation noise. "
        "Save provenance, snapshots and returned traces in your own application."
    ),
)

PrecisionArg = Annotated[int, Field(ge=1, le=12, description="Decimal places for returned floats")]
IncludeArg = Annotated[
    list[str] | None,
    Field(
        description=(
            "State blocks to return, any of: qpos, qvel, ctrl, sensors, sensors_raw, bodies, contacts "
            "(default: qpos, qvel, ctrl, sensors)"
        )
    ),
]
CtrlArg = Annotated[
    list[float] | dict[str, float] | None,
    Field(
        description=(
            "Actuator controls: full vector in actuator order, or {actuator_name: value} for a subset. "
            "Persists on the session until changed."
        )
    ),
]


def _samples() -> list[str]:
    return sorted(p.stem for p in SAMPLES_DIR.glob("*.xml"))


def _dump(payload: dict) -> str:
    return json.dumps(payload, separators=(",", ":"), allow_nan=False)


def _np(a, p: int) -> list:
    return (np.round(np.asarray(a, dtype=float), p) + 0.0).tolist()


def _name(m, objtype, i: int, prefix: str) -> str:
    return mujoco.mj_id2name(m, objtype, i) or f"{prefix}{i}"


def _joint_names(m) -> list[str]:
    return [_name(m, mujoco.mjtObj.mjOBJ_JOINT, i, "joint") for i in range(m.njnt)]


def _actuator_names(m) -> list[str]:
    return [_name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i, "actuator") for i in range(m.nu)]


def _sensor_names(m) -> list[str]:
    return [_name(m, mujoco.mjtObj.mjOBJ_SENSOR, i, "sensor") for i in range(m.nsensor)]


def _key_names(m) -> list[str]:
    return [_name(m, mujoco.mjtObj.mjOBJ_KEY, i, "key") for i in range(m.nkey)]


def _enum_label(enum_cls, value: int, prefix: str) -> str:
    return enum_cls(value).name.removeprefix(prefix).lower()


def _resolve_path(file_path: str) -> Path:
    path = Path(file_path).expanduser().resolve()
    roots = os.environ.get("MUJOCO_MCP_MODEL_ROOTS")
    if roots:
        allowed = [Path(r).expanduser().resolve() for r in roots.split(":") if r]
        if not any(path.is_relative_to(r) for r in allowed):
            raise ValueError(
                f"Path '{path}' is outside the directories allowed by MUJOCO_MCP_MODEL_ROOTS ({roots})."
            )
    if not path.is_file():
        raise ValueError(
            f"File not found: {path} (paths are resolved on the machine running the server)."
        )
    return path


def _ctrl_values(session, ctrl) -> np.ndarray:
    m, d = session.model, session.data
    if m.nu == 0:
        raise ValueError("Model has no actuators; ctrl cannot be applied.")
    if isinstance(ctrl, dict):
        arr = d.ctrl.copy() - session.ctrl_bias
        for name, value in ctrl.items():
            aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if aid < 0:
                raise ValueError(
                    f"Unknown actuator '{name}'. Actuators: {', '.join(_actuator_names(m))}."
                )
            if not np.isfinite(value):
                raise ValueError(f"ctrl for '{name}' contains non-finite values.")
            arr[aid] = float(value)
    else:
        if len(ctrl) != m.nu:
            raise ValueError(
                f"ctrl has length {len(ctrl)} but the model has {m.nu} actuator(s). "
                f"Actuator order: {', '.join(_actuator_names(m))}."
            )
        arr = np.asarray(ctrl, dtype=float)
        if arr.shape != (m.nu,) or not np.all(np.isfinite(arr)):
            raise ValueError("ctrl contains non-finite values.")
    result = arr + session.ctrl_bias
    if not np.all(np.isfinite(result)):
        raise ValueError("ctrl plus bias contains non-finite values")
    return result


def _apply_ctrl(session, ctrl) -> None:
    session.data.ctrl[:] = _ctrl_values(session, ctrl)


def _require_step_ready(session):
    if session.guard_triggered:
        raise ValueError("Force guard is latched. Call mujoco_reset or restore a pre-stop snapshot before stepping.")
    if session.runtime_error:
        raise ValueError(f"Call mujoco_reset before stepping: {session.runtime_error}")


def _warning_counts(d) -> np.ndarray:
    return np.array([d.warning[i].number for i in range(len(d.warning))])


def _check_stability(session, warn_before: np.ndarray) -> None:
    d = session.data
    delta = _warning_counts(d) - warn_before
    if np.any(delta > 0):
        names = [
            mujoco.mjtWarning(int(i)).name.removeprefix("mjWARN_").lower()
            for i in np.flatnonzero(delta)
        ]
        raise ValueError(
            f"Simulation '{session.session_id}' became unstable ({', '.join(names)}) after "
            f"{session.steps_taken} total steps; MuJoCo auto-reset the offending values, so the "
            "current state is not trustworthy. Call mujoco_reset, then retry with smaller ctrl "
            "values, fewer steps per call, or a smaller timestep."
        )
    if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
        raise ValueError(
            f"Simulation '{session.session_id}' diverged to a non-finite state after "
            f"{session.steps_taken} total steps. Call mujoco_reset, then retry with smaller "
            "ctrl values, fewer steps per call, or a smaller timestep."
        )


def _sensor_payload(session, p: int, raw=False) -> dict:
    m, d = session.model, session.data
    out = {}
    for i in range(m.nsensor):
        adr, dim = int(m.sensor_adr[i]), int(m.sensor_dim[i])
        name = _name(m, mujoco.mjtObj.mjOBJ_SENSOR, i, "sensor")
        values = d.sensordata[adr : adr + dim].copy()
        sigma = session.experiment.get("sensor_noise_std", {}).get(name, 0)
        if not raw and sigma:
            values += E.observation_noise(session, name, dim, sigma)
        vals = _np(values, p)
        out[name] = vals[0] if dim == 1 else vals
    return out


def _advance(session, nsteps: int) -> None:
    """Advance under session.lock, updating derived values to the final state."""
    _require_step_ready(session)
    warn_before = _warning_counts(session.data)
    try:
        mujoco.mj_step(session.model, session.data, nstep=nsteps)
        session.steps_taken += nsteps
        _check_stability(session, warn_before)
        mujoco.mj_forward(session.model, session.data)
        _check_stability(session, warn_before)
    except Exception as exc:
        session.runtime_error = str(exc)
        raise


VIEWER = ViewerController(_advance)


def _body_payload(m, d, p: int) -> dict:
    out = {}
    for i in range(1, m.nbody):
        out[_name(m, mujoco.mjtObj.mjOBJ_BODY, i, "body")] = {
            "pos": _np(d.xpos[i], p),
            "quat": _np(d.xquat[i], p),
        }
    return out


def _contact_payload(m, d, p: int) -> dict:
    items = []
    force = np.zeros(6)
    for i in range(min(int(d.ncon), MAX_CONTACTS_LISTED)):
        c = d.contact[i]
        mujoco.mj_contactForce(m, d, i, force)
        items.append(
            {
                "geom1": _name(m, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1), "geom"),
                "geom2": _name(m, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2), "geom"),
                "pos": _np(c.pos, p),
                "dist": float(np.round(c.dist, p) + 0.0),
                "normal_force": float(np.round(force[0], p) + 0.0),
            }
        )
    return {"ncon": int(d.ncon), "listed": len(items), "contacts": items}


def _state_payload(session, include, p: int) -> dict:
    m, d = session.model, session.data
    keys = DEFAULT_INCLUDE if include is None else tuple(include)
    bad = [k for k in keys if k not in ALLOWED_INCLUDE]
    if bad:
        raise ValueError(f"Unknown include key(s) {bad}. Allowed: {list(ALLOWED_INCLUDE)}.")
    out = {
        "session_id": session.session_id,
        "time": round(float(d.time), p),
        "running": session.running,
        "viewer_open": session.viewer_open,
        "runtime_error": session.runtime_error,
        "guard_triggered": session.guard_triggered,
    }
    if "qpos" in keys:
        out["qpos"] = _np(d.qpos, p)
    if "qvel" in keys:
        out["qvel"] = _np(d.qvel, p)
    if "ctrl" in keys and m.nu:
        out["ctrl"] = _np(d.ctrl, p)
        if np.any(session.ctrl_bias):
            out["commanded_ctrl"] = _np(d.ctrl - session.ctrl_bias, p)
    if "sensors" in keys and m.nsensor:
        out["sensors"] = _sensor_payload(session, p)
    if "sensors_raw" in keys and m.nsensor:
        out["sensors_raw"] = _sensor_payload(session, p, raw=True)
    if "bodies" in keys:
        out["bodies"] = _body_payload(m, d, p)
    if "contacts" in keys:
        out["contacts"] = _contact_payload(m, d, p)
    return out


def _load_summary(session) -> dict:
    m = session.model
    return {
        "session_id": session.session_id,
        "source": session.source,
        "nq": int(m.nq),
        "nv": int(m.nv),
        "nu": int(m.nu),
        "nsensor": int(m.nsensor),
        "nkey": int(m.nkey),
        "timestep": float(m.opt.timestep),
        "joints": _joint_names(m),
        "actuators": _actuator_names(m),
        "sensors": _sensor_names(m),
        "keyframes": _key_names(m),
    }


@mcp.tool(
    name="mujoco_load_model",
    annotations=ToolAnnotations(
        title="Load MuJoCo model",
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=False,
    ),
)
def mujoco_load_model(
    sample: Annotated[
        str | None, Field(description="Bundled sample scene: pendulum, cartpole, arm2, box_drop")
    ] = None,
    file_path: Annotated[
        str | None,
        Field(
            description=(
                "Path to an MJCF .xml (or compiled .mjb) on the machine running this server, "
                "e.g. a mujoco_menagerie scene.xml"
            )
        ),
    ] = None,
    xml_string: Annotated[str | None, Field(description="Raw MJCF XML document")] = None,
    session_id: Annotated[
        str | None,
        Field(description="Explicit session id (letters, digits, '_', '-', '.'); auto-generated when omitted"),
    ] = None,
) -> str:
    """Load a MuJoCo model into a new simulation session. Provide exactly ONE of sample | file_path | xml_string.

    Returns JSON: {session_id, source, nq, nv, nu, nsensor, nkey, timestep,
    joints: [names], actuators: [names], sensors: [names], keyframes: [names]}.
    The name arrays define the element order of qpos/qvel/ctrl vectors used by every other tool.
    Next: mujoco_step to advance physics, mujoco_get_state to read, mujoco_model_info for ranges/types.
    """
    given = [x for x in (sample, file_path, xml_string) if x]
    if len(given) != 1:
        raise ValueError(
            "Provide exactly one of sample, file_path, xml_string. "
            f"Bundled samples: {', '.join(_samples())}."
        )
    if sample:
        path = SAMPLES_DIR / f"{sample}.xml"
        if not path.is_file():
            raise ValueError(f"Unknown sample '{sample}'. Available: {', '.join(_samples())}.")
        loader, arg, source = mujoco.MjModel.from_xml_path, str(path), f"sample:{sample}"
    elif file_path:
        path = _resolve_path(file_path)
        loader = mujoco.MjModel.from_binary_path if path.suffix == ".mjb" else mujoco.MjModel.from_xml_path
        arg, source = str(path), str(path)
    else:
        loader, arg, source = mujoco.MjModel.from_xml_string, xml_string, "xml_string"
    try:
        model = loader(arg)
    except Exception as e:
        raise ValueError(f"Model load failed: {e}") from e
    session = REGISTRY.create(model, source, session_id)
    mujoco.mj_forward(session.model, session.data)
    return _dump(_load_summary(session))


@mcp.tool(
    name="mujoco_model_info",
    annotations=ToolAnnotations(
        title="Inspect model structure",
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
def mujoco_model_info(session_id: str) -> str:
    """Detailed structure of a loaded model: joint types/ranges, actuator ctrlranges, sensors, bodies, options.

    Returns JSON: {session_id, source, sizes: {nq, nv, nu, na, nbody, njnt, ngeom, nsensor, nkey},
    options: {timestep, gravity, integrator},
    joints: [{name, type, range|null, qpos_adr, dof_adr}],
    actuators: [{name, ctrlrange|null, gear}],
    sensors: [{name, type, dim}], bodies: [names], keyframes: [names]}.
    Use before choosing ctrl values (respect ctrlrange) or interpreting qpos/qvel layout.
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        return _dump(_model_info_payload(session))


def _model_info_payload(session) -> dict:
    m = session.model
    joints = []
    for i in range(m.njnt):
        joints.append(
            {
                "name": _name(m, mujoco.mjtObj.mjOBJ_JOINT, i, "joint"),
                "type": _enum_label(mujoco.mjtJoint, int(m.jnt_type[i]), "mjJNT_"),
                "range": _np(m.jnt_range[i], 6) if m.jnt_limited[i] else None,
                "qpos_adr": int(m.jnt_qposadr[i]),
                "dof_adr": int(m.jnt_dofadr[i]),
            }
        )
    actuators = []
    for i in range(m.nu):
        actuators.append(
            {
                "name": _name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i, "actuator"),
                "ctrlrange": _np(m.actuator_ctrlrange[i], 6) if m.actuator_ctrllimited[i] else None,
                "gear": float(m.actuator_gear[i][0]),
            }
        )
    sensors = []
    for i in range(m.nsensor):
        sensors.append(
            {
                "name": _name(m, mujoco.mjtObj.mjOBJ_SENSOR, i, "sensor"),
                "type": _enum_label(mujoco.mjtSensor, int(m.sensor_type[i]), "mjSENS_"),
                "dim": int(m.sensor_dim[i]),
            }
        )
    payload = {
        "session_id": session.session_id,
        "source": session.source,
        "sizes": {
            "nq": int(m.nq),
            "nv": int(m.nv),
            "nu": int(m.nu),
            "na": int(m.na),
            "nbody": int(m.nbody),
            "njnt": int(m.njnt),
            "ngeom": int(m.ngeom),
            "nsensor": int(m.nsensor),
            "nkey": int(m.nkey),
        },
        "options": {
            "timestep": float(m.opt.timestep),
            "gravity": _np(m.opt.gravity, 6),
            "integrator": _enum_label(mujoco.mjtIntegrator, int(m.opt.integrator), "mjINT_"),
        },
        "joints": joints,
        "actuators": actuators,
        "sensors": sensors,
        "bodies": [_name(m, mujoco.mjtObj.mjOBJ_BODY, i, "body") for i in range(m.nbody)],
        "geoms": [
            {"name": _name(m, mujoco.mjtObj.mjOBJ_GEOM, i, "geom"),
             "body": _name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[i]), "body"),
             "priority": int(m.geom_priority[i]), "condim": int(m.geom_condim[i]),
             "friction": _np(m.geom_friction[i], 9)} for i in range(m.ngeom)
        ],
        "contact_pairs": [
            {"name": _name(m, mujoco.mjtObj.mjOBJ_PAIR, i, "pair"),
             "geom1": _name(m, mujoco.mjtObj.mjOBJ_GEOM, int(m.pair_geom1[i]), "geom"),
             "geom2": _name(m, mujoco.mjtObj.mjOBJ_GEOM, int(m.pair_geom2[i]), "geom"),
             "friction": _np(m.pair_friction[i], 9)} for i in range(m.npair)
        ],
        "mocap_bodies": [_name(m, mujoco.mjtObj.mjOBJ_BODY, i, "body")
                         for i in range(m.nbody) if m.body_mocapid[i] >= 0],
        "keyframes": _key_names(m),
    }
    return payload


@mcp.tool(
    name="mujoco_reset",
    annotations=ToolAnnotations(
        title="Reset simulation",
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
def mujoco_reset(
    session_id: str,
    keyframe: Annotated[
        str | int | None,
        Field(description="Keyframe name or index; omit for the configured experiment start, or model default"),
    ] = None,
    precision: PrecisionArg = 5,
) -> str:
    """Reset a session to its initial state (or a named keyframe) and zero the step counter.

    Without a keyframe, restores the configured seeded start (if any), else model defaults.
    Clears force guard and runtime errors. Identical full states and control sequences
    reproduce trajectories with the same model, engine and stepping schedule.
    Returns the post-reset state JSON (same shape as mujoco_get_state).
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        m, d = session.model, session.data
        if keyframe is None and session.experiment_initial_state is not None:
            mujoco.mj_resetData(m, d)
            E.restore_integration(m, d, session.experiment_initial_state)
        elif keyframe is None:
            mujoco.mj_resetData(m, d)
        else:
            if isinstance(keyframe, str):
                kid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, keyframe)
                if kid < 0:
                    raise ValueError(
                        f"Unknown keyframe '{keyframe}'. Keyframes: {', '.join(_key_names(m)) or 'none'}."
                    )
            else:
                kid = keyframe
                if not 0 <= kid < m.nkey:
                    raise ValueError(f"Keyframe index {kid} out of range; model has {m.nkey} keyframe(s).")
            mujoco.mj_resetDataKeyframe(m, d, kid)
            d.ctrl[:] += session.ctrl_bias
        session.steps_taken = 0
        session.running = False
        session.run_generation += 1
        session.runtime_error = None
        session.guard_triggered = False
        session.last_guard = None
        session.state_revision = 0
        if keyframe is not None or session.experiment_initial_state is None:
            mujoco.mj_forward(m, d)
        return _dump(_state_payload(session, None, precision))


@mcp.tool(
    name="mujoco_step",
    annotations=ToolAnnotations(
        title="Step physics",
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=False,
    ),
)
def mujoco_step(
    session_id: str,
    nsteps: Annotated[
        int, Field(ge=1, le=100000, description="Physics steps to advance; simulated time = nsteps * timestep")
    ] = 1,
    ctrl: CtrlArg = None,
    include: IncludeArg = None,
    precision: PrecisionArg = 5,
) -> str:
    """Advance the simulation. Optionally set actuator controls first; ctrl persists across later steps.

    Returns the post-step state JSON: {session_id, time, steps_taken, qpos, qvel, ctrl, sensors, ...}
    filtered by `include`. Batch steps in one call (e.g. nsteps=500 for 1s at timestep 0.002)
    instead of many single-step calls. Errors and suggests mujoco_reset if the state diverges.
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        if session.running:
            raise ValueError("Session is running. Call mujoco_set_running with running=false before stepping.")
        _require_step_ready(session)
        # Reject invalid output selections before changing controls or time.
        if include is not None and any(k not in ALLOWED_INCLUDE for k in include):
            raise ValueError(f"Unknown include key(s). Allowed: {list(ALLOWED_INCLUDE)}.")
        if ctrl is not None:
            _apply_ctrl(session, ctrl)
        _advance(session, nsteps)
        out = _state_payload(session, include, precision)
        out["steps_taken"] = session.steps_taken
        return _dump(out)


@mcp.tool(
    name="mujoco_get_state",
    annotations=ToolAnnotations(
        title="Read simulation state",
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
def mujoco_get_state(
    session_id: str,
    include: IncludeArg = None,
    precision: PrecisionArg = 5,
) -> str:
    """Read the current state of a session without advancing physics.

    Returns JSON with the requested blocks: qpos/qvel/ctrl (vectors in model order),
    sensors ({name: value}), bodies ({name: {pos, quat}} world-frame), contacts
    ({ncon, listed, contacts: [{geom1, geom2, pos, dist, normal_force}]}, capped at 20).
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        return _dump(_state_payload(session, include, precision))


@mcp.tool(
    name="mujoco_set_state",
    annotations=ToolAnnotations(
        title="Set simulation state",
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
def mujoco_set_state(
    session_id: str,
    qpos: Annotated[
        list[float] | None,
        Field(description="Full generalized positions, length nq; free-joint quaternions must be unit norm"),
    ] = None,
    qvel: Annotated[list[float] | None, Field(description="Full generalized velocities, length nv")] = None,
    ctrl: CtrlArg = None,
    time: Annotated[float | None, Field(description="Override simulation clock (seconds)")] = None,
    precision: PrecisionArg = 5,
) -> str:
    """Overwrite parts of a session's state (qpos, qvel, ctrl, time), then recompute derived quantities.

    Only provided fields change. Runs mj_forward so sensors/body poses reflect the new state
    without advancing time. Returns the resulting state JSON. Useful for setting initial
    conditions or visual replay. Use snapshots, not rounded state views, for exact continuation.
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        m, d = session.model, session.data
        # Validate every requested field before changing any part of the state.
        pending = {}
        if qpos is not None:
            if len(qpos) != m.nq:
                raise ValueError(f"qpos has length {len(qpos)} but nq is {m.nq}.")
            arr = np.asarray(qpos, dtype=float)
            if arr.shape != (m.nq,) or not np.all(np.isfinite(arr)):
                raise ValueError("qpos contains non-finite values.")
            pending["qpos"] = arr
        if qvel is not None:
            if len(qvel) != m.nv:
                raise ValueError(f"qvel has length {len(qvel)} but nv is {m.nv}.")
            arr = np.asarray(qvel, dtype=float)
            if arr.shape != (m.nv,) or not np.all(np.isfinite(arr)):
                raise ValueError("qvel contains non-finite values.")
            pending["qvel"] = arr
        if ctrl is not None:
            pending["ctrl"] = _ctrl_values(session, ctrl)
        if time is not None:
            if not np.isfinite(time):
                raise ValueError("time must be finite")
        for name, values in pending.items():
            getattr(d, name)[:] = values
        if time is not None:
            d.time = float(time)
        session.state_revision += 1
        mujoco.mj_forward(m, d)
        return _dump(_state_payload(session, None, precision))


@mcp.tool(
    name="mujoco_list_sessions",
    annotations=ToolAnnotations(
        title="List sessions",
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
def mujoco_list_sessions() -> str:
    """List all active simulation sessions.

    Returns JSON: {count, sessions: [{session_id, source, time, steps_taken, nq, nu}]}.
    """
    items = []
    for s in REGISTRY.list():
        with s.lock:
            items.append({
                "session_id": s.session_id,
                "source": s.source,
                "time": round(float(s.data.time), 5),
                "steps_taken": s.steps_taken,
                "nq": int(s.model.nq),
                "nu": int(s.model.nu),
                "running": s.running,
                "viewer_open": s.viewer_open,
                "runtime_error": s.runtime_error,
                "guard_triggered": s.guard_triggered,
            })
    return _dump({"count": len(items), "sessions": items})


@mcp.tool(
    name="mujoco_close_session",
    annotations=ToolAnnotations(
        title="Close session",
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=False,
        openWorldHint=False,
    ),
)
def mujoco_close_session(session_id: str) -> str:
    """Close a session and free its model and data. The session_id becomes invalid immediately.

    Returns JSON: {closed, remaining: [session_ids]}.
    """
    REGISTRY.get(session_id)
    VIEWER.close(session_id)
    REGISTRY.close(session_id)
    return _dump({"closed": session_id, "remaining": [s.session_id for s in REGISTRY.list()]})


@mcp.tool(
    annotations=ToolAnnotations(
        title="Open MuJoCo viewer", readOnlyHint=False, destructiveHint=False,
        idempotentHint=True, openWorldHint=False,
    ),
)
def mujoco_open_viewer(session_id: str) -> str:
    """Open a native MuJoCo window sharing this session's model and state.

    Starts paused; call mujoco_step or mujoco_set_running next. One window per
    server: close the current viewer before displaying another session. This
    opens a new controlled window; it does not attach to the standalone DMG app.
    On macOS launch the server via start.sh or mjpython.
    """
    session = REGISTRY.get(session_id)
    VIEWER.open(session)
    with session.lock:
        return _dump(_state_payload(session, None, 5))


@mcp.tool(
    annotations=ToolAnnotations(
        title="Close MuJoCo viewer", readOnlyHint=False, destructiveHint=False,
        idempotentHint=True, openWorldHint=False,
    ),
)
def mujoco_close_viewer(session_id: str) -> str:
    """Close this session's window and pause playback, keeping its state loaded."""
    session = REGISTRY.get(session_id)
    VIEWER.close(session_id)
    with session.lock:
        return _dump(_state_payload(session, None, 5))


@mcp.tool(
    annotations=ToolAnnotations(
        title="Play or pause MuJoCo", readOnlyHint=False, destructiveHint=False,
        idempotentHint=True, openWorldHint=False,
    ),
)
def mujoco_set_running(session_id: str, running: bool, ctrl: CtrlArg = None) -> str:
    """Play/pause the visible session at approximately real-time speed.

    Open a viewer first. Optional ctrl changes persist; this can update controls
    during playback. Pause before deterministic mujoco_step calls. Closing the
    window or resetting pauses playback. Instability pauses automatically and
    appears in runtime_error; call mujoco_reset to recover.
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        if running and not session.viewer_open:
            raise ValueError("Open a viewer first with mujoco_open_viewer.")
        if running and session.runtime_error:
            raise ValueError(f"Call mujoco_reset before playing again: {session.runtime_error}")
        if running:
            _require_step_ready(session)
        if ctrl is not None:
            _apply_ctrl(session, ctrl)
        if session.running != running:
            session.run_generation += 1
        session.running = running
        return _dump(_state_payload(session, None, 5))


@mcp.tool(annotations=ToolAnnotations(
    title="Step with per-step contact force guard", readOnlyHint=False,
    destructiveHint=False, idempotentHint=False, openWorldHint=False,
))
def mujoco_step_guarded(
    session_id: str,
    body_name: str,
    force_limit: Annotated[float, Field(gt=0)],
    nsteps: Annotated[int, Field(ge=1, le=10000)] = 20,
    ctrl: CtrlArg = None,
    record_every: Annotated[int, Field(ge=0, le=10000)] = 0,
) -> str:
    """Advance a paused session, measuring all contacts after every physics step.

    Stops at the first force-limit exceedance. guard.peak_force_N is the maximum
    summed contact load on body_name (including descendants); opposite contact
    forces do not cancel. World-frame resultant force and torque are also returned.
    The guard detects an exceedance, it cannot guarantee zero overshoot. No hard
    real-time or physical safety certification is implied. A tripped session is
    latched until reset or snapshot restore. Optional record_every samples a JSON
    trace every N steps (0 disables; maximum 2000 frames). Initial, terminal and
    trip states are always captured; peak_force_N tracks all steps, not samples.
    Persist returned trace/provenance in the consuming project for replay/evidence.
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        if session.running:
            raise ValueError("Pause the session before guarded stepping")
        _require_step_ready(session)
        if not 1 <= nsteps <= 10000 or not np.isfinite(force_limit) or force_limit <= 0:
            raise ValueError("nsteps must be 1..10000 and force_limit must be finite and positive")
        if not 0 <= record_every <= 10000 or (record_every and 1 + (nsteps + record_every - 1) // record_every > 2000):
            raise ValueError("Trace is limited to 2000 frames; increase record_every")
        contact_wrench(session.model, session.data, body_name)  # Validate before changing ctrl.
        if ctrl is not None:
            _apply_ctrl(session, ctrl)
        trace = []

        def increment():
            session.steps_taken += 1

        def record(wrench, peak):
            frame = _state_payload(session, ["qpos", "qvel", "ctrl", "sensors", "sensors_raw", "bodies"], 9)
            frame.update(steps_taken=session.steps_taken, wrench=wrench, peak_force_N=peak)
            trace.append(frame)

        try:
            guard = guarded_step(session.model, session.data, nsteps, body_name, force_limit,
                                 on_step=increment, on_sample=record if record_every else None,
                                 record_every=record_every)
        except Exception as exc:
            session.runtime_error = str(exc)
            raise
        session.guard_triggered = guard["tripped"]
        session.last_guard = guard
        out = _state_payload(session, ["qpos", "qvel", "ctrl", "sensors"], 9)
        out["guard"] = guard
        out["steps_taken"] = session.steps_taken
        if record_every:
            trace[-1]["guard_triggered"] = session.guard_triggered
            out["trace"] = trace
            out["provenance"] = E.provenance(session)
            out["trace_hash"] = E.digest(trace)
        return _dump(out)


@mcp.tool(annotations=ToolAnnotations(
    title="Read body contact wrench", readOnlyHint=True,
    destructiveHint=False, idempotentHint=True, openWorldHint=False,
))
def mujoco_get_wrench(session_id: str, body_name: str) -> str:
    """Measure ALL external contacts on a non-world body and its descendants.

    Raw resultant force (N) and torque (N m) are in world axes. Torque is about
    the requested body's origin. force_N sums contact magnitudes (opposing forces
    do not cancel). This is contact-only, not a general wrist F/T sensor.
    observed_force_xyz_N adds configured noise; raw force and guard stay unchanged.
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        out = contact_wrench(session.model, session.data, body_name)
        sigma = session.experiment.get("wrench_force_noise_std", 0)
        noise = E.observation_noise(session, f"wrench:{body_name}", 3, sigma)
        out.update(session_id=session_id, time=float(session.data.time), source_type="sim",
                   torque_reference="body origin; world axes", body_name=body_name,
                   observed_force_xyz_N=(np.array(out["force_xyz_N"]) + noise).tolist())
        return _dump(out)


@mcp.tool(annotations=ToolAnnotations(
    title="Configure reproducible experiment", readOnlyHint=False,
    destructiveHint=True, idempotentHint=True, openWorldHint=False,
))
def mujoco_configure_experiment(session_id: str, config: E.ExperimentConfig) -> str:
    """Configure generic trial conditions and reset to the realized seeded start.

    Close viewer first. Supports named geom friction [sliding,torsional,rolling],
    named explicit pair_friction [sliding1,sliding2,torsional,rolling1,rolling2],
    hinge/slide initial joint_offsets and Gaussian joint_noise_std (rad/m), mocap
    body poses (m, wxyz), additive ctrl_bias in actuator input units, and named
    sensor_noise_std in each sensor's units. Noise affects observations only;
    physical state and force guarding remain raw. Missing options return to model
    defaults. Repeating the same config reproduces initial conditions. metadata
    stores caller tags such as trial_id/param_version, without enforcing policy.
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        config = E.ExperimentConfig.model_validate(config)
        E.configure(session, config)
        return _dump({"state": _state_payload(session, None, 9), "provenance": E.provenance(session)})


@mcp.tool(annotations=ToolAnnotations(
    title="Read simulation provenance", readOnlyHint=True,
    destructiveHint=False, idempotentHint=True, openWorldHint=False,
))
def mujoco_get_provenance(session_id: str) -> str:
    """Return compiled-model SHA-256, engine/server versions, code hash and experiment config.

    Source label is always sim. The consuming project supplies its own strategy,
    parameter version and code commit; arbitrary caller tags are metadata only.
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        return _dump(E.provenance(session))


@mcp.tool(annotations=ToolAnnotations(
    title="Get full integration snapshot", readOnlyHint=True,
    destructiveHint=False, idempotentHint=True, openWorldHint=False,
))
def mujoco_get_snapshot(session_id: str) -> str:
    """Get unrounded mjSTATE_INTEGRATION plus step/noise counters and guard status.

    Includes act, warm-start, applied forces, mocap and other integration inputs,
    beyond qpos/qvel. Persist this JSON in your project. Pause before capture.
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        return _dump(E.snapshot(session))


@mcp.tool(annotations=ToolAnnotations(
    title="Restore integration snapshot", readOnlyHint=False,
    destructiveHint=True, idempotentHint=True, openWorldHint=False,
))
def mujoco_restore_snapshot(session_id: str, snapshot: E.Snapshot) -> str:
    """Restore a paused session; requires identical compiled model, config and engine version.

    Restores exact integration state, step/noise counters and guard status. A
    snapshot taken before a force stop clears the latch; a tripped one retains it.
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        E.restore_snapshot(session, E.Snapshot.model_validate(snapshot))
        return _dump(_state_payload(session, None, 9))


def main() -> None:
    parser = argparse.ArgumentParser(prog="mujoco-mcp", description="MuJoCo MCP server")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    startup = parser.add_mutually_exclusive_group()
    startup.add_argument("--sample", choices=_samples(), help="Preload a bundled sample")
    startup.add_argument("--model", help="Preload an MJCF XML or MJB file")
    parser.add_argument("--session-id", default="main", help="Name for the preloaded session")
    parser.add_argument("--viewer", action="store_true", help="Open the preloaded model (default: pendulum)")
    parser.add_argument("--play", action="store_true", help="Start playback (requires --viewer)")
    args = parser.parse_args()
    if args.play and not args.viewer:
        parser.error("--play requires --viewer")
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    if args.transport == "streamable-http":
        mcp.settings.host = args.host
        mcp.settings.port = args.port
    try:
        if args.sample or args.model or args.viewer:
            mujoco_load_model(
                sample=args.sample or ("pendulum" if not args.model else None),
                file_path=args.model,
                session_id=args.session_id,
            )
            if args.viewer:
                mujoco_open_viewer(args.session_id)
                if args.play:
                    mujoco_set_running(args.session_id, True)
            logging.info("Loaded MuJoCo session '%s'", args.session_id)
        mcp.run(transport=args.transport)
    finally:
        VIEWER.close()


if __name__ == "__main__":
    main()
