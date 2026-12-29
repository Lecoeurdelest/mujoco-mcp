import argparse
import base64
import logging
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Literal

import mujoco
import numpy as np
from mcp.types import ImageContent, ToolAnnotations
from pydantic import Field

from . import __version__, transport
from . import experiments as E
from . import payloads as P
from . import render as R
from .calls import Server, clean_text, is_busy
from .cancellation import check_cancelled
from .contact import ContactLoad, guarded_step
from .folders import remove_unused_folder, typed_path
from .framing import FreeCamera
from .rollout import MAX_CANDIDATES, MAX_TOTAL_STEPS, rollout
from .sessions import SessionRegistry, SimSession, check_session_id, session_limit
from .stepping import (
    ENGINE_ERROR, Failure, NotMeasurable, SimState, advance, advice, attempt, capture, refresh, renew_awake,
    set_time, state_vector, state_warning,
)
from .viewer import ViewerController

SAMPLES_DIR = Path(__file__).parent / "samples"
ROLLOUT_INCLUDE = ("qpos", "qvel", "sensors_raw", "bodies", "contacts")
TRACE_INCLUDE = ("qpos", "qvel", "sensors")
MAX_FRAMES = 2000
MAX_REPLY_VALUES = 200_000
WARNING_CODES = re.compile(r"[a-z]+(, [a-z]+)*")
MISSING_FILE = "opening file"

REGISTRY = SessionRegistry()

mcp = Server(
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
        "Use mujoco_rollout to compare many candidate control sequences in one call without changing the session. "
        "Use mujoco_render to see the scene as an image; it needs no viewer. "
        "A failed or cancelled call leaves its session unchanged, except that stepping into an instability "
        "holds the last good state and sets runtime_error. A call that finished before its cancellation arrived "
        "returns its normal result. If a call times out on your side it may still finish: "
        "compare steps_taken from mujoco_get_state before repeating it. "
        "Save provenance, snapshots and returned traces in your own application."
    ),
)
mcp._mcp_server.version = __version__

PrecisionArg = Annotated[int, Field(ge=1, le=12, description="Decimal places for returned floats")]
StateBlock = Literal["qpos", "qvel", "ctrl", "sensors", "sensors_raw", "bodies", "contacts"]
IncludeArg = Annotated[
    list[StateBlock] | None,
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
            "Persists on the session until changed. Values beyond ctrlrange are clamped by the engine "
            "and then reported as clamped_ctrl"
        )
    ),
]
BodyArg = Annotated[str, Field(description="Non-world body name from mujoco_model_info")]


def _samples() -> list[str]:
    return sorted(p.stem for p in SAMPLES_DIR.glob("*.xml"))


def _link_steps(link: Path) -> list[Path]:
    steps = [link]
    while link.is_symlink():
        target = link.parent / os.readlink(link)
        link = target.parent.resolve() / target.name
        if link in steps:
            break
        steps.append(link)
    return steps


def _model_paths(file_path: str) -> list[Path]:
    typed = typed_path(file_path)
    path, link = typed.resolve(), typed.parent.resolve() / typed.name
    given = Path(os.path.normpath(typed.absolute()))
    if given.parent.resolve() != link.parent:
        given = link
    paths = list(dict.fromkeys([given, path, *_link_steps(link)]))
    roots = os.environ.get("MUJOCO_MCP_MODEL_ROOTS")
    if roots:
        allowed = [typed_path(r).resolve() for r in roots.split(os.pathsep) if r]
        paths = [p for p in paths if any((p.parent.resolve() / p.name).is_relative_to(root) for root in allowed)]
        if path not in paths:
            raise ValueError(
                f"Path '{path}' is outside the directories allowed by MUJOCO_MCP_MODEL_ROOTS ({roots})."
            )
    if not path.is_file():
        raise ValueError(
            f"File not found: {path} (paths are resolved on the machine running the server)."
        )
    return paths


def _restore_adhesion(model) -> "mujoco.MjModel":
    if any(np.any(getattr(model, name, False)) for name in ("geom_adhesion", "pair_adhesion")):
        model.flg_adhesion = True
    return model


def _load_text(text: str) -> "mujoco.MjModel":
    name = str(typed_path("model_.xml"))
    return mujoco.MjModel.from_xml_path(name, {name: text.encode()})


def _finds_textures(model) -> bool:
    kept_outside = [first for first, data in zip(model.tex_pathadr, model.tex_adr) if data < 0 <= first]
    return all(os.path.isfile(os.fsdecode(model.paths[first:].split(b"\0", 1)[0])) for first in kept_outside)


def _compile(sample, file_path, xml_string) -> tuple["mujoco.MjModel", str]:
    given = [x for x in (sample, file_path, xml_string) if x]
    if len(given) != 1:
        raise ValueError(
            "Provide exactly one of sample, file_path, xml_string. "
            f"Bundled samples: {', '.join(_samples())}."
        )
    loader, hint, reasons, incomplete = mujoco.MjModel.from_xml_path, "", [], None
    if sample:
        path = SAMPLES_DIR / f"{sample}.xml"
        if not path.is_file():
            raise ValueError(f"Unknown sample '{sample}'. Available: {', '.join(_samples())}.")
        places = [(str(path), f"sample:{sample}", path.parent)]
    elif file_path:
        paths = _model_paths(file_path)
        places = [(str(path), clean_text(str(path)), path.parent) for path in paths]
        if any(path.suffix.lower() == ".mjb" for path in (Path(file_path), *paths)):
            loader = mujoco.MjModel.from_binary_path
            hint = (
                f". An .mjb file loads only in the MuJoCo version that wrote it, and this server runs "
                f"{mujoco.__version__}: load the MJCF .xml instead, or compile the file again."
            )
    else:
        loader, places = _load_text, [(xml_string, "xml_string", typed_path("").absolute())]
    mujoco.mj_setCacheCapacity(mujoco.mj_getCache(), 0)
    for argument, source, _ in places:
        try:
            model = _restore_adhesion(loader(argument))
        except Exception as exc:
            reason = str(exc).strip()
            if MISSING_FILE not in reason:
                reasons = [reason]
                break
            if reason not in reasons:
                reasons.append(reason)
            continue
        if _finds_textures(model):
            return model, source
        incomplete = incomplete or (model, source)
    if incomplete:
        return incomplete
    if MISSING_FILE in reasons[0]:
        folders = dict.fromkeys(str(folder) for _, _, folder in places)
        hint = (
            f" (relative names are resolved from {', then from '.join(folders)}; "
            f"inside an attached model, from that model's folder){hint}"
        )
    raise ValueError(f"Model load failed: {'; '.join(reasons)}{hint}")


def _ctrl_values(session, ctrl, current=None) -> np.ndarray:
    controls, bias = session.controls, session.ctrl_bias
    if not controls.names:
        raise ValueError("Model has no actuators; ctrl cannot be applied.")
    if isinstance(ctrl, dict):
        values = (session.data.ctrl if current is None else current).copy()
        for name, value in ctrl.items():
            index = controls.index(name)
            values[index] = value + bias[index]
    elif len(ctrl) != len(controls.names):
        order = ", ".join(controls.names[:P.MAX_CONTACTS_LISTED])
        more = "" if len(controls.names) <= P.MAX_CONTACTS_LISTED else ", ... (see mujoco_model_info)"
        raise ValueError(
            f"ctrl has {len(ctrl)} value(s) but the model takes {len(controls.names)}, in this order: {order}{more}."
        )
    else:
        values = np.asarray(ctrl, dtype=float) + bias
    if not np.all(np.isfinite(values)):
        raise ValueError("ctrl contains non-finite values")
    return values


def _apply_ctrl(session, ctrl) -> None:
    session.data.ctrl[:] = _ctrl_values(session, ctrl)


def _evaluate(session, subject: str) -> None:
    model, data = session.model, session.data
    reason = attempt(lambda: refresh(model, data), data)
    if reason:
        raise ValueError(f"{subject} cannot be simulated ({reason}), so nothing was changed. {advice(model, reason)}")
    session.engine_warning = None


def _require_paused(session, action: str) -> None:
    if session.running:
        raise ValueError(f"Session is running. Call mujoco_set_running with running=false before {action}.")


def _require_step_ready(session) -> None:
    if session.guard_triggered:
        raise ValueError("Force guard is latched. Call mujoco_reset or restore a pre-stop snapshot before stepping.")
    if session.runtime_error:
        raise ValueError(session.runtime_error)


def _require_forward_time(session) -> None:
    timestep = float(session.model.opt.timestep)
    if not timestep > 0:
        raise ValueError(
            f"Playback needs a timestep above 0, not {timestep:g}. Set it in the viewer window under Physics, "
            "or load a corrected model."
        )


def _remedy(session, reason: str) -> str:
    hint = advice(session.model, reason)
    return "" if hint in reason else f" {hint}"


def _refuse_bad_start(session, failure: Failure | None) -> None:
    if failure and failure.state is None:
        raise ValueError(
            f"Simulation '{session.session_id}' cannot be stepped from this state ({failure.reason.rstrip('.')}), "
            f"so nothing was changed.{_remedy(session, failure.reason)}"
        )


def _hold(session, failure: Failure) -> None:
    where = f"after step {session.steps_taken + failure.step} (t={failure.time:.6g} s)"
    if WARNING_CODES.fullmatch(failure.reason):
        what = f"became unstable ({failure.reason}) {where}"
    else:
        what = f"stopped {where}: {failure.reason.rstrip('.')}"
    session.load(failure.state)
    session.steps_taken += failure.held
    session.engine_warning = None
    session.runtime_error = (
        f"Simulation '{session.session_id}' {what}. It is held at the last good state, after step "
        f"{session.steps_taken} (t={float(failure.state.vector[0]):.6g} s): call mujoco_reset or restore a "
        f"snapshot before stepping.{_remedy(session, failure.reason)}"
    )
    raise ValueError(session.runtime_error)


def _play(session, nsteps: int) -> None:
    _require_step_ready(session)
    before: SimState = capture(session.model, session.data)
    failure = advance(session.model, session.data, nsteps)
    if failure:
        _hold(session, replace(failure, state=failure.state or before))
    session.steps_taken += nsteps
    session.engine_warning = None


VIEWER = ViewerController(_play)


@contextmanager
def _guard_advice():
    try:
        yield
    except NotMeasurable as exc:
        raise ValueError(f"{exc} Nothing was changed: use mujoco_step, or guard a body that no flex touches.") from exc


def _check_reply_size(size: int, items: str, remedy: str) -> None:
    if size > MAX_REPLY_VALUES:
        raise ValueError(
            f"The reply would hold about {size} numbers for {items}; the limit is {MAX_REPLY_VALUES}. {remedy}"
        )


@mcp.session_tool(ToolAnnotations(
    title="Load MuJoCo model", readOnlyHint=False, destructiveHint=False,
    idempotentHint=False, openWorldHint=False,
))
def mujoco_load_model(
    sample: Annotated[
        Literal["arm2", "box_drop", "cartpole", "pendulum"] | None, Field(description="Bundled sample scene")
    ] = None,
    file_path: Annotated[
        str | None,
        Field(
            description=(
                "Path to an MJCF .xml (or a .mjb compiled by this MuJoCo version) on the machine running "
                "this server, e.g. a mujoco_menagerie scene.xml"
            )
        ),
    ] = None,
    xml_string: Annotated[str | None, Field(description="Raw MJCF XML document")] = None,
    session_id: Annotated[
        str | None,
        Field(description="Explicit session id (letters, digits, '_', '-', '.'); auto-generated when omitted"),
    ] = None,
) -> dict:
    """Load a MuJoCo model into a new simulation session. Provide exactly ONE of sample | file_path | xml_string.

    Returns JSON: {session_id, source, nq, nv, nu, nsensor, nkey, timestep,
    joints: [names], actuators: [names], sensors: [names], keyframes: [names]}.
    The name arrays define the element order of qpos/qvel/ctrl vectors used by every other tool;
    ctrl_names is added when some actuator takes several inputs or none. engine_warning appears when
    the start state itself is unstable. Next: mujoco_step to advance physics, mujoco_get_state to read,
    mujoco_model_info for ranges/types.
    """
    with REGISTRY.reserve(session_id) as name:
        model, source = _compile(sample, file_path, xml_string)
        if not np.isfinite(model.opt.timestep):
            raise ValueError(f"The model's timestep is {model.opt.timestep}; it must be a finite number of seconds.")
        check_cancelled()
        session = SimSession(name, model, mujoco.MjData(model), source)
        reason = attempt(lambda: refresh(model, session.data), session.data)
        if reason and reason.startswith(ENGINE_ERROR):
            raise ValueError(f"Model start state cannot be simulated ({reason}). {advice(model, reason)}")
        session.engine_warning = state_warning(model, reason)
        summary = P.load_summary(session)
        check_cancelled()
        REGISTRY.add(session)
    return summary


@mcp.session_tool(ToolAnnotations(
    title="Inspect model structure", readOnlyHint=True, destructiveHint=False,
    idempotentHint=True, openWorldHint=False,
))
def mujoco_model_info(session_id: str) -> dict:
    """Structure of a loaded model. Use before choosing ctrl values or interpreting qpos/qvel.

    Returns sizes, options, joints (qpos_adr, dof_adr), actuators, sensors, bodies, geoms, contact_pairs,
    mocap_bodies, cameras and keyframes.
    An actuator applies gear*force to its target; length and velocity are the target's times gear.
    Where gain is given, force = gain*u + bias[0] + bias[1]*length + bias[2]*velocity (a list gain is built
    like bias); u is ctrl or, with dynamics, its integral or filtered value (timeconst in s, limits actrange).
    ctrl of a position or velocity servo (kp, kv) is the setpoint of that length or velocity, of a muscle its
    excitation 0..1, of a damper a factor (force = -kv*velocity*ctrl). input names what ctrl is, ctrl_inputs
    each of several controls. delay: seconds until ctrl acts. disabled: ctrl has no effect.
    actuatorfrcrange limits a joint's total actuator force after gear, tendon_actuatorfrcrange that of a tendon
    before forcerange and gear.
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        return P.model_info(session)


@mcp.session_tool(ToolAnnotations(
    title="Reset simulation", readOnlyHint=False, destructiveHint=False,
    idempotentHint=True, openWorldHint=False,
))
def mujoco_reset(
    session_id: str,
    keyframe: Annotated[
        str | int | None,
        Field(description="Keyframe name or index; omit for the configured experiment start, or model default"),
    ] = None,
    precision: PrecisionArg = 5,
) -> dict:
    """Reset a session to its initial state (or a named keyframe) and zero the step counter.

    Without a keyframe, restores the configured seeded start (if any), else model defaults.
    Clears force guard and runtime errors. Identical full states and control sequences
    reproduce trajectories with the same model, engine and stepping schedule.
    Returns the post-reset state JSON (same shape as mujoco_get_state).
    """
    session = REGISTRY.get(session_id)
    with session.lock, session.transaction():
        model, data = session.model, session.data
        reason = None
        if keyframe is not None:
            if isinstance(keyframe, str):
                keyframe = session.names.index("key", keyframe)
            elif not 0 <= keyframe < model.nkey:
                raise ValueError(f"Keyframe index {keyframe} out of range; model has {model.nkey} keyframe(s).")
            mujoco.mj_resetDataKeyframe(model, data, keyframe)
            data.time = 0.0
            set_time(model, data, float(model.key_time[keyframe]))
            data.ctrl[:] += session.ctrl_bias
            _evaluate(session, "This keyframe")
        elif session.experiment_start is not None:
            reason = session.load(session.experiment_start)
        else:
            mujoco.mj_resetData(model, data)
            reason = attempt(lambda: refresh(model, data), data)
        session.engine_warning = state_warning(model, reason)
        session.steps_taken = session.state_revision = 0
        session.running = session.guard_triggered = False
        session.run_generation += 1
        session.runtime_error = None
        return P.state_payload(session, None, precision)


@mcp.session_tool(ToolAnnotations(
    title="Step physics", readOnlyHint=False, destructiveHint=False,
    idempotentHint=False, openWorldHint=False,
))
def mujoco_step(
    session_id: str,
    nsteps: Annotated[
        int, Field(ge=1, le=100000, description="Physics steps to advance; simulated time = nsteps * timestep")
    ] = 1,
    ctrl: CtrlArg = None,
    include: IncludeArg = None,
    precision: PrecisionArg = 5,
) -> dict:
    """Advance the simulation. Optionally set actuator controls first; ctrl persists across later steps.

    Returns the post-step state JSON: {session_id, time, steps_taken, qpos, qvel, ctrl, sensors, ...}
    filtered by `include`. Batch steps in one call (e.g. nsteps=500 for 1s at timestep 0.002)
    instead of many single-step calls. If the state diverges, the error names the failing step, the
    session is held at the last good state, and stepping needs mujoco_reset or a snapshot first.
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        _require_paused(session, "stepping")
        _require_step_ready(session)
        P.check_blocks(include)
        with session.transaction():
            if ctrl is not None:
                _apply_ctrl(session, ctrl)
            failure = advance(session.model, session.data, nsteps)
            _refuse_bad_start(session, failure)
            if failure is None:
                session.steps_taken += nsteps
                session.engine_warning = None
                return P.state_payload(session, include, precision)
        _hold(session, failure)


@mcp.session_tool(ToolAnnotations(
    title="Read simulation state", readOnlyHint=True, destructiveHint=False,
    idempotentHint=True, openWorldHint=False,
))
def mujoco_get_state(
    session_id: str,
    include: IncludeArg = None,
    precision: PrecisionArg = 5,
) -> dict:
    """Read the current state of a session without advancing physics.

    Returns JSON: {session_id, time, steps_taken, running, viewer_open, runtime_error, guard_triggered}
    plus the requested blocks: qpos/qvel/ctrl (vectors in model order), sensors ({name: value}),
    sensors_raw (without configured noise), bodies ({name: {pos, quat}} world-frame), contacts
    ({ncon, listed, contacts: [{geom1, geom2, pos, dist, normal_force}]}, capped at 20).
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        return P.state_payload(session, include, precision)


@mcp.session_tool(ToolAnnotations(
    title="Set simulation state", readOnlyHint=False, destructiveHint=False,
    idempotentHint=True, openWorldHint=False,
))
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
) -> dict:
    """Overwrite parts of a session's state (qpos, qvel, ctrl, time), then recompute derived quantities.

    Only provided fields change. Runs mj_forward so sensors/body poses reflect the new state
    without advancing time. Returns the resulting state JSON; a state the engine cannot simulate is
    refused. Useful for setting initial conditions or visual replay. Use snapshots, not rounded state
    views, for exact continuation.
    """
    session = REGISTRY.get(session_id)
    with session.lock, session.transaction():
        model, data = session.model, session.data
        before = state_vector(model, data)
        for name, values, count in (("qpos", qpos, "nq"), ("qvel", qvel, "nv")):
            if values is None:
                continue
            if len(values) != getattr(model, count):
                raise ValueError(f"{name} has length {len(values)} but {count} is {getattr(model, count)}.")
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{name} contains non-finite values.")
            getattr(data, name)[:] = values
        if ctrl is not None:
            _apply_ctrl(session, ctrl)
        if time is not None:
            if not np.isfinite(time):
                raise ValueError("time must be finite")
            set_time(model, data, float(time))
        renew_awake(model, data, before)
        _evaluate(session, "This state")
        session.state_revision += 1
        return P.state_payload(session, None, precision)


@mcp.session_tool(ToolAnnotations(
    title="List sessions", readOnlyHint=True, destructiveHint=False,
    idempotentHint=True, openWorldHint=False,
))
def mujoco_list_sessions() -> dict:
    """List all active simulation sessions.

    Returns JSON: {count, sessions: [{session_id, source, time, steps_taken, nq, nu, running,
    viewer_open, busy, runtime_error, guard_triggered}]}. busy means a call on that session has not
    finished, so its time and steps_taken may still change.
    """
    sessions = [
        {
            "session_id": s.session_id,
            "source": s.source,
            "time": P.rounded(s.data.time, 5),
            "steps_taken": s.steps_taken,
            "nq": int(s.model.nq),
            "nu": int(s.model.nu),
            "running": s.running,
            "viewer_open": s.viewer_open,
            "busy": is_busy(s.session_id),
            **P.health(s),
        }
        for s in REGISTRY.list()
    ]
    return {"count": len(sessions), "sessions": sessions}


@mcp.session_tool(ToolAnnotations(
    title="Close session", readOnlyHint=False, destructiveHint=True,
    idempotentHint=False, openWorldHint=False,
))
def mujoco_close_session(session_id: str) -> dict:
    """Close a session and free its model and data. The session_id becomes invalid immediately.

    Returns JSON: {closed, remaining: [session_ids]}.
    """
    REGISTRY.get(session_id)
    VIEWER.close(session_id)
    REGISTRY.close(session_id)
    VIEWER.close(session_id)
    return {"closed": session_id, "remaining": [s.session_id for s in REGISTRY.list()]}


@mcp.session_tool(ToolAnnotations(
    title="Open MuJoCo viewer", readOnlyHint=False, destructiveHint=False,
    idempotentHint=True, openWorldHint=False,
))
def mujoco_open_viewer(session_id: str) -> dict:
    """Open a native MuJoCo window sharing this session's model and state.

    Starts paused; call mujoco_step or mujoco_set_running next. One window per
    server: close the current viewer before displaying another session. This
    opens a new controlled window; it does not attach to the standalone DMG app.
    Needs a desktop session on the server's machine; without one use mujoco_render.
    On macOS launch the server via start.sh or mjpython.
    """
    session = REGISTRY.get(session_id)
    VIEWER.open(session)
    if all(s is not session for s in REGISTRY.list()):
        VIEWER.close(session_id)
        raise ValueError(f"Session '{session_id}' was closed while its viewer was opening.")
    with session.lock:
        return P.state_payload(session, None, 5)


@mcp.session_tool(ToolAnnotations(
    title="Close MuJoCo viewer", readOnlyHint=False, destructiveHint=False,
    idempotentHint=True, openWorldHint=False,
))
def mujoco_close_viewer(session_id: str) -> dict:
    """Close this session's window and pause playback, keeping its state loaded."""
    session = REGISTRY.get(session_id)
    VIEWER.close(session_id)
    with session.lock:
        return P.state_payload(session, None, 5)


@mcp.session_tool(ToolAnnotations(
    title="Play or pause MuJoCo", readOnlyHint=False, destructiveHint=False,
    idempotentHint=True, openWorldHint=False,
))
def mujoco_set_running(session_id: str, running: bool, ctrl: CtrlArg = None) -> dict:
    """Play/pause the visible session at approximately real-time speed.

    Open a viewer first. Optional ctrl changes persist; this can update controls
    during playback. Pause before deterministic mujoco_step calls. Closing the
    window or resetting pauses playback. Instability pauses automatically and
    appears in runtime_error; call mujoco_reset to recover.
    """
    session = REGISTRY.get(session_id)
    with session.lock, session.transaction():
        if running and not session.viewer_open:
            raise ValueError("Open a viewer first with mujoco_open_viewer.")
        if running:
            _require_step_ready(session)
            _require_forward_time(session)
        if ctrl is not None:
            _apply_ctrl(session, ctrl)
            _evaluate(session, "This state")
        if session.running != running:
            session.run_generation += 1
        session.running = running
        return P.state_payload(session, None, 5)


@mcp.session_tool(ToolAnnotations(
    title="Step with per-step contact force guard", readOnlyHint=False, destructiveHint=False,
    idempotentHint=False, openWorldHint=False,
))
def mujoco_step_guarded(
    session_id: str,
    body_name: BodyArg,
    force_limit: Annotated[float, Field(gt=0, description="Stop threshold on the summed contact load, N")],
    nsteps: Annotated[int, Field(ge=1, le=10000)] = 20,
    ctrl: CtrlArg = None,
    record_every: Annotated[
        int, Field(ge=0, le=10000, description="Record a trace frame every N steps; 0 returns no trace")
    ] = 0,
    trace_include: Annotated[
        list[StateBlock] | None,
        Field(description="State blocks in each trace frame (default: qpos, qvel, sensors); fewer blocks "
                          "make a shorter reply"),
    ] = None,
    precision: PrecisionArg = 9,
) -> dict:
    """Advance a paused session, measuring all contacts after every physics step.

    Stops at the first force-limit exceedance. guard.peak_force_N is the maximum
    summed contact load on body_name (including descendants); opposite contact
    forces do not cancel. World-frame resultant force and torque are also returned.
    The guard detects an exceedance, it cannot guarantee zero overshoot. No hard
    real-time or physical safety certification is implied. A tripped session is
    latched until reset or snapshot restore. With record_every the reply adds trace
    (frames of {time, steps_taken, wrench, peak_force_N, guard_triggered} plus trace_include
    blocks), trace_hash and provenance. Initial, terminal and trip states are always
    captured (maximum 2000 frames); peak_force_N tracks all steps, not samples.
    Persist returned trace/provenance in the consuming project for replay/evidence.
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        _require_paused(session, "guarded stepping")
        _require_step_ready(session)
        if not 1 <= nsteps <= 10000 or not np.isfinite(force_limit) or force_limit <= 0:
            raise ValueError("nsteps must be 1..10000 and force_limit must be finite and positive")
        if not 0 <= record_every <= 10000:
            raise ValueError("record_every must be 0..10000")
        blocks = P.check_blocks(trace_include, default=TRACE_INCLUDE)
        frames = 1 + (nsteps + record_every - 1) // record_every if record_every else 0
        if frames > MAX_FRAMES:
            raise ValueError(f"Trace is limited to {MAX_FRAMES} frames, not {frames}; increase record_every")
        shorten = "Nothing was changed. Increase record_every, lower nsteps, or choose fewer blocks with trace_include."
        load = ContactLoad(session.model, session.names, body_name)
        trace, first, fixed, listed = [], session.steps_taken, 0, 0

        def record(wrench, peak, executed):
            nonlocal fixed, listed
            session.steps_taken = first + executed
            trace.append({
                "time": P.rounded(session.data.time, precision),
                "steps_taken": session.steps_taken,
                **P.measurements(session, session.data, blocks, precision),
                "wrench": wrench, "peak_force_N": peak, "guard_triggered": peak > force_limit,
            })
            contacts = P.contact_numbers(trace[-1])
            fixed = fixed or P.count_numbers(trace[-1]) - contacts
            listed += contacts
            _check_reply_size(frames * fixed + listed, f"{frames} frames", shorten)

        with _guard_advice(), session.transaction():
            if ctrl is not None:
                _apply_ctrl(session, ctrl)
            _evaluate(session, "This state")
            guard, failure = guarded_step(
                session.model, session.data, nsteps, load, force_limit,
                on_sample=record if record_every else None, record_every=record_every,
            )
            _refuse_bad_start(session, failure)
            session.steps_taken = first
            if failure is None:
                session.steps_taken += guard["executed_steps"]
                session.guard_triggered = guard["tripped"]
                session.engine_warning = None
                out = {**P.state_payload(session, None, precision), "guard": guard}
                if record_every:
                    out.update(trace=trace, trace_hash=E.digest(trace), provenance=E.provenance(session))
                return out
        _hold(session, failure)


@mcp.session_tool(ToolAnnotations(
    title="Read body contact wrench", readOnlyHint=True, destructiveHint=False,
    idempotentHint=True, openWorldHint=False,
))
def mujoco_get_wrench(session_id: str, body_name: BodyArg) -> dict:
    """Measure ALL external contacts on a non-world body and its descendants.

    Raw resultant force (N) and torque (N m) are in world axes. Torque is about
    the requested body's origin. force_N sums contact magnitudes (opposing forces
    do not cancel). This is contact-only, not a general wrist F/T sensor.
    observed_force_xyz_N adds configured noise; raw force and guard stay unchanged.
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        wrench = ContactLoad(session.model, session.names, body_name).measure(session.data)
        sigma = session.experiment.get("wrench_force_noise_std", 0)
        noise = E.observation_noise(session, f"wrench:{body_name}", 3, sigma)
        return {
            **wrench, "session_id": session_id, "time": P.rounded(session.data.time, 12),
            "steps_taken": session.steps_taken, "source_type": "sim",
            "torque_reference": "body origin; world axes", "body_name": body_name,
            "observed_force_xyz_N": (np.array(wrench["force_xyz_N"]) + noise).tolist(),
            **P.health(session),
        }


@mcp.session_tool(ToolAnnotations(
    title="Configure reproducible experiment", readOnlyHint=False, destructiveHint=True,
    idempotentHint=True, openWorldHint=False,
))
def mujoco_configure_experiment(session_id: str, config: E.ExperimentConfig) -> dict:
    """Configure generic trial conditions and reset to the realized seeded start.

    Close viewer first. Supports named geom friction [sliding,torsional,rolling],
    named explicit pair_friction [sliding1,sliding2,torsional,rolling1,rolling2],
    hinge/slide initial joint_offsets and Gaussian joint_noise_std (rad/m), mocap
    body poses (m, wxyz), additive ctrl_bias in actuator input units, and named
    sensor_noise_std in each sensor's units. Noise affects observations only;
    physical state and force guarding remain raw. Missing options return to model
    defaults. Repeating the same config reproduces initial conditions. metadata
    stores caller tags such as trial_id/param_version, without enforcing policy.
    Returns {state, provenance}; notes lists requested frictions that have no effect on
    some contacts and why, e.g. the other geom's larger or higher-priority value wins.
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        notes = E.configure(session, E.ExperimentConfig.model_validate(config))
        out = {"state": P.state_payload(session, None, 9), "provenance": E.provenance(session)}
        return {**out, "notes": notes} if notes else out


@mcp.session_tool(ToolAnnotations(
    title="Read simulation provenance", readOnlyHint=True, destructiveHint=False,
    idempotentHint=True, openWorldHint=False,
))
def mujoco_get_provenance(session_id: str) -> dict:
    """Return compiled-model SHA-256, engine/server versions, code hash and experiment config.

    Source label is always sim. The consuming project supplies its own strategy,
    parameter version and code commit; arbitrary caller tags are metadata only.
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        return E.provenance(session)


@mcp.session_tool(ToolAnnotations(
    title="Get full integration snapshot", readOnlyHint=True, destructiveHint=False,
    idempotentHint=True, openWorldHint=False,
))
def mujoco_get_snapshot(session_id: str) -> dict:
    """Get unrounded mjSTATE_INTEGRATION plus step/noise counters, guard status and a checksum.

    Includes act, warm-start, applied forces, mocap, sleeping bodies and other integration
    inputs, beyond qpos/qvel. Persist this JSON unchanged in your project. Pause before capture.
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        return E.snapshot(session)


@mcp.session_tool(ToolAnnotations(
    title="Restore integration snapshot", readOnlyHint=False, destructiveHint=True,
    idempotentHint=True, openWorldHint=False,
))
def mujoco_restore_snapshot(session_id: str, snapshot: E.Snapshot) -> dict:
    """Restore a paused session; requires identical compiled model, config and engine version.

    Restores exact integration state, step/noise counters and guard status. A
    snapshot taken before a force stop clears the latch; a tripped one retains it.
    A snapshot whose content no longer matches its checksum is refused.
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        E.restore_snapshot(session, E.Snapshot.model_validate(snapshot))
        return P.state_payload(session, None, 9)


@mcp.session_tool(ToolAnnotations(
    title="Compare candidate controls", readOnlyHint=True, destructiveHint=False,
    idempotentHint=True, openWorldHint=False,
))
def mujoco_rollout(
    session_id: str,
    candidates: Annotated[
        list[list[list[float] | dict[str, float]]],
        Field(min_length=1, max_length=MAX_CANDIDATES, description=(
            "Control sequences to compare. Each is a list of segments; each segment is a full ctrl "
            "vector or {actuator_name: value}, where unnamed actuators keep the previous segment's value. "
            "Example for one actuator, two candidates, the first with two segments: [[[0.1],[0.2]],[[0.3]]]"
        )),
    ],
    hold_steps: Annotated[int, Field(ge=1, le=100000, description="Physics steps each segment is held")] = 50,
    include: Annotated[
        list[Literal["qpos", "qvel", "sensors_raw", "bodies", "contacts"]] | None,
        Field(description="Final-state blocks per candidate (default: qpos, qvel, sensors_raw)"),
    ] = None,
    precision: PrecisionArg = 5,
) -> dict:
    """Simulate many control sequences in parallel from the current state, leaving the session unchanged.

    Use for planning, tuning and what-if questions instead of step/restore loops, then apply the
    chosen sequence with mujoco_step. Each result equals calling mujoco_step(nsteps=hold_steps) once
    per segment. Sensors are noise-free and no force limit applies: execute contact-sensitive
    choices with mujoco_step_guarded.
    Returns {start_time, hold_steps, results: [{index, executed_steps, diverged: reason|null, time, ...}]};
    a diverged candidate reports diverged_at (simulation time) and no state. clamped_segments lists
    segments whose ctrl the engine clamps to ctrlrange.
    """
    session = REGISTRY.get(session_id)
    with session.lock:
        _require_paused(session, "a rollout")
        _require_step_ready(session)
        blocks = P.check_blocks(include, ROLLOUT_INCLUDE, ("qpos", "qvel", "sensors_raw"))
        if not 1 <= len(candidates) <= MAX_CANDIDATES or not all(candidates) or hold_steps < 1:
            raise ValueError(f"Provide 1..{MAX_CANDIDATES} non-empty candidates and a positive hold_steps")
        total = hold_steps * sum(len(c) for c in candidates)
        if total > MAX_TOTAL_STEPS:
            raise ValueError(f"Rollout needs {total} physics steps; the limit is {MAX_TOTAL_STEPS}")
        sequences = []
        for candidate in candidates:
            current, sequence = session.data.ctrl, []
            for segment in candidate:
                current = _ctrl_values(session, segment, current)
                sequence.append(current)
            sequences.append(sequence)
        clamped = [
            [i for i, ctrl in enumerate(sequence) if session.controls.clamped(ctrl) is not None]
            for sequence in sequences
        ]

        def summarize(data, included=blocks):
            return {"time": P.rounded(data.time, precision), **P.measurements(session, data, included, precision)}

        def check_size(size):
            shorten = "Send fewer candidates or choose fewer include blocks."
            _check_reply_size(size, f"{len(candidates)} candidates", shorten)

        now = summarize(session.data, [block for block in blocks if block != "contacts"])
        expected = {"index": 0, "executed_steps": 0, **now}
        check_size(len(candidates) * P.count_numbers(expected) + P.count_numbers(clamped))
        results = rollout(session.model, session.data, sequences, hold_steps, summarize)
        for result, segments in zip(results, clamped):
            if segments:
                result["clamped_segments"] = segments
        check_size(P.count_numbers(results))
        return {"session_id": session_id, "start_time": P.rounded(session.data.time, precision),
                "hold_steps": hold_steps, "results": results}


@mcp.session_tool(ToolAnnotations(
    title="Render scene image", readOnlyHint=True, destructiveHint=False,
    idempotentHint=True, openWorldHint=False,
))
def mujoco_render(
    session_id: str,
    camera: Annotated[
        str | None, Field(description="Model camera name from mujoco_model_info; omit for a free camera")
    ] = None,
    width: Annotated[int, Field(ge=16, le=1920)] = 640,
    height: Annotated[int, Field(ge=16, le=1080)] = 480,
    azimuth: Annotated[float | None, Field(description="Free camera azimuth, degrees")] = None,
    elevation: Annotated[float | None, Field(description="Free camera elevation, degrees; negative looks down")] = None,
    distance: Annotated[float | None, Field(
        gt=0, description="Free camera distance to lookat, meters; sets the zoom if the model is orthographic"
    )] = None,
    lookat: Annotated[
        list[float] | None, Field(min_length=3, max_length=3, description="Free camera target [x,y,z], meters")
    ] = None,
    show_contacts: Annotated[
        bool, Field(description="Overlay contact points and force arrows, drawn through translucent bodies")
    ] = False,
) -> tuple[dict, ImageContent]:
    """Render the current state offscreen and return a PNG image. No viewer or display is required.

    Use to check scene layout, robot pose or contacts visually; read numbers from mujoco_get_state.
    The free camera frames the model and follows its moving bodies unless distance or lookat is given.
    The JSON block returns the view used (azimuth, elevation, distance, lookat) for the next call,
    out_of_view (bodies too far away to frame), and with show_contacts the drawn arrow length in m per N.
    Geom groups 3 to 5, often collision shapes, are not drawn.
    """
    session = REGISTRY.get(session_id)
    orbit = {"azimuth": azimuth, "elevation": elevation, "distance": distance, "lookat": lookat}
    if any(v is not None and not np.all(np.isfinite(v)) for v in orbit.values()):
        raise ValueError("Free camera parameters must be finite")
    with session.lock:
        if camera is None:
            view = FreeCamera(session.model, **orbit)
        elif any(v is not None for v in orbit.values()):
            raise ValueError("azimuth, elevation, distance and lookat apply only when camera is omitted")
        else:
            view = session.names.index("camera", camera)
        png, details = R.render(session.model, session.data, session.names, view, width, height, show_contacts)
        meta = {
            "session_id": session_id, "time": P.rounded(session.data.time, 5), "steps_taken": session.steps_taken,
            "camera": camera or "free", "width": width, "height": height, **details, **P.health(session),
        }
    return meta, ImageContent(type="image", data=base64.b64encode(png).decode(), mimeType="image/png")


def _port(text: str) -> int:
    if not re.fullmatch(r"[0-9]{1,5}", text) or int(text) > 65535:
        raise argparse.ArgumentTypeError(f"'{text}' must be a whole number from 0 to 65535")
    return int(text)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="mujoco-mcp", description="MuJoCo MCP server")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--host", help="HTTP listen address (default: 127.0.0.1)")
    parser.add_argument("--port", type=_port, help="HTTP port (default: 8000)")
    parser.add_argument("--allowed-host", action="append", type=transport.host_name, metavar="NAME",
                        help="Extra Host/Origin name accepted over HTTP, without port (repeatable)")
    startup = parser.add_mutually_exclusive_group()
    startup.add_argument("--sample", choices=_samples(), help="Preload a bundled sample")
    startup.add_argument("--model", help="Preload an MJCF XML or MJB file")
    parser.add_argument("--session-id", help="Name for the preloaded session (default: main)")
    parser.add_argument("--viewer", action="store_true", help="Open the preloaded model (default: pendulum)")
    parser.add_argument("--play", action="store_true", help="Start playback (requires --viewer)")
    args = parser.parse_args()
    http_only = {"--host": args.host, "--port": args.port, "--allowed-host": args.allowed_host}
    unused = [flag for flag, value in http_only.items() if value is not None]
    if unused and args.transport != "streamable-http":
        parser.error(f"{', '.join(unused)}: only used with --transport streamable-http")
    if args.play and not args.viewer:
        parser.error("--play requires --viewer")
    if args.session_id is not None and not (args.sample or args.model or args.viewer):
        parser.error("--session-id: only used with --sample, --model or --viewer")
    for flag, value in {"--model": args.model, "--session-id": args.session_id, "--host": args.host}.items():
        if value is not None and not value.strip():
            parser.error(f"{flag}: the value is empty")
    args.session_id = args.session_id or "main"
    args.host = args.host or "127.0.0.1"
    args.port = 8000 if args.port is None else args.port
    try:
        session_limit()
        check_session_id(args.session_id)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def _preload(args) -> None:
    mujoco_load_model(
        sample=args.sample or (None if args.model else "pendulum"), file_path=args.model, session_id=args.session_id,
    )
    if args.viewer:
        mujoco_open_viewer(args.session_id)
        if args.play:
            mujoco_set_running(args.session_id, True)
    logging.info("Loaded MuJoCo session '%s'", args.session_id)


def _shut_down() -> None:
    VIEWER.close()
    remove_unused_folder()


def main() -> None:
    args = _arguments()
    logging.basicConfig(
        stream=sys.stderr, level=logging.INFO, force=True,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    transport.stop_on_interrupt()
    code = 1
    stdio = args.transport == "stdio"
    try:
        messages = transport.claim_stdout() if stdio else None
        if args.sample or args.model or args.viewer:
            _preload(args)
        if stdio:
            transport.run_stdio(mcp, messages)
        else:
            transport.run_http(mcp, args.host, args.port, args.allowed_host or [])
        code = 0
    except ValueError as exc:
        logging.error("%s", exc)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    except Exception:
        logging.exception("Server stopped")
    finally:
        transport.leave(_shut_down, code)


if __name__ == "__main__":
    main()
