"""Generic experiment configuration, provenance and full integration snapshots.

No task FSM, success criterion, incident store, approval logic or statistics
belongs here. Callers own those policies and persist returned JSON themselves.
"""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from . import __version__

STATE_SPEC = int(mujoco.mjtState.mjSTATE_INTEGRATION)


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    seed: int = Field(default=0, ge=0, le=2**32 - 1, description="Seed for initial joint and observation noise")
    geom_friction: dict[str, list[float]] = Field(
        default_factory=dict, description="Named geom -> [sliding, torsional, rolling], all nonnegative")
    pair_friction: dict[str, list[float]] = Field(
        default_factory=dict, description="Named explicit contact pair -> 5 nonnegative friction coefficients")
    joint_offsets: dict[str, float] = Field(
        default_factory=dict, description="Named hinge/slide joint -> offset from qpos0, rad/m")
    joint_noise_std: dict[str, float] = Field(
        default_factory=dict, description="Named hinge/slide joint -> Gaussian initial-position std, rad/m")
    mocap_positions: dict[str, list[float]] = Field(
        default_factory=dict, description="Named mocap body -> absolute world position [x,y,z], meters")
    mocap_quaternions: dict[str, list[float]] = Field(
        default_factory=dict, description="Named mocap body -> unit world quaternion [w,x,y,z]")
    ctrl_bias: list[float] | None = Field(
        default=None, description="Additive bias, length nu, in actuator input units (before engine clamping)")
    sensor_noise_std: dict[str, float] = Field(
        default_factory=dict, description="Named sensor -> Gaussian observation std, in that sensor's units")
    wrench_force_noise_std: float = Field(
        default=0, ge=0, description="Gaussian std (N) per observed wrench force axis; guard always uses raw load")
    metadata: dict[str, str] = Field(
        default_factory=dict, description="Caller-owned string tags, e.g. trial_id, code_commit, param_version")


class Snapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    schema_version: int = 1
    mujoco_version: str
    model_hash: str
    experiment_hash: str
    state_spec: int
    state: list[float]
    steps_taken: int = Field(ge=0)
    state_revision: int = Field(ge=0)
    guard_triggered: bool
    runtime_error: str | None


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def model_hash(model) -> str:
    binary = np.zeros(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=binary)
    return hashlib.sha256(binary.tobytes()).hexdigest()


def provenance(session) -> dict:
    code = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        code.update(p.name.encode())
        code.update(p.read_bytes())
    return {
        "source_type": "sim", "model_source": session.source,
        "model_hash": model_hash(session.model), "model_hash_format": "MuJoCo MJB SHA-256",
        "mujoco_version": mujoco.__version__, "server_version": __version__,
        "server_code_hash": code.hexdigest(),
        "experiment_hash": digest(session.experiment), "experiment": session.experiment,
    }


def integration_state(model, data) -> np.ndarray:
    state = np.zeros(mujoco.mj_stateSize(model, STATE_SPEC))
    mujoco.mj_getState(model, data, state, STATE_SPEC)
    return state


def restore_integration(model, data, state):
    mujoco.mj_setState(model, data, state, STATE_SPEC)
    mujoco.mj_forward(model, data)
    # mj_forward changes warm-start inputs. Restore the exact integration state
    # after refreshing derived quantities to preserve continuation/replay.
    mujoco.mj_setState(model, data, state, STATE_SPEC)


def _id(model, kind, name):
    idx = mujoco.mj_name2id(model, kind, name)
    if idx < 0:
        raise ValueError(f"Unknown {kind.name.removeprefix('mjOBJ_').lower()} '{name}'")
    return idx


def _vector(values, length, label, nonnegative=False):
    arr = np.asarray(values, dtype=float)
    if arr.shape != (length,) or not np.all(np.isfinite(arr)) or (nonnegative and np.any(arr < 0)):
        raise ValueError(f"{label} must contain {length} finite {'nonnegative ' if nonnegative else ''}numbers")
    return arr


def configure(session, config: ExperimentConfig):
    """Validate first; apply the whole configuration and reset to its seeded start."""
    m = session.model
    if session.running or session.viewer_open:
        raise ValueError("Close the viewer before configuring an experiment; reopen it afterwards")
    if len(json.dumps(config.metadata)) > 16384:
        raise ValueError("metadata must be at most 16 KiB")
    friction = session.base_friction.copy()
    for name, values in config.geom_friction.items():
        idx = _id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        friction[idx] = _vector(values, 3, f"friction for '{name}'", True)
    pair_friction = session.base_pair_friction.copy()
    for name, values in config.pair_friction.items():
        idx = _id(m, mujoco.mjtObj.mjOBJ_PAIR, name)
        pair_friction[idx] = _vector(values, 5, f"pair friction for '{name}'", True)
    candidate = mujoco.MjData(m)
    mujoco.mj_resetData(m, candidate)
    rng = np.random.default_rng(config.seed)
    for name in sorted(config.joint_offsets.keys() | config.joint_noise_std.keys()):
        idx = _id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        if int(m.jnt_type[idx]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            raise ValueError("Joint offsets/noise support hinge and slide joints only; use mocap poses or set_state for other joints")
        sigma, offset = config.joint_noise_std.get(name, 0), config.joint_offsets.get(name, 0)
        if not np.isfinite(sigma) or not np.isfinite(offset) or sigma < 0:
            raise ValueError("Joint offset must be finite and noise std must be finite and nonnegative")
        value = candidate.qpos[m.jnt_qposadr[idx]] + offset + rng.normal(0, sigma)
        if m.jnt_limited[idx] and not m.jnt_range[idx, 0] <= value <= m.jnt_range[idx, 1]:
            raise ValueError(f"Sampled initial position for '{name}' exceeds its joint limits")
        candidate.qpos[m.jnt_qposadr[idx]] = value
    for name in config.mocap_positions.keys() | config.mocap_quaternions.keys():
        body = _id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        mid = int(m.body_mocapid[body])
        if mid < 0:
            raise ValueError(f"Body '{name}' is not a mocap body")
        if name in config.mocap_positions:
            candidate.mocap_pos[mid] = _vector(config.mocap_positions[name], 3, "mocap position")
        if name in config.mocap_quaternions:
            quat = _vector(config.mocap_quaternions[name], 4, "mocap quaternion")
            if not np.isclose(np.linalg.norm(quat), 1, atol=1e-6, rtol=0):
                raise ValueError("mocap quaternion must be unit norm (w,x,y,z)")
            candidate.mocap_quat[mid] = quat
    for name, sigma in config.sensor_noise_std.items():
        _id(m, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError("Sensor noise std must be finite and nonnegative")
    bias = np.zeros(m.nu) if config.ctrl_bias is None else _vector(config.ctrl_bias, m.nu, "ctrl_bias")
    candidate.ctrl[:] += bias
    old_friction = m.geom_friction.copy()
    old_pair_friction = m.pair_friction.copy()
    try:
        m.geom_friction[:] = friction
        m.pair_friction[:] = pair_friction
        mujoco.mj_forward(m, candidate)
        state = integration_state(m, candidate)
        if not np.all(np.isfinite(state)) or any(w.number for w in candidate.warning):
            raise ValueError("Configured initial state is unstable")
    except Exception:
        m.geom_friction[:] = old_friction
        m.pair_friction[:] = old_pair_friction
        raise
    mujoco.mj_copyData(session.data, m, candidate)
    session.ctrl_bias = bias
    session.experiment = config.model_dump()
    session.experiment_initial_state = state
    session.steps_taken = session.state_revision = 0
    session.guard_triggered = False
    session.last_guard = session.runtime_error = None


def observation_noise(session, channel: str, size: int, sigma: float):
    """Read-only, reproducible noise for a given state and channel (no RNG drift)."""
    identity = digest([session.experiment.get("seed", 0), session.steps_taken, session.state_revision, channel])
    seed = int(identity[:16], 16)
    return np.random.default_rng(seed).normal(0, sigma, size)


def snapshot(session) -> dict:
    if session.running:
        raise ValueError("Pause before taking a snapshot")
    return Snapshot(
        mujoco_version=mujoco.__version__, model_hash=model_hash(session.model),
        experiment_hash=digest(session.experiment), state_spec=STATE_SPEC,
        state=integration_state(session.model, session.data).tolist(),
        steps_taken=session.steps_taken, state_revision=session.state_revision,
        guard_triggered=session.guard_triggered, runtime_error=session.runtime_error,
    ).model_dump()


def restore_snapshot(session, saved: Snapshot):
    if session.running:
        raise ValueError("Pause before restoring a snapshot")
    if saved.schema_version != 1 or saved.state_spec != STATE_SPEC or saved.mujoco_version != mujoco.__version__:
        raise ValueError("Snapshot schema, state signature or MuJoCo version does not match")
    if saved.model_hash != model_hash(session.model) or saved.experiment_hash != digest(session.experiment):
        raise ValueError("Snapshot model or experiment configuration does not match this session")
    state = _vector(saved.state, mujoco.mj_stateSize(session.model, STATE_SPEC), "snapshot state")
    candidate = mujoco.MjData(session.model)
    restore_integration(session.model, candidate, state)
    if not np.all(np.isfinite(candidate.qpos)) or not np.all(np.isfinite(candidate.qvel)) or any(w.number for w in candidate.warning):
        raise ValueError("Snapshot produced an unstable state")
    mujoco.mj_copyData(session.data, session.model, candidate)
    session.steps_taken, session.state_revision = saved.steps_taken, saved.state_revision
    session.guard_triggered, session.runtime_error = saved.guard_triggered, saved.runtime_error
    session.last_guard = None
    session.run_generation += 1
