"""Generic experiment configuration, provenance and full integration snapshots.

No task FSM, success criterion, incident store, approval logic or statistics
belongs here. Callers own those policies and persist returned JSON themselves.
"""

import functools
import hashlib
import json
import re
from pathlib import Path

import mujoco
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from pydantic.json_schema import SkipJsonSchema

from . import __version__
from .cancellation import check_cancelled
from .friction import friction_notes
from .stepping import (
    FLEX_CONTACT, FROZEN_WHILE_ASLEEP, STATE_SPEC, SimState, SleepState, advice, attempt, can_sleep, capture, refresh,
)

SNAPSHOT_SCHEMA = 2
METADATA_BYTES = 16384
MODEL_HASH_FORMAT = "SHA-256 of the compiled model without asset paths and visual options"
UNIT_NORM_TOLERANCE = 1e-3
UNHASHED = re.compile(
    r"_.*|signature|n?paths|nbuffer|\w+_pathadr|tex_contenttypeadr|vis|extent|center|meanmass|meansize"
)


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    seed: int = Field(default=0, ge=0, le=2**32 - 1, description="Seed for initial joint and observation noise")
    geom_friction: dict[str, list[float]] = Field(
        default_factory=dict,
        description="Geom -> [sliding, torsional, rolling], all nonnegative; torsional counts from condim 4 and "
                    "rolling at condim 6. A contact normally uses the larger value of its two geoms, so set both, "
                    "or a pair_friction")
    pair_friction: dict[str, list[float]] = Field(
        default_factory=dict,
        description="Explicit contact pair -> [sliding1, sliding2, torsional, rolling1, rolling2], all nonnegative")
    joint_offsets: dict[str, float] = Field(
        default_factory=dict, description="Hinge/slide joint -> offset from qpos0, rad/m")
    joint_noise_std: dict[str, float] = Field(
        default_factory=dict,
        description="Hinge/slide joint -> Gaussian initial-position std, rad/m; "
                    "each draw depends only on seed and joint")
    mocap_positions: dict[str, list[float]] = Field(
        default_factory=dict, description="Mocap body -> absolute world position [x,y,z], meters")
    mocap_quaternions: dict[str, list[float]] = Field(
        default_factory=dict, description="Mocap body -> unit world quaternion [w,x,y,z]")
    ctrl_bias: list[float] | None = Field(
        default=None, description="Additive bias, length nu, in actuator input units (before engine clamping)")
    sensor_noise_std: dict[str, float] = Field(
        default_factory=dict, description="Sensor -> Gaussian observation std, in that sensor's units")
    wrench_force_noise_std: float = Field(
        default=0, ge=0, description="Gaussian std (N) per observed wrench force axis; guard always uses raw load")
    metadata: dict[str, str] = Field(
        default_factory=dict,
        description="Caller-owned string tags, e.g. trial_id, code_commit, param_version; at most 16 KiB of UTF-8")


class SavedSleep(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)
    __pydantic_extra__: dict[str, list[float]]
    tree_asleep: list[int]


class Snapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    schema_version: int = 1
    mujoco_version: str
    model_hash: str
    experiment_hash: str
    state_spec: int
    state: list[float]
    sleep: SavedSleep | None = None
    flex_contact: dict[str, list[float]] | None = None
    tree_asleep: SkipJsonSchema[list[int] | None] = None
    steps_taken: int = Field(ge=0)
    state_revision: int = Field(ge=0)
    guard_triggered: bool
    runtime_error: str | None
    checksum: str | None = None


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _without_negative_zero(value):
    if isinstance(value, dict):
        return {key: _without_negative_zero(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_without_negative_zero(item) for item in value]
    return value + 0.0 if isinstance(value, float) else value


def canonical(config: ExperimentConfig) -> dict:
    values = _without_negative_zero(config.model_dump())
    return {**values, "wrench_force_noise_std": values["wrench_force_noise_std"] or 0}


def _config_hashes(config: ExperimentConfig | None) -> set[str]:
    config = config or ExperimentConfig()
    exact, sigma = canonical(config), config.wrench_force_noise_std
    hashes = {
        digest({**values, "wrench_force_noise_std": spelling})
        for values in (exact, config.model_dump()) for spelling in (sigma or 0, float(sigma))
    }
    return hashes | {digest({})} if exact == canonical(ExperimentConfig()) else hashes


def _binary_hash(model) -> str:
    binary = np.zeros(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=binary)
    return hashlib.sha256(binary.tobytes()).hexdigest()


@functools.cache
def _hashed_fields(kind: type) -> list[str]:
    return [name for name, member in sorted(vars(kind).items()) if not (callable(member) or UNHASHED.fullmatch(name))]


def _add_fields(content, struct) -> None:
    for name in _hashed_fields(type(struct)):
        value = getattr(struct, name)
        content.update(name.encode())
        if isinstance(value, np.ndarray):
            content.update(f"{value.dtype.str}{value.shape}".encode())
            content.update(value.tobytes())
        elif isinstance(value, bytes | int | float):
            content.update(repr(value).encode())
        else:
            _add_fields(content, value)


def model_hash(model) -> str:
    content = hashlib.sha256()
    _add_fields(content, model)
    return content.hexdigest()


def _code_hash() -> str:
    code = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        code.update(p.name.encode())
        code.update(p.read_bytes())
    return code.hexdigest()


SERVER_CODE_HASH = _code_hash()


def provenance(session) -> dict:
    return {
        "source_type": "sim", "model_source": session.source,
        "model_hash": model_hash(session.model), "model_hash_format": MODEL_HASH_FORMAT,
        "mujoco_version": mujoco.__version__, "server_version": __version__,
        "server_code_hash": SERVER_CODE_HASH,
        "experiment_hash": digest(session.experiment), "experiment": session.experiment,
    }


def _vector(values, length, label, nonnegative=False):
    arr = np.asarray(values, dtype=float)
    if arr.shape != (length,) or not np.all(np.isfinite(arr)) or (nonnegative and np.any(arr < 0)):
        raise ValueError(f"{label} must contain {length} finite {'nonnegative ' if nonnegative else ''}numbers")
    return arr


def _noise(identity, sigma: float, size=None):
    return np.random.default_rng(int(digest(identity)[:16], 16)).normal(0, sigma, size)


def configure(session, config: ExperimentConfig) -> list[str]:
    """Validate first; apply the whole configuration and reset to its seeded start."""
    m, names = session.model, session.names
    requested, config = config, ExperimentConfig.model_validate(canonical(config))
    if session.running or session.viewer_open:
        raise ValueError("Close the viewer before configuring an experiment; reopen it afterwards")
    size = sum(len(text.encode()) for item in config.metadata.items() for text in item)
    if size > METADATA_BYTES:
        raise ValueError(f"metadata holds {size} bytes of UTF-8; the limit is {METADATA_BYTES}")
    friction = session.base_friction.copy()
    for name, values in config.geom_friction.items():
        friction[names.index("geom", name)] = _vector(values, 3, f"friction for '{name}'", True)
    pair_friction = session.base_pair_friction.copy()
    for name, values in config.pair_friction.items():
        pair_friction[names.index("pair", name)] = _vector(values, 5, f"pair friction for '{name}'", True)
    candidate = mujoco.MjData(m)
    for name in sorted(config.joint_offsets.keys() | config.joint_noise_std.keys()):
        idx = names.index("joint", name)
        if int(m.jnt_type[idx]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            raise ValueError(
                f"Joint offsets/noise support hinge and slide joints only, which '{name}' is not; "
                "use mocap poses or set_state for other joints"
            )
        sigma, offset = config.joint_noise_std.get(name, 0), config.joint_offsets.get(name, 0)
        if sigma < 0:
            raise ValueError(f"joint_noise_std for '{name}' must be nonnegative")
        value = candidate.qpos[m.jnt_qposadr[idx]] + offset + _noise([config.seed, "joint", name], sigma)
        low, high = m.jnt_range[idx]
        if m.jnt_limited[idx] and not low <= value <= high:
            raise ValueError(
                f"Sampled initial position {value} for '{name}' exceeds its joint limits [{low}, {high}]"
            )
        candidate.qpos[m.jnt_qposadr[idx]] = value
    for name in config.mocap_positions.keys() | config.mocap_quaternions.keys():
        mid = int(m.body_mocapid[names.index("body", name)])
        if mid < 0:
            raise ValueError(f"Body '{name}' is not a mocap body")
        if name in config.mocap_positions:
            candidate.mocap_pos[mid] = _vector(config.mocap_positions[name], 3, f"mocap position for '{name}'")
        if name in config.mocap_quaternions:
            quat = _vector(config.mocap_quaternions[name], 4, f"mocap quaternion for '{name}'")
            norm = float(np.linalg.norm(quat))
            if not abs(norm - 1) <= UNIT_NORM_TOLERANCE:
                raise ValueError(f"mocap quaternion for '{name}' has norm {norm:.6g}; it must be 1 (w,x,y,z)")
            candidate.mocap_quat[mid] = quat
    for name, sigma in config.sensor_noise_std.items():
        names.index("sensor", name)
        if sigma < 0:
            raise ValueError(f"sensor_noise_std for '{name}' must be nonnegative")
    bias = np.zeros(m.nu) if config.ctrl_bias is None else _vector(config.ctrl_bias, m.nu, "ctrl_bias")
    candidate.ctrl[:] += bias
    previous = m.geom_friction.copy(), m.pair_friction.copy()
    m.geom_friction[:], m.pair_friction[:] = friction, pair_friction
    try:
        reason = attempt(lambda: refresh(m, candidate), candidate, 0)
        if reason:
            raise ValueError(f"Configured initial state is unstable ({reason}). {advice(m, reason)}")
        notes = friction_notes(m, names, config.geom_friction, config.pair_friction)
        check_cancelled()
    except BaseException:
        m.geom_friction[:], m.pair_friction[:] = previous
        raise
    mujoco.mj_copyData(session.data, m, candidate)
    session.ctrl_bias = bias
    session.config = requested
    session.experiment = canonical(config)
    session.experiment_start = capture(m, candidate)
    session.steps_taken = session.state_revision = 0
    session.guard_triggered = False
    session.runtime_error = session.engine_warning = None
    return notes


def observation_noise(session, channel: str, size: int, sigma: float):
    """Read-only, reproducible noise for a given state and channel (no RNG drift)."""
    identity = [session.experiment.get("seed", 0), session.steps_taken, session.state_revision, channel]
    return _noise(identity, sigma, size)


def _checksum(saved: Snapshot) -> str:
    absent = {"sleep" if "tree_asleep" in saved.model_fields_set else "tree_asleep"}
    if saved.flex_contact is None:
        absent.add("flex_contact")
    return digest(_without_negative_zero(saved.model_dump(exclude={"checksum", *absent})))


def snapshot(session) -> dict:
    if session.running:
        raise ValueError("Pause before taking a snapshot")
    state = capture(session.model, session.data)
    frozen = state.sleep.frozen if state.sleep else {}
    if not all(np.isfinite(values).all() for values in (state.vector, *frozen.values(), *state.flex_contact.values())):
        raise ValueError("The session state is not finite, so it cannot be saved; call mujoco_reset first")
    saved = Snapshot(
        schema_version=SNAPSHOT_SCHEMA, mujoco_version=mujoco.__version__, model_hash=model_hash(session.model),
        experiment_hash=digest(session.experiment), state_spec=STATE_SPEC, state=state.vector.tolist(),
        sleep=state.sleep and SavedSleep(
            tree_asleep=state.sleep.tree_asleep.tolist(), **{name: values.tolist() for name, values in frozen.items()},
        ),
        flex_contact={name: values.tolist() for name, values in state.flex_contact.items()} or None,
        steps_taken=session.steps_taken, state_revision=session.state_revision,
        guard_triggered=session.guard_triggered, runtime_error=session.runtime_error,
    )
    saved.checksum = _checksum(saved)
    return saved.model_dump(exclude={"tree_asleep"} if saved.flex_contact else {"tree_asleep", "flex_contact"})


def _saved_fields(data, block: str, saved: dict[str, list[float]], known: tuple[str, ...]) -> dict[str, np.ndarray]:
    unknown = [name for name in saved if name not in known]
    if unknown:
        raise ValueError(f"Snapshot field {block}.{unknown[0]} is unknown")
    return {name: _vector(values, getattr(data, name).size, f"snapshot {name}") for name, values in saved.items()}


def _saved_state(session, saved: Snapshot) -> SimState:
    if saved.schema_version not in (1, SNAPSHOT_SCHEMA):
        raise ValueError(f"Snapshot schema {saved.schema_version} is not supported by server {__version__}")
    if (saved.schema_version > 1 or saved.checksum) and saved.checksum != _checksum(saved):
        raise ValueError(
            "Snapshot content does not match its checksum, so it was altered or truncated after capture. "
            "Pass the JSON of mujoco_get_snapshot back unchanged."
        )
    if saved.mujoco_version != mujoco.__version__ or saved.state_spec != STATE_SPEC:
        raise ValueError(
            f"Snapshot was taken with MuJoCo {saved.mujoco_version}, but this server runs {mujoco.__version__}; "
            "restore it with the same version."
        )
    if saved.experiment_hash not in _config_hashes(session.config):
        raise ValueError(
            "Snapshot experiment configuration does not match this session. Apply the config it was taken with, "
            "metadata included, using mujoco_configure_experiment, then restore."
        )
    if saved.model_hash != model_hash(session.model) and saved.model_hash != _binary_hash(session.model):
        raise ValueError(
            "Snapshot model does not match this session: the compiled model differs. "
            "Load the model (and assets) it was taken with, set again any physics option that was changed in the "
            "viewer window (there or in the MJCF <option>), then restore."
        )
    model = session.model
    vector = _vector(saved.state, mujoco.mj_stateSize(model, STATE_SPEC), "snapshot state")
    flex_contact = _saved_fields(session.data, "flex_contact", saved.flex_contact or {}, FLEX_CONTACT)
    sleep = saved.sleep or saved.tree_asleep and SavedSleep(tree_asleep=saved.tree_asleep)
    if not sleep or not can_sleep(model):
        return SimState(vector, flex_contact=flex_contact)
    asleep = np.asarray(sleep.tree_asleep, dtype=np.int32)
    resting = np.flatnonzero(asleep >= 0)
    if asleep.shape != (model.ntree,) or not np.array_equal(np.sort(asleep[resting]), resting):
        raise ValueError("Snapshot tree_asleep does not fit this model")
    frozen = _saved_fields(session.data, "sleep", sleep.model_extra, FROZEN_WHILE_ASLEEP)
    return SimState(vector, SleepState(asleep, frozen), flex_contact)


def restore_snapshot(session, saved: Snapshot) -> None:
    if session.running:
        raise ValueError("Pause before restoring a snapshot")
    state = _saved_state(session, saved)
    with session.transaction():
        reason = session.load(state)
        if reason:
            raise ValueError(f"Snapshot produced an unstable state ({reason}). {advice(session.model, reason)}")
        session.steps_taken, session.state_revision = saved.steps_taken, saved.state_revision
        session.guard_triggered, session.runtime_error = saved.guard_triggered, saved.runtime_error
        session.engine_warning = None
        session.run_generation += 1
