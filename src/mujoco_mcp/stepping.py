from collections.abc import Callable
from dataclasses import dataclass, field, replace
from time import perf_counter

import mujoco
import numpy as np

from .cancellation import check_cancelled

STATE_SPEC = int(mujoco.mjtState.mjSTATE_INTEGRATION)
MAX_CHUNK = 1000
CHUNK_SECONDS = 0.05
SLEEP_FLAG = int(mujoco.mjtEnableBit.mjENBL_SLEEP)
IPC_FLAG = int(getattr(mujoco.mjtEnableBit, "mjENBL_IPC", 0))
NO_AUTORESET = int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)
FULLY_AWAKE = -(1 + mujoco.mjMINAWAKE)
FROZEN_WHILE_ASLEEP = tuple(name for name in (
    "qacc_smooth", "qfrc_smooth", "act_dot", "sensordata", "subtree_linvel", "subtree_angmom",
    "geom_xpos", "geom_xmat", "geom_xquat",
) if hasattr(mujoco.MjData, name))
FLEX_CONTACT = tuple(name for name in ("flexvert_lambda", "flexvert_conage") if hasattr(mujoco.MjData, name))
ENGINE_ERROR = "engine error"
STEPPED = ("qpos", "qvel")
EVALUATED = (*STEPPED, "qacc")


class NotMeasurable(ValueError):
    pass


@dataclass(frozen=True)
class SleepState:
    tree_asleep: np.ndarray
    frozen: dict[str, np.ndarray]


@dataclass(frozen=True)
class SimState:
    vector: np.ndarray
    sleep: SleepState | None = None
    flex_contact: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class Failure:
    reason: str
    step: int
    time: float
    held: int = 0
    state: SimState | None = None


def can_sleep(model) -> bool:
    return bool(model.opt.enableflags & SLEEP_FLAG) and model.ntree > 0


def sleeping(model, data) -> bool:
    return can_sleep(model) and bool(np.any(data.tree_asleep >= 0))


def _set_sleep(model, data, asleep: np.ndarray) -> None:
    awake = asleep < 0
    body = np.where(model.body_treeid < 0, data.body_awake, awake[model.body_treeid])
    data.tree_asleep[:] = asleep
    data.tree_awake[:] = awake
    data.body_awake[:] = body
    data.ntree_awake = int(awake.sum())
    for name, count, indices in (
        ("body_awake_ind", "nbody_awake", np.flatnonzero(body)),
        ("parent_awake_ind", "nparent_awake", 1 + np.flatnonzero(body[model.body_parentid[1:]])),
        ("dof_awake_ind", "nv_awake", np.flatnonzero(awake[model.dof_treeid])),
    ):
        getattr(data, name)[: indices.size] = indices
        setattr(data, count, int(indices.size))


def state_vector(model, data) -> np.ndarray:
    vector = np.empty(mujoco.mj_stateSize(model, STATE_SPEC))
    mujoco.mj_getState(model, data, vector, STATE_SPEC)
    return vector


def _wake_disturbed(model, data) -> None:
    if sleeping(model, data):
        mujoco.mj_kinematics(model, data)


def renew_awake(model, data, before: np.ndarray) -> None:
    moved = (state_vector(model, data) != before)[1 : 1 + model.nq + model.nv]
    if can_sleep(model) and moved.any():
        data.tree_asleep[data.tree_asleep < 0] = FULLY_AWAKE


def set_time(model, data, time: float) -> None:
    shift = time - data.time
    for kind in ("actuator", "sensor"):
        for start, (samples, _) in zip(getattr(model, f"{kind}_historyadr"), getattr(model, f"{kind}_history")):
            if start >= 0:
                data.history[start + 2 : start + 2 + samples] += shift
    for start, (period, _) in zip(model.sensor_historyadr, model.sensor_interval):
        if start >= 0 and period > 0:
            data.history[start] += shift
    data.time = time


def capture(model, data) -> SimState:
    sleep = None
    if can_sleep(model):
        _wake_disturbed(model, data)
        names = FROZEN_WHILE_ASLEEP if sleeping(model, data) else ()
        sleep = SleepState(data.tree_asleep.copy(), {name: getattr(data, name).flatten() for name in names})
    touching = {name: getattr(data, name).copy() for name in FLEX_CONTACT if getattr(data, name).any()}
    return SimState(state_vector(model, data), sleep, touching)


def _solves_only_in_step(model) -> bool:
    return bool(model.opt.enableflags & IPC_FLAG) or bool(np.any(getattr(model, "flex_ipc", False)))


def _step_and_return(model, data) -> None:
    vector, touching = state_vector(model, data), {name: getattr(data, name).copy() for name in FLEX_CONTACT}
    mujoco.mj_step(model, data)
    mujoco.mj_setState(model, data, vector, STATE_SPEC)
    for name, values in touching.items():
        getattr(data, name)[:] = values


def _forward(model, data) -> int:
    data.flg_energypos = data.flg_energyvel = 0
    if _solves_only_in_step(model):
        _step_and_return(model, data)
    else:
        warmstart = data.qacc_warmstart.copy()
        mujoco.mj_forward(model, data)
        data.qacc_warmstart[:] = warmstart
    return int(np.count_nonzero(data.tree_asleep < 0))


def refresh(model, data) -> None:
    _wake_disturbed(model, data)
    if not sleeping(model, data):
        _forward(model, data)
        return
    asleep, smooth = data.tree_asleep.copy(), data.qacc_smooth.copy()
    before = awake = int(np.count_nonzero(asleep < 0))
    while awake < (found := _forward(model, data)):
        awake = found
    if awake > before:
        _set_sleep(model, data, asleep)
        resting = asleep[model.dof_treeid] >= 0
        data.qacc_smooth[resting] = smooth[resting]


def _load_awake(model, data, vector: np.ndarray) -> None:
    mujoco.mj_resetData(model, data)
    if can_sleep(model):
        _set_sleep(model, data, np.full(model.ntree, FULLY_AWAKE))
    mujoco.mj_setState(model, data, vector, STATE_SPEC)


def restore(model, data, state: SimState) -> None:
    _load_awake(model, data, state.vector)
    for name, values in state.flex_contact.items():
        getattr(data, name)[:] = values
    refresh(model, data)
    if state.sleep is None or not can_sleep(model):
        return
    _set_sleep(model, data, state.sleep.tree_asleep)
    if sleeping(model, data):
        for name, values in state.sleep.frozen.items():
            getattr(data, name).reshape(-1)[:] = values
        refresh(model, data)


def awake_view(model, data, view=None):
    if not sleeping(model, data):
        return data
    view = mujoco.MjData(model) if view is None else view
    _load_awake(model, view, state_vector(model, data))
    reason = attempt(lambda: refresh(model, view), view, 0)
    if reason:
        raise ValueError(f"The contacts of sleeping bodies cannot be evaluated ({reason}). {advice(model, reason)}")
    return view


def warning_counts(data) -> np.ndarray:
    return data.warning.number.copy()


def instability(data, warnings_before, checked) -> str | None:
    raised = np.flatnonzero(warning_counts(data) > warnings_before)
    if raised.size:
        return ", ".join(
            mujoco.mjtWarning(int(i)).name.removeprefix("mjWARN_").lower() for i in raised
        )
    for name in checked:
        if not np.all(np.abs(getattr(data, name)) <= mujoco.mjMAXVAL):
            return f"bad{name}"
    return None


def attempt(action: Callable[[], None], data, warnings_before, checked=EVALUATED) -> str | None:
    try:
        action()
    except NotMeasurable:
        raise
    except ValueError as exc:
        return str(exc)
    except Exception as exc:
        return f"{ENGINE_ERROR}: {exc}"
    return instability(data, warnings_before, checked)


def advice(model, reason: str) -> str:
    reason = reason.lower()
    if "support" in reason or "requires" in reason:
        return "Change the model option that the message names; for sleep, turn the sleep flag off."
    if any(word in reason for word in ("contactfull", "cnstrfull", "memory", "stack", "arena")):
        return (
            f"The model reserves {model.narena / 2**20:.3g} MiB for contacts and constraints: raise it "
            'with <size memory="..."/> in the MJCF, or reduce simultaneous contacts.'
        )
    if "mj_sleep" in reason:
        return "This MuJoCo version cannot let these bodies sleep: turn the sleep flag off, or use a newer version."
    if "inertia" in reason:
        return "Check the model for near-zero masses or inertias."
    return "Use a smaller timestep, smaller controls or gains, or a start without deep overlaps."


def state_warning(model, reason: str | None) -> str | None:
    return reason and f"The engine warns about this state ({reason}). {advice(model, reason)}"


def locate_failure(model, start: SimState, count: int, poll: Callable[[], None]) -> Failure:
    data = mujoco.MjData(model)
    time, held = float(start.vector[0]), None
    reason = attempt(lambda: restore(model, data, start), data, 0)
    if reason:
        return Failure(reason, 0, time)
    warnings = warning_counts(data)
    for index in range(count + 1):
        poll()
        current, time = capture(model, data), float(data.time)
        advance_one, checked = (refresh, EVALUATED) if index == count else (mujoco.mj_step, STEPPED)
        reason = attempt(lambda: advance_one(model, data), data, warnings, checked)
        if reason:
            return Failure(reason, index, time, max(index - 1, 0), held)
        held = current
    return Failure("instability that a replay does not reproduce", count, time, 0, start)


def advance(model, data, nsteps: int, poll: Callable[[], None] = check_cancelled) -> Failure | None:
    warnings = warning_counts(data)
    largest = 1 if model.opt.disableflags & NO_AUTORESET else MAX_CHUNK
    executed, chunk, previous = 0, 1, None
    while True:
        poll()
        count = min(chunk, nsteps - executed)
        final = executed + count == nsteps
        start = capture(model, data)
        began = perf_counter()
        reason = attempt(lambda: mujoco.mj_step(model, data, nstep=count), data, warnings, STEPPED)
        if final and not reason:
            reason = attempt(lambda: refresh(model, data), data, warnings)
        if reason:
            failure = locate_failure(model, start, count, poll)
            if failure.state is None and previous is not None:
                earlier, steps = previous
                executed -= steps
                failure = locate_failure(model, earlier, steps + 1, poll)
            return replace(failure, step=executed + failure.step, held=executed + failure.held)
        executed += count
        if final:
            return None
        previous = start, count
        elapsed = perf_counter() - began
        if elapsed < CHUNK_SECONDS / 2:
            chunk = min(2 * chunk, largest)
        elif elapsed > 2 * CHUNK_SECONDS:
            chunk = max(count // 2, 1)
