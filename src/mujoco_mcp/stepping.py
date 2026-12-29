import mujoco
import numpy as np

CHECK_INTERVAL = 1000


def warning_counts(data) -> np.ndarray:
    return data.warning.number.copy()


def instability(data, warnings_before: np.ndarray) -> str | None:
    raised = np.flatnonzero(warning_counts(data) > warnings_before)
    if raised.size:
        return ", ".join(
            mujoco.mjtWarning(int(i)).name.removeprefix("mjWARN_").lower() for i in raised
        )
    if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
        return "non-finite state"
    return None


def advance(model, data, nsteps: int) -> tuple[int, str | None]:
    before = warning_counts(data)
    executed = 0
    while executed < nsteps:
        chunk = min(CHECK_INTERVAL, nsteps - executed)
        mujoco.mj_step(model, data, nstep=chunk)
        executed += chunk
        reason = instability(data, before)
        if reason:
            return executed, reason
    mujoco.mj_forward(model, data)
    return executed, instability(data, before)
