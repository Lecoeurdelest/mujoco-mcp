"""Contact measurements and per-physics-step force guarding, without a viewer."""

import mujoco
import numpy as np

from .stepping import instability, warning_counts


def body_subtree(model, body_name: str) -> tuple[int, np.ndarray]:
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body <= 0:
        raise ValueError(f"Unknown or world body '{body_name}'; choose a non-world body")
    bodies = np.zeros(model.nbody, dtype=bool)
    bodies[body] = True
    for child in range(body + 1, model.nbody):
        bodies[child] = bodies[model.body_parentid[child]]
    return body, bodies[model.geom_bodyid]


def subtree_wrench(model, data, body: int, in_subtree: np.ndarray) -> dict:
    empty = {"force_N": 0.0, "force_xyz_N": [0.0] * 3, "torque_xyz_Nm": [0.0] * 3, "n_contacts": 0}
    if not data.ncon:
        return empty
    contacts = data.contact
    geoms = contacts.geom
    if np.any(geoms < 0):
        raise ValueError("Contact wrench/guard currently supports rigid geom contacts only, not flex contacts")
    sides = in_subtree[geoms]
    external = np.flatnonzero(sides[:, 0] != sides[:, 1])
    if not external.size:
        return empty
    local = np.zeros((external.size, 6))
    for row, index in zip(local, external.tolist()):
        mujoco.mj_contactForce(model, data, index, row)
    if not np.all(np.isfinite(local)):
        raise ValueError("Non-finite contact force; reset required")
    sign = np.where(sides[external, 1], 1.0, -1.0)[:, None]
    frames = contacts.frame[external].reshape(-1, 3, 3)
    forces = sign * (local[:, None, :3] @ frames)[:, 0]
    moments = sign * (local[:, None, 3:] @ frames)[:, 0]
    torques = moments + np.cross(contacts.pos[external] - data.xpos[body], forces)
    return {
        "force_N": float(np.linalg.norm(local[:, :3], axis=1).sum()),
        "force_xyz_N": forces.sum(axis=0).tolist(),
        "torque_xyz_Nm": torques.sum(axis=0).tolist(),
        "n_contacts": int(external.size),
    }


def contact_wrench(model, data, body_name: str) -> dict:
    return subtree_wrench(model, data, *body_subtree(model, body_name))


def guarded_step(model, data, nsteps: int, body_name: str, force_limit: float,
                 on_step=None, on_sample=None, record_every=0) -> dict:
    """Stop integration at the first excessive contact load, not at batch end.

    Load = sum of the magnitudes of all external contact forces on this body
    subtree. Unlike a resultant, opposed jamming contacts do not cancel it.
    No further physical motion is commanded after a tripped guard.
    """
    if nsteps < 1 or nsteps > 10000 or not np.isfinite(force_limit) or force_limit <= 0:
        raise ValueError("nsteps must be 1..10000 and force_limit must be finite and positive")
    if on_sample and record_every < 1:
        raise ValueError("record_every must be positive when recording")
    subtree = body_subtree(model, body_name)
    initial = subtree_wrench(model, data, *subtree)
    peak = initial["force_N"]
    warnings = warning_counts(data)
    executed = 0
    last_recorded = -1
    if on_sample:
        on_sample(initial, peak)
        last_recorded = 0
    for _ in range(nsteps):
        if peak > force_limit:
            break
        mujoco.mj_step(model, data)
        executed += 1
        if on_step:
            on_step()
        # mj_step contains the force used in that integration step; forward
        # recomputes force at the new pose. Check both, preserving transient peaks.
        peak = max(peak, subtree_wrench(model, data, *subtree)["force_N"])
        mujoco.mj_forward(model, data)
        if instability(data, warnings):
            raise ValueError("MuJoCo instability during guarded stepping; reset required")
        initial = subtree_wrench(model, data, *subtree)
        peak = max(peak, initial["force_N"])
        if on_sample and (executed % record_every == 0 or peak > force_limit):
            on_sample(initial, peak)
            last_recorded = executed
    if on_sample and last_recorded != executed:
        on_sample(initial, peak)
    return {**initial, "peak_force_N": peak, "executed_steps": executed, "tripped": peak > force_limit}
