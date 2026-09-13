"""Contact measurements and per-physics-step force guarding, without a viewer."""

import mujoco
import numpy as np


def contact_wrench(model, data, body_name: str) -> dict:
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body <= 0:
        raise ValueError(f"Unknown or world body '{body_name}'; choose a non-world body")

    def belongs(geom):
        b = int(model.geom_bodyid[geom])
        while b and b != body:
            b = int(model.body_parentid[b])
        return b == body

    force, torque = np.zeros(3), np.zeros(3)
    load, count = 0.0, 0
    for i in range(data.ncon):
        contact = data.contact[i]
        if contact.geom1 < 0 or contact.geom2 < 0:
            raise ValueError("Contact wrench/guard currently supports rigid geom contacts only, not flex contacts")
        first, second = belongs(contact.geom1), belongs(contact.geom2)
        if first == second:
            continue
        local = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, local)
        if not np.all(np.isfinite(local)):
            raise ValueError("Non-finite contact force; reset required")
        rotation = contact.frame.reshape(3, 3).T
        sign = 1 if second else -1
        f = sign * (rotation @ local[:3])
        force += f
        torque += sign * (rotation @ local[3:]) + np.cross(contact.pos - data.xpos[body], f)
        load += float(np.linalg.norm(local[:3]))
        count += 1
    return {"force_N": load, "force_xyz_N": force.tolist(), "torque_xyz_Nm": torque.tolist(), "n_contacts": count}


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
    initial = contact_wrench(model, data, body_name)
    peak = initial["force_N"]
    warnings = np.array([w.number for w in data.warning])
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
        peak = max(peak, contact_wrench(model, data, body_name)["force_N"])
        mujoco.mj_forward(model, data)
        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)) or any(
            w.number > before for w, before in zip(data.warning, warnings)
        ):
            raise ValueError("MuJoCo instability during guarded stepping; reset required")
        initial = contact_wrench(model, data, body_name)
        peak = max(peak, initial["force_N"])
        if on_sample and (executed % record_every == 0 or peak > force_limit):
            on_sample(initial, peak)
            last_recorded = executed
    if on_sample and last_recorded != executed:
        on_sample(initial, peak)
    return {**initial, "peak_force_N": peak, "executed_steps": executed, "tripped": peak > force_limit}
