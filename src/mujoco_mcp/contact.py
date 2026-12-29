"""Contact measurements and per-physics-step force guarding, without a viewer."""

import mujoco
import numpy as np

from .cancellation import check_cancelled
from .names import Names
from .stepping import (
    STEPPED, Failure, NotMeasurable, attempt, awake_view, can_sleep, capture, refresh, sleeping, warning_counts,
)

NOTHING = np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3))
CORRECTED_STAGE_ROTATION = mujoco.mj_version() >= 4_000_000


def flex_bodies(model, flex: int) -> np.ndarray:
    parts = []
    for kind in ("vert", "node"):
        first, count = (int(getattr(model, f"flex_{kind}{field}")[flex]) for field in ("adr", "num"))
        parts.append(getattr(model, f"flex_{kind}bodyid")[first : first + count])
    bodies = np.concatenate(parts)
    return bodies[bodies >= 0]


def activation_trees(model) -> np.ndarray:
    trees = np.full(model.na, -1)
    on_joint = (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT))
    for index in np.flatnonzero(model.actuator_actnum > 0):
        if int(model.actuator_trntype[index]) in on_joint:
            first = model.actuator_actadr[index]
            joint = model.actuator_trnid[index, 0]
            trees[first : first + model.actuator_actnum[index]] = model.dof_treeid[model.jnt_dofadr[joint]]
    return trees


class ContactLoad:
    def __init__(self, model, names: Names, body_name: str):
        body = names.index("body", body_name)
        if body == 0:
            raise ValueError(f"'{body_name}' is the world body; choose a non-world body")
        bodies = np.zeros(model.nbody, dtype=bool)
        bodies[body] = True
        for child in range(body + 1, model.nbody):
            bodies[child] = bodies[model.body_parentid[child]]
        self._model = model
        self._body = body
        self._inside = np.append(bodies[model.geom_bodyid], False)
        self._soft_inside = np.zeros(model.nflex + 1, dtype=bool)
        for flex in range(model.nflex):
            self._soft_inside[flex] = bodies[flex_bodies(model, flex)].any()
        if can_sleep(model):
            self._geom_tree = model.body_treeid[model.geom_bodyid]
            widths = np.diff(np.concatenate([model.jnt_qposadr, [model.nq]]))
            self._qpos_tree = np.repeat(model.dof_treeid[model.jnt_dofadr], widths)
            self._act_tree = activation_trees(model)
            self._reusable = not model.nplugin and not np.any(model.actuator_delay > 0)
        self._view = self._resting_key = self._resting = None

    def measure(self, data) -> dict:
        if not sleeping(self._model, data):
            magnitudes, forces, torques = self._external(data)
        else:
            asleep = np.append(data.tree_asleep >= 0, True)
            at_rest = asleep[self._geom_tree]
            loads = data.act[asleep[self._act_tree]], data.mocap_pos, data.mocap_quat
            key = b"".join(values.tobytes() for values in (asleep, data.qpos[asleep[self._qpos_tree]], *loads))
            if key != self._resting_key or not self._reusable:
                self._view = awake_view(self._model, data, self._view)
                self._resting = self._external(self._view, at_rest, True)
                self._resting_key = key
            magnitudes, forces, torques = (
                np.concatenate(parts) for parts in zip(self._external(data, at_rest, False), self._resting)
            )
        load, force, torque = float(magnitudes.sum()), forces.sum(axis=0) + 0.0, torques.sum(axis=0) + 0.0
        if not np.all(np.isfinite([load, *force, *torque])):
            raise ValueError("the contact force is not finite")
        return {
            "force_N": load, "force_xyz_N": force.tolist(), "torque_xyz_Nm": torque.tolist(),
            "n_contacts": int(magnitudes.size),
        }

    def _external(self, data, at_rest=None, resting=False):
        if not data.ncon:
            return NOTHING
        contacts = data.contact
        geoms = contacts.geom.reshape(-1, 2)
        soft = geoms < 0
        sides = np.where(soft, self._soft_inside[contacts.flex.reshape(-1, 2)], self._inside[geoms])
        if np.any(soft.any(axis=1) & sides.any(axis=1)):
            raise NotMeasurable(
                "Contact forces are measured between rigid geoms only, and a flex touches this body "
                f"at t={data.time:.6g} s."
            )
        selected = sides[:, 0] != sides[:, 1]
        if at_rest is not None:
            selected &= at_rest[geoms].all(axis=1) == resting
        external = np.flatnonzero(selected)
        local = np.zeros((external.size, 6))
        for row, index in zip(local, external.tolist()):
            mujoco.mj_contactForce(self._model, data, index, row)
        sign = np.where(sides[external, 1], 1.0, -1.0)[:, None]
        frames = contacts.frame[external].reshape(-1, 3, 3)
        forces = sign * (local[:, None, :3] @ frames)[:, 0]
        moments = sign * (local[:, None, 3:] @ frames)[:, 0]
        torques = moments + np.cross(contacts.pos[external] - data.xpos[self._body], forces)
        return np.linalg.norm(local[:, :3], axis=1), forces, torques


def _rotations(model) -> np.ndarray:
    kind, first = model.jnt_type, model.jnt_dofadr
    free, ball = int(mujoco.mjtJoint.mjJNT_FREE), int(mujoco.mjtJoint.mjJNT_BALL)
    return np.concatenate([first[kind == free] + 3, first[kind == ball]])[:, None] + np.arange(3)


def _rotation_rate(turned: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    angle = np.maximum(np.linalg.norm(turned, axis=1, keepdims=True), 1e-4)
    bend = np.cross(turned, velocity)
    share = (1 - angle / 2 / np.tan(angle / 2)) / angle**2
    return velocity + bend / 2 + share * np.cross(turned, bend)


class RungeKuttaStages:
    def __init__(self, model):
        self._model = model
        self._stage = mujoco.MjData(model)
        self._turning = _rotations(model) if CORRECTED_STAGE_ROTATION else np.empty((0, 3), dtype=int)
        self._fractions = (0.5, 0.5, 1.0) if can_sleep(model) else (0.5, 0.5)

    def peak(self, data, load: ContactLoad) -> float:
        model, stage = self._model, self._stage
        mujoco.mj_copyData(stage, model, data)
        if sleeping(model, stage):
            mujoco.mj_forward(model, stage)
        velocity, acceleration, activation = stage.qvel.copy(), stage.qacc.copy(), stage.act_dot.copy()
        peak = 0.0
        for fraction in self._fractions:
            span = fraction * model.opt.timestep
            position = data.qpos.copy()
            mujoco.mj_integratePos(model, position, velocity, span)
            stage.qpos[:] = position
            stage.qvel[:] = data.qvel + span * acceleration
            stage.act[:] = data.act + span * activation
            stage.time = data.time + span
            mujoco.mj_forward(model, stage)
            peak = max(peak, load.measure(stage)["force_N"])
            velocity, acceleration, activation = stage.qvel.copy(), stage.qacc.copy(), stage.act_dot.copy()
            if self._turning.size:
                turned = np.zeros(model.nv)
                mujoco.mj_differentiatePos(model, turned, 1.0, data.qpos, position)
                velocity[self._turning] = _rotation_rate(turned[self._turning], velocity[self._turning])
        return peak


def guarded_step(model, data, nsteps: int, load: ContactLoad, force_limit: float,
                 on_sample=None, record_every=0) -> tuple[dict, Failure | None]:
    """Stop integration at the first excessive contact load, not at batch end.

    Load = sum of the magnitudes of all external contact forces on this body
    subtree. Unlike a resultant, opposed jamming contacts do not cancel it.
    No further physical motion is commanded after a tripped guard.
    """
    stages = RungeKuttaStages(model) if model.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4 else None
    warnings = warning_counts(data)
    wrench = load.measure(data)
    peak = wrench["force_N"]
    during, executed = 0.0, 0
    earlier = failure = None

    def step():
        nonlocal during
        during = stages.peak(data, load) if stages else 0.0
        mujoco.mj_step(model, data)

    def evaluate():
        nonlocal wrench, peak
        # mj_step contains the force used in that integration step; refresh
        # recomputes force at the new pose. Check both, preserving transient peaks.
        acting = load.measure(data)["force_N"]
        refresh(model, data)
        wrench = load.measure(data)
        peak = max(peak, during, acting, wrench["force_N"])

    if on_sample:
        on_sample(wrench, peak, executed)
    while executed < nsteps and peak <= force_limit:
        check_cancelled()
        before = capture(model, data)
        time = float(before.vector[0])
        reason = attempt(step, data, warnings, STEPPED)
        if reason:
            failure = Failure(reason, executed, time, max(executed - 1, 0), earlier)
            break
        reason = attempt(evaluate, data, warnings)
        if reason:
            failure = Failure(reason, executed + 1, time + model.opt.timestep, executed, before)
            break
        executed, earlier = executed + 1, before
        if on_sample and (executed % record_every == 0 or executed == nsteps or peak > force_limit):
            on_sample(wrench, peak, executed)
    return {**wrench, "peak_force_N": peak, "executed_steps": executed, "tripped": peak > force_limit}, failure
