import mujoco
import numpy as np

from .actuators import describe
from .experiments import observation_noise
from .stepping import awake_view

STATE_BLOCKS = ("qpos", "qvel", "ctrl", "sensors", "sensors_raw", "bodies", "contacts")
DEFAULT_BLOCKS = ("qpos", "qvel", "ctrl", "sensors")
MAX_CONTACTS_LISTED = 20
BODY_VALUES = 10
CONTACT_VALUES = 7


def rounded(values, precision: int):
    exact = np.asarray(values, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.round(exact, precision) + 0.0
    result = np.where(np.isfinite(result), result, exact)
    finite = np.isfinite(result)
    return result.tolist() if finite.all() else np.where(finite, result, None).tolist()


def check_blocks(include, allowed=STATE_BLOCKS, default=DEFAULT_BLOCKS) -> tuple[str, ...]:
    blocks = default if include is None else tuple(include)
    unknown = [block for block in blocks if block not in allowed]
    if unknown:
        raise ValueError(f"Unknown include key(s) {unknown}. Allowed: {list(allowed)}.")
    return blocks


def fixed_values(model, blocks) -> int:
    sensors = model.nsensordata + 2 * model.nsensor
    sizes = {
        "qpos": model.nq, "qvel": model.nv, "ctrl": 2 * model.nu, "sensors": sensors, "sensors_raw": sensors,
        "bodies": BODY_VALUES * (model.nbody - 1),
    }
    return sum(sizes.get(block, 0) for block in set(blocks))


def contact_values(state: dict) -> int:
    return CONTACT_VALUES * len(state["contacts"]["contacts"]) if "contacts" in state else 0


def _sensors(session, data, precision: int, raw: bool) -> dict:
    model = session.model
    noise = {} if raw else session.experiment.get("sensor_noise_std", {})
    out = {}
    for name, start, size in zip(session.names.all("sensor"), model.sensor_adr.tolist(), model.sensor_dim.tolist()):
        values = data.sensordata[start : start + size].copy()
        if noise.get(name):
            values += observation_noise(session, name, size, noise[name])
        values = rounded(values, precision)
        out[name] = values[0] if size == 1 else values
    return out


def _bodies(session, data, precision: int) -> dict:
    positions, rotations = rounded(data.xpos, precision), rounded(data.xquat, precision)
    return {
        name: {"pos": positions[i], "quat": rotations[i]}
        for i, name in enumerate(session.names.all("body")) if i
    }


def _contacts(session, data, precision: int) -> dict:
    model, names = session.model, session.names
    data = awake_view(model, data)
    force = np.zeros(6)
    items = []
    for index in range(min(data.ncon, MAX_CONTACTS_LISTED)):
        contact = data.contact[index]
        mujoco.mj_contactForce(model, data, index, force)
        first, second = (
            names.name("geom", geom) if geom >= 0 else f"flex:{names.name('flex', flex)}"
            for geom, flex in zip(contact.geom.tolist(), contact.flex.tolist())
        )
        items.append({
            "geom1": first, "geom2": second, "pos": rounded(contact.pos, precision),
            "dist": rounded(contact.dist, precision), "normal_force": rounded(force[0], precision),
        })
    return {"ncon": int(data.ncon), "listed": len(items), "contacts": items}


def _clamped(session, data, precision: int) -> dict:
    clamped = session.controls.clamped(data.ctrl)
    return {} if clamped is None else {"clamped_ctrl": rounded(clamped, precision)}


def measurements(session, data, blocks, precision: int) -> dict:
    model = session.model
    out = {}
    if "qpos" in blocks:
        out["qpos"] = rounded(data.qpos, precision)
    if "qvel" in blocks:
        out["qvel"] = rounded(data.qvel, precision)
    if "ctrl" in blocks and model.nu:
        out["ctrl"] = rounded(data.ctrl, precision)
        if np.any(session.ctrl_bias):
            out["commanded_ctrl"] = rounded(data.ctrl - session.ctrl_bias, precision)
        out.update(_clamped(session, data, precision))
    if "sensors" in blocks and model.nsensor:
        out["sensors"] = _sensors(session, data, precision, raw=False)
    if "sensors_raw" in blocks and model.nsensor:
        out["sensors_raw"] = _sensors(session, data, precision, raw=True)
    if "bodies" in blocks:
        out["bodies"] = _bodies(session, data, precision)
    if "contacts" in blocks:
        out["contacts"] = _contacts(session, data, precision)
    return out


def health(session) -> dict:
    status = {"runtime_error": session.runtime_error, "guard_triggered": session.guard_triggered}
    return {**status, "engine_warning": session.engine_warning} if session.engine_warning else status


def state_payload(session, include, precision: int) -> dict:
    return {
        "session_id": session.session_id,
        "time": rounded(session.data.time, precision),
        "steps_taken": session.steps_taken,
        "running": session.running,
        "viewer_open": session.viewer_open,
        **health(session),
        **measurements(session, session.data, check_blocks(include), precision),
        **_clamped(session, session.data, precision),
    }


def load_summary(session) -> dict:
    model, names, controls = session.model, session.names, session.controls
    out = {
        "session_id": session.session_id, "source": session.source,
        "nq": int(model.nq), "nv": int(model.nv), "nu": int(model.nu),
        "nsensor": int(model.nsensor), "nkey": int(model.nkey), "timestep": float(model.opt.timestep),
        "joints": names.all("joint"), "actuators": names.all("actuator"),
        "sensors": names.all("sensor"), "keyframes": names.all("key"),
    }
    if not controls.plain:
        out["ctrl_names"] = controls.names
    if session.engine_warning:
        out["engine_warning"] = session.engine_warning
    return out


def _enum_label(enum, value: int, prefix: str) -> str:
    return enum(value).name.removeprefix(prefix).lower()


def model_info(session) -> dict:
    model, names, controls = session.model, session.names, session.controls
    bodies, geoms = names.all("body"), names.all("geom")
    out = {
        "session_id": session.session_id,
        "source": session.source,
        "sizes": {
            size: int(getattr(model, size))
            for size in ("nq", "nv", "nu", "na", "nbody", "njnt", "ngeom", "nsensor", "nkey")
        },
        "options": {
            "timestep": float(model.opt.timestep),
            "gravity": rounded(model.opt.gravity, 6),
            "integrator": _enum_label(mujoco.mjtIntegrator, int(model.opt.integrator), "mjINT_"),
        },
        "joints": [
            {
                "name": name,
                "type": _enum_label(mujoco.mjtJoint, int(model.jnt_type[i]), "mjJNT_"),
                "range": rounded(model.jnt_range[i], 6) if model.jnt_limited[i] else None,
                "qpos_adr": int(model.jnt_qposadr[i]),
                "dof_adr": int(model.jnt_dofadr[i]),
            }
            for i, name in enumerate(names.all("joint"))
        ],
        "actuators": describe(model, names, controls),
        "sensors": [
            {
                "name": name,
                "type": _enum_label(mujoco.mjtSensor, int(model.sensor_type[i]), "mjSENS_"),
                "dim": int(model.sensor_dim[i]),
            }
            for i, name in enumerate(names.all("sensor"))
        ],
        "bodies": bodies,
        "geoms": [
            {
                "name": name, "body": bodies[model.geom_bodyid[i]],
                "priority": int(model.geom_priority[i]), "condim": int(model.geom_condim[i]),
                "friction": rounded(model.geom_friction[i], 9),
            }
            for i, name in enumerate(geoms)
        ],
        "contact_pairs": [
            {
                "name": name, "geom1": geoms[model.pair_geom1[i]], "geom2": geoms[model.pair_geom2[i]],
                "friction": rounded(model.pair_friction[i], 9),
            }
            for i, name in enumerate(names.all("pair"))
        ],
        "mocap_bodies": [name for i, name in enumerate(bodies) if model.body_mocapid[i] >= 0],
        "cameras": names.all("camera"),
        "keyframes": names.all("key"),
    }
    if not controls.plain:
        out["ctrl_names"] = controls.names
    return out
