import mujoco
import numpy as np

from .names import Names, unknown_name
from .rounding import finite

INPUT_LABELS = {"POS": "position", "VEL": "velocity", "FF": "feedforward"}
IMPLIED_DYNAMICS = {"intvelocity": "integrator", "muscle": "muscle", "dcmotor": "dcmotor", "pid": "pid"}
MAX_DISABLED_GROUP = 30
DELAYS_ONLY_FIRST_INPUT = mujoco.mj_version() < 3_014_000
CLAMPING_OFF = int(mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL)
UNDEFINED_INPUTS = (
    "With a delay, this MuJoCo version feeds the inputs after the first an undefined value, not their ctrl, "
    "so this actuator can miss its target: remove the delay or use MuJoCo 3.14 or later."
)
CAPPED_TRAVEL = (
    "On this MuJoCo version imax caps the integral of the velocity setpoint, not of the error, "
    "so the motor turns only that far."
)


class Controls:
    def __init__(self, model, names: Names):
        actuators = names.all("actuator")
        first = getattr(model, "actuator_ctrladr", range(len(actuators)))
        count = getattr(model, "actuator_ctrlnum", [1] * len(actuators))
        self.actuators = actuators
        self.spans = [(int(first[i]), int(count[i])) for i in range(len(actuators))]
        self.names = [""] * model.nu
        taken = set(actuators)
        for name, (start, size) in zip(actuators, self.spans):
            for k in range(size):
                label = name if size == 1 else f"{name}[{k}]"
                while size > 1 and label in taken:
                    label += "_"
                taken.add(label)
                self.names[start + k] = label
        self._index = {name: i for i, name in enumerate(self.names)}
        self._limited = model.actuator_ctrllimited.astype(bool)
        self._range = model.actuator_ctrlrange
        self._options = model.opt

    @property
    def plain(self) -> bool:
        return self.names == self.actuators

    def index(self, name: str) -> int:
        if name in self._index:
            return self._index[name]
        if name in self.actuators:
            start, size = self.spans[self.actuators.index(name)]
            if not size:
                raise ValueError(f"Actuator '{name}' takes no control input.")
            inputs = ", ".join(repr(n) for n in self.names[start : start + size])
            raise ValueError(f"Actuator '{name}' takes {size} control inputs; set them as {inputs}.")
        raise ValueError(unknown_name("actuator", name, self.names))

    def clamped(self, ctrl: np.ndarray) -> np.ndarray | None:
        if self._options.disableflags & CLAMPING_OFF or not ctrl.size:
            return None
        limits = self._range
        result = np.where(self._limited, np.clip(ctrl, limits[:, 0], limits[:, 1]), ctrl)
        return None if np.array_equal(result, ctrl) else result


def _member(enum, name: str) -> int:
    return int(getattr(enum, name, -1))


WITHOUT_GEAR = tuple(_member(mujoco.mjtTrn, name) for name in ("mjTRN_BODY", "mjTRN_SO3"))


def _kind(model, i: int) -> str:
    gain, bias = int(model.actuator_gaintype[i]), int(model.actuator_biastype[i])
    dynamics, transmission = int(model.actuator_dyntype[i]), int(model.actuator_trntype[i])
    gains, biases = model.actuator_gainprm[i], model.actuator_biasprm[i]
    G, B, D = mujoco.mjtGain, mujoco.mjtBias, mujoco.mjtDyn
    if model.actuator_plugin[i] >= 0:
        return "plugin"
    for name, kind in (("DCMOTOR", "dcmotor"), ("MUSCLE", "muscle"), ("PID", "pid"), ("SO3", "orientation")):
        if gain == _member(G, f"mjGAIN_{name}"):
            return kind
    if gain == G.mjGAIN_FIXED:
        if transmission == mujoco.mjtTrn.mjTRN_BODY:
            return "adhesion"
        if bias == B.mjBIAS_NONE and dynamics == D.mjDYN_NONE:
            return "motor"
        if bias == B.mjBIAS_AFFINE and gains[0] and not biases[0]:
            if biases[1] == -gains[0]:
                return "intvelocity" if dynamics == D.mjDYN_INTEGRATOR else "position"
            if biases[2] == -gains[0] and not biases[1] and dynamics == D.mjDYN_NONE:
                return "velocity"
        if bias == B.mjBIAS_AFFINE and dynamics == D.mjDYN_FILTER:
            return "cylinder"
    if gain == G.mjGAIN_AFFINE and bias == B.mjBIAS_NONE and dynamics == D.mjDYN_NONE and not gains[:2].any():
        return "damper"
    return "general"


def _inputs(model, i: int, kind: str, size: int) -> list[str]:
    if kind == "orientation":
        if size == 4:
            return [f"quat_{axis}" for axis in "wxyz"]
        integrated = model.actuator_dyntype[i] == mujoco.mjtDyn.mjDYN_INTEGRATOR
        return [f"rotvec_{'rate_' if integrated else ''}{axis}" for axis in "xyz"]
    if kind not in ("pid", "dcmotor"):
        return []
    members = getattr(getattr(mujoco, "mjtCtrlInput", None), "__members__", {})
    if kind == "dcmotor" and not members:
        return [("voltage", "position", "velocity")[int(model.actuator_gainprm[i][8])]]
    spec = int(model.actuator_ctrlspec[i]) if members else 0
    listed = [member.removeprefix("mjINPUT_") for member, bit in members.items() if spec & int(bit)]
    return [INPUT_LABELS.get(member, member.lower()) for member in listed if member != "NONE"]


def _word(enum, value, prefix: str) -> str:
    return enum(int(value)).name.removeprefix(prefix).lower()


def _law(model, i: int) -> dict:
    gain = _word(mujoco.mjtGain, model.actuator_gaintype[i], "mjGAIN_")
    bias = _word(mujoco.mjtBias, model.actuator_biastype[i], "mjBIAS_")
    gains, biases = model.actuator_gainprm[i], model.actuator_biasprm[i]
    law = {"gain": {"fixed": gains[0], "affine": gains[:3]}.get(gain, gain)}
    if bias == "affine" and biases[:3].any():
        law["bias"] = biases[:3]
    elif bias not in ("none", "affine"):
        law["bias"] = bias
    return {name: value if isinstance(value, str) else finite(value) for name, value in law.items()}


def _dynamics(model, i: int, kind: str) -> dict:
    name = _word(mujoco.mjtDyn, model.actuator_dyntype[i], "mjDYN_")
    out = {}
    if name not in ("none", IMPLIED_DYNAMICS.get(kind)):
        out["dynamics"] = name
    if name in ("filter", "filterexact"):
        out["timeconst"] = finite(model.actuator_dynprm[i][0])
    elif name == "muscle":
        out["timeconst"] = finite(model.actuator_dynprm[i][:2])
    if model.actuator_actlimited[i]:
        out["actrange"] = finite(model.actuator_actrange[i])
    if model.actuator_delay[i]:
        out["delay"] = finite(min(model.actuator_delay[i], model.actuator_history[i][0] * model.opt.timestep))
    return out


def _disabled(model, i: int) -> bool:
    group = int(model.actuator_group[i])
    return bool(
        model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
        or 0 <= group <= MAX_DISABLED_GROUP and model.opt.disableactuator >> group & 1
    )


def _limits(**values: float) -> dict:
    return {name: value for name, value in values.items() if value}


def _gains(model, i: int, kind: str, inputs: list[str]) -> dict:
    gains, biases, states = model.actuator_gainprm[i], model.actuator_biasprm[i], model.actuator_dynprm[i]
    if kind in ("motor", "adhesion", "general", "cylinder"):
        return _law(model, i)
    if kind in ("position", "intvelocity", "orientation"):
        values = {"kp": gains[0], "kv": -biases[2]}
    elif kind == "pid":
        limits = _limits(imax=states[0] if gains[0] else 0, slewmax=states[1])
        values = {"kp": -biases[1], "kv": -biases[2], "ki": gains[0], **limits}
    elif kind == "dcmotor":
        values = {"motorconst": gains[1], "resistance": gains[0], **_limits(slewmax=states[7])}
        if inputs != ["voltage"]:
            limits = _limits(imax=states[8] if gains[5] else 0, vmax=gains[7])
            values.update(kp=gains[4], ki=gains[5], kd=gains[6], **limits)
    elif kind == "velocity":
        values = {"kv": gains[0]}
    elif kind == "damper":
        values = {"kv": -gains[2]}
    else:
        values = {}
    return {name: finite(value) for name, value in values.items()}


def _turns_freely(model, i: int) -> bool:
    T, J = mujoco.mjtTrn, mujoco.mjtJoint
    return (
        int(model.actuator_trntype[i]) in (T.mjTRN_JOINT, T.mjTRN_JOINTINPARENT)
        and int(model.jnt_type[int(model.actuator_trnid[i][0])]) in (J.mjJNT_FREE, J.mjJNT_BALL)
    )


def _target(model, names: Names, i: int) -> dict:
    T = mujoco.mjtTrn
    kind = int(model.actuator_trntype[i])
    first, second = (int(v) for v in model.actuator_trnid[i])
    if kind in (T.mjTRN_JOINT, T.mjTRN_JOINTINPARENT, _member(T, "mjTRN_SO3")) and first >= 0:
        if kind == _member(T, "mjTRN_SO3") and second >= 0:
            return {"target_type": "site", "target": names.name("site", first), "ref_site": names.name("site", second)}
        target = {"target_type": "joint", "target": names.name("joint", first)}
        in_parent = kind == T.mjTRN_JOINTINPARENT and _turns_freely(model, i)
        return {**target, "gear_frame": "parent"} if in_parent else target
    if kind == T.mjTRN_TENDON:
        target = {"target_type": "tendon", "target": names.name("tendon", first)}
        if not model.tendon_actfrclimited[first]:
            return target
        return {**target, "tendon_actuatorfrcrange": finite(model.tendon_actfrcrange[first])}
    if kind == T.mjTRN_BODY:
        return {"target_type": "body", "target": names.name("body", first)}
    if kind == T.mjTRN_SITE:
        target = {"target_type": "site", "target": names.name("site", first)}
        return target if second < 0 else {**target, "ref_site": names.name("site", second)}
    if kind == T.mjTRN_SLIDERCRANK:
        return {"target_type": "slidercrank", "target": names.name("site", first),
                "slider_site": names.name("site", second)}
    return {"target_type": "unknown", "target": None}


def _gear(model, i: int):
    row = model.actuator_gear[int(getattr(model, "actuator_outadr", range(i + 1))[i])]
    vector = int(model.actuator_trntype[i]) == mujoco.mjtTrn.mjTRN_SITE or _turns_freely(model, i)
    return finite(row if vector else row[0])


def describe(model, names: Names, controls: Controls) -> list[dict]:
    out = []
    for i, (name, (start, size)) in enumerate(zip(controls.actuators, controls.spans)):
        ranges = [
            finite(model.actuator_ctrlrange[k]) if model.actuator_ctrllimited[k] else None
            for k in range(start, start + size)
        ]
        kind = _kind(model, i)
        inputs = _inputs(model, i, kind, size)
        meanings = [{"input": label} for label in inputs] if len(inputs) == size else [{}] * size
        item = {"name": name, "type": kind, **_target(model, names, i)}
        if kind == "plugin":
            item["plugin"] = names.name("plugin", int(model.actuator_plugin[i]))
        if _disabled(model, i):
            item["disabled"] = True
        if size == 1:
            item.update(**meanings[0], ctrlrange=ranges[0])
        else:
            item["ctrl_inputs"] = [
                {"name": controls.names[start + k], **meanings[k], "ctrlrange": ranges[k]} for k in range(size)
            ]
            if DELAYS_ONLY_FIRST_INPUT and size and model.actuator_delay[i]:
                for ignored in item["ctrl_inputs"][1:]:
                    ignored["disabled"] = True
                item["note"] = UNDEFINED_INPUTS
        if int(model.actuator_trntype[i]) not in WITHOUT_GEAR:
            item["gear"] = _gear(model, i)
        item.update(**_gains(model, i, kind, inputs), **_dynamics(model, i, kind))
        if inputs == ["velocity"] and "imax" in item:
            item["note"] = CAPPED_TRAVEL
        if model.actuator_forcelimited[i]:
            item["forcerange"] = finite(model.actuator_forcerange[i])
        out.append(item)
    return out
