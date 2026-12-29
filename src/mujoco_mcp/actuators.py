import mujoco
import numpy as np

from .names import Names, unknown_name

INPUT_LABELS = {"POS": "position", "VEL": "velocity", "FF": "feedforward"}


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
        self._clamps = not model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL)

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
        if not self._clamps or not ctrl.size:
            return None
        limits = self._range
        result = np.where(self._limited, np.clip(ctrl, limits[:, 0], limits[:, 1]), ctrl)
        return None if np.array_equal(result, ctrl) else result


def _member(enum, name: str) -> int:
    return int(getattr(enum, name, -1))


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
        return [f"quat_{axis}" for axis in "wxyz"] if size == 4 else [f"rotvec_{axis}" for axis in "xyz"]
    if kind not in ("pid", "dcmotor", "general"):
        return []
    members = getattr(getattr(mujoco, "mjtCtrlInput", None), "__members__", {})
    if kind == "dcmotor" and not members:
        return [("voltage", "position", "velocity")[int(model.actuator_gainprm[i][8])]]
    spec = int(model.actuator_ctrlspec[i]) if members else 0
    listed = [member.removeprefix("mjINPUT_") for member, bit in members.items() if spec & int(bit)]
    return [INPUT_LABELS.get(member, member.lower()) for member in listed if member != "NONE"]


def _gains(model, i: int, kind: str, inputs: list[str]) -> dict:
    gains, biases = model.actuator_gainprm[i], model.actuator_biasprm[i]
    if kind in ("position", "intvelocity", "orientation"):
        values = {"kp": gains[0], "kv": -biases[2]}
    elif kind == "pid":
        values = {"kp": -biases[1], "kv": -biases[2], "ki": gains[0]}
    elif kind == "dcmotor":
        values = {"motorconst": gains[1], "resistance": gains[0]}
        if inputs != ["voltage"]:
            values.update(kp=gains[4], ki=gains[5], kd=gains[6])
    elif kind == "velocity":
        values = {"kv": gains[0]}
    elif kind == "damper":
        values = {"kv": -gains[2]}
    elif kind in ("motor", "adhesion", "general"):
        values = {"gain": gains[0]}
    else:
        values = {}
    return {name: float(value) + 0.0 for name, value in values.items()}


def _target(model, names: Names, i: int) -> dict:
    T = mujoco.mjtTrn
    kind = int(model.actuator_trntype[i])
    first, second = (int(v) for v in model.actuator_trnid[i])
    if kind in (T.mjTRN_JOINT, T.mjTRN_JOINTINPARENT, _member(T, "mjTRN_SO3")) and first >= 0:
        if kind == _member(T, "mjTRN_SO3") and second >= 0:
            return {"target_type": "site", "target": names.name("site", first), "ref_site": names.name("site", second)}
        return {"target_type": "joint", "target": names.name("joint", first)}
    if kind == T.mjTRN_TENDON:
        return {"target_type": "tendon", "target": names.name("tendon", first)}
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
    kind, joint = int(model.actuator_trntype[i]), int(model.actuator_trnid[i][0])
    J = mujoco.mjtJoint
    vector = kind == mujoco.mjtTrn.mjTRN_SITE or (
        kind in (mujoco.mjtTrn.mjTRN_JOINT, mujoco.mjtTrn.mjTRN_JOINTINPARENT)
        and int(model.jnt_type[joint]) in (J.mjJNT_FREE, J.mjJNT_BALL)
    )
    return np.round(row, 9).tolist() if vector else float(row[0])


def describe(model, names: Names, controls: Controls) -> list[dict]:
    out = []
    for i, (name, (start, size)) in enumerate(zip(controls.actuators, controls.spans)):
        ranges = [
            np.round(model.actuator_ctrlrange[k], 6).tolist() if model.actuator_ctrllimited[k] else None
            for k in range(start, start + size)
        ]
        kind = _kind(model, i)
        inputs = _inputs(model, i, kind, size)
        meanings = [{"input": label} for label in inputs] if len(inputs) == size else [{}] * size
        item = {"name": name, "type": kind, **_target(model, names, i)}
        if size == 1:
            item.update(**meanings[0], ctrlrange=ranges[0])
        else:
            item["ctrl_inputs"] = [
                {"name": controls.names[start + k], **meanings[k], "ctrlrange": ranges[k]} for k in range(size)
            ]
        item.update(gear=_gear(model, i), **_gains(model, i, kind, inputs))
        if model.actuator_forcelimited[i]:
            item["forcerange"] = np.round(model.actuator_forcerange[i], 6).tolist()
        out.append(item)
    return out
