from dataclasses import dataclass

import mujoco
import numpy as np

from .stepping import IPC_FLAG

ROUNDING = 1e-9
NEAR = 0.01
DEFAULT_PEEL = 0.006
PAIRED = 256


@dataclass(frozen=True)
class Obstacle:
    kind: str
    index: int
    part: np.ndarray | slice


def flex_bodies(model, flex: int) -> np.ndarray:
    parts = []
    for kind in ("vert", "node"):
        first, count = (int(getattr(model, f"flex_{kind}{field}")[flex]) for field in ("adr", "num"))
        parts.append(getattr(model, f"flex_{kind}bodyid")[first : first + count])
    bodies = np.concatenate(parts)
    return bodies[bodies >= 0]


def _driving_dofs(model, bodies: np.ndarray) -> np.ndarray:
    moving = np.zeros(model.nbody, dtype=bool)
    for body in np.unique(bodies).tolist():
        while body and not moving[body]:
            moving[body] = True
            body = int(model.body_parentid[body])
    return moving[model.dof_bodyid]


def _yielding(model) -> np.ndarray:
    slides = model.jnt_bodyid[model.jnt_type == int(mujoco.mjtJoint.mjJNT_SLIDE)]
    yielding = np.bincount(slides, minlength=model.nbody) >= 3
    yielding[model.jnt_bodyid[model.jnt_type == int(mujoco.mjtJoint.mjJNT_FREE)]] = True
    for body in range(1, model.nbody):
        yielding[body] |= yielding[model.body_parentid[body]]
    return yielding


def _held_elements(model, flex: int, yielding: np.ndarray) -> np.ndarray:
    count, corners = int(model.flex_elemnum[flex]), int(model.flex_dim[flex]) + 1
    if model.flex_interp[flex]:
        return np.arange(0 if yielding[flex_bodies(model, flex)].all() else count)
    first = int(model.flex_elemdataadr[flex])
    vertices = model.flex_elem[first : first + count * corners].reshape(count, corners)
    bodies = model.flex_vertbodyid[model.flex_vertadr[flex] + vertices]
    return np.flatnonzero(~yielding[bodies].all(axis=1))


def _peel(model, kind: str, index: int) -> float:
    if not hasattr(model, "flex_adhesion") or not getattr(model, f"{kind}_adhesion")[index]:
        return 0.0
    return float(getattr(model, f"{kind}_gap")[index]) or DEFAULT_PEEL


def _colliding(model, flex: int, kind: str, others: np.ndarray, parts=None) -> list[Obstacle]:
    types, affinities = (getattr(model, f"{kind}_{field}")[others] for field in ("contype", "conaffinity"))
    meets = (model.flex_contype[flex] & affinities | types & model.flex_conaffinity[flex]) != 0
    return [Obstacle(kind, other, parts[other] if parts else slice(None)) for other in others[meets].tolist()]


def _overlapping(low: np.ndarray, high: np.ndarray, begin: np.ndarray, end: np.ndarray) -> bool:
    close = np.all((low <= end.max(axis=0)) & (high >= begin.min(axis=0)), axis=1)
    low, high = low[close, None], high[close, None]
    return any(
        np.all((low <= end[part]) & (high >= begin[part]), axis=2).any()
        for part in np.array_split(np.arange(len(begin)), len(begin) // PAIRED + 1)
    )


@dataclass(frozen=True)
class SoftBody:
    flex: int
    dofs: np.ndarray
    inside: bool
    obstacles: list[Obstacle]
    inner: list[Obstacle]


class UnlistedContacts:
    def __init__(self, model, inside: np.ndarray, soft_inside: np.ndarray):
        self._model = model
        chosen = np.zeros(model.nflex, dtype=bool) | getattr(model, "flex_ipc", False)
        flexes = np.flatnonzero(chosen | bool(model.opt.enableflags & IPC_FLAG))
        dofs = {flex: _driving_dofs(model, flex_bodies(model, flex)) for flex in flexes.tolist()}
        fixed_geoms = np.flatnonzero(model.body_weldid[model.geom_bodyid] == 0)
        inner_geoms = fixed_geoms[inside[model.geom_bodyid[fixed_geoms]]]
        yielding = _yielding(model)
        held = {flex: _held_elements(model, flex, yielding) for flex in flexes[soft_inside[flexes]].tolist()}
        inner_flexes = np.array([flex for flex, elements in held.items() if elements.size], dtype=int)
        soft_bodies = [
            SoftBody(
                flex, driving, bool(soft_inside[flex]),
                _colliding(model, flex, "geom", fixed_geoms) + _colliding(model, flex, "flex", flexes[flexes != flex]),
                _colliding(model, flex, "geom", inner_geoms) + _colliding(model, flex, "flex", inner_flexes, held),
            )
            for flex, driving in dofs.items() if driving.any()
        ]
        self._soft_bodies = soft_bodies if any(soft.inside or soft.inner for soft in soft_bodies) else []

    def touching(self, data) -> bool:
        if not self._soft_bodies:
            return False
        listed, size = self._listed(data)
        loaded = np.abs(data.qfrc_constraint - listed) > ROUNDING * (np.abs(data.qfrc_constraint) + size)
        pressed = [soft for soft in self._soft_bodies if loaded[soft.dofs].any()]
        if not pressed:
            return False
        motion = self._free_motion(data)
        if any(self._near(data, motion, soft, soft.obstacles if soft.inside else soft.inner) for soft in pressed):
            return True
        others = [soft for soft in pressed if not soft.inside]
        return len(others) < len(pressed) and not any(self._near(data, motion, s, s.obstacles) for s in others)

    def _listed(self, data) -> tuple[np.ndarray, np.ndarray]:
        nv, force = self._model.nv, data.efc_force
        if mujoco.mj_isSparse(self._model):
            loads, dofs = data.efc_J * np.repeat(force, data.efc_J_rownnz), data.efc_J_colind
            return np.bincount(dofs, loads, nv), np.bincount(dofs, np.abs(loads), nv)
        loads = data.efc_J.reshape(-1, nv) * force[:, None]
        return loads.sum(axis=0), np.abs(loads).sum(axis=0)

    def _elements(self, data, flex: int, part=slice(None)) -> tuple[np.ndarray, np.ndarray]:
        first, count = self._model.flex_elemadr[flex], self._model.flex_elemnum[flex]
        boxes = data.flexelem_aabb.reshape(-1, 6)[first : first + count][part]
        return boxes[:, :3], boxes[:, 3:]

    def _boxes(self, data, obstacle: Obstacle):
        index = obstacle.index
        if obstacle.kind == "flex":
            return np.zeros(3), np.eye(3), *self._elements(data, index, obstacle.part)
        middles, halves = np.split(self._model.geom_aabb[index : index + 1], 2, axis=1)
        return data.geom_xpos[index], data.geom_xmat[index].reshape(3, 3), middles, halves

    def _free_motion(self, data) -> np.ndarray:
        timestep = self._model.opt.timestep
        velocity, motion, axes = data.qvel.copy(), data.cvel.copy(), data.cdof_dot.copy()
        data.qvel[:] = timestep * data.qacc_smooth
        mujoco.mj_comVel(self._model, data)
        gained = data.cvel.copy()
        data.qvel[:], data.cvel[:], data.cdof_dot[:] = velocity, motion, axes
        return timestep * (motion + gained)

    def _travel(self, data, motion: np.ndarray, flex: int) -> float:
        model = self._model
        first, count = int(model.flex_vertadr[flex]), int(model.flex_vertnum[flex])
        bodies, places = model.flex_vertbodyid[first : first + count], data.flexvert_xpos[first : first + count]
        if (bodies < 0).any():
            bodies = flex_bodies(model, flex)
            places = data.xpos[bodies]
        arms = places - data.subtree_com[model.body_rootid[bodies]]
        return float(np.linalg.norm(motion[bodies, 3:] + np.cross(motion[bodies, :3], arms), axis=1).max())

    def _near(self, data, motion: np.ndarray, soft: SoftBody, obstacles: list[Obstacle]) -> bool:
        centers, sizes = self._elements(data, soft.flex)
        reach = NEAR * sizes.max(axis=1) + self._travel(data, motion, soft.flex)
        peel = _peel(self._model, "flex", soft.flex)
        for obstacle in obstacles:
            further = max(peel, _peel(self._model, obstacle.kind, obstacle.index))
            if obstacle.kind == "flex":
                further += self._travel(data, motion, obstacle.index)
            origin, axes, middles, halves = self._boxes(data, obstacle)
            place, extent = (centers - origin) @ axes, sizes @ np.abs(axes) + (reach + further)[:, None]
            if _overlapping(place - extent, place + extent, middles - halves, middles + halves):
                return True
        return False
