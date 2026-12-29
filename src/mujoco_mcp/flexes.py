from dataclasses import dataclass

import mujoco
import numpy as np

from .stepping import IPC_FLAG

ROUNDING = 1e-9
NEAR = 0.01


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


def _colliding(model, flex: int, kind: str, others: np.ndarray) -> list[tuple[str, int]]:
    types, affinities = (getattr(model, f"{kind}_{field}")[others] for field in ("contype", "conaffinity"))
    meets = (model.flex_contype[flex] & affinities | types & model.flex_conaffinity[flex]) != 0
    return [(kind, other) for other in others[meets].tolist()]


@dataclass(frozen=True)
class SoftBody:
    flex: int
    bodies: np.ndarray
    dofs: np.ndarray
    inside: bool
    obstacles: list[tuple[str, int]]
    inner: list[tuple[str, int]]


class UnlistedContacts:
    def __init__(self, model, inside: np.ndarray, soft_inside: np.ndarray):
        self._model = model
        chosen = np.zeros(model.nflex, dtype=bool) | getattr(model, "flex_ipc", False)
        flexes = np.flatnonzero(chosen | bool(model.opt.enableflags & IPC_FLAG))
        bodies = {flex: flex_bodies(model, flex) for flex in flexes.tolist()}
        dofs = {flex: _driving_dofs(model, bodies[flex]) for flex in bodies}
        fixed = np.array([not dofs[flex].any() for flex in bodies], dtype=bool)
        fixed_geoms = np.flatnonzero(model.body_weldid[model.geom_bodyid] == 0)
        inner_geoms = fixed_geoms[inside[model.geom_bodyid[fixed_geoms]]]
        inner_flexes = flexes[fixed & soft_inside[flexes]]
        soft_bodies = [
            SoftBody(
                flex, bodies[flex], dofs[flex], bool(soft_inside[flex]),
                _colliding(model, flex, "geom", fixed_geoms) + _colliding(model, flex, "flex", flexes[flexes != flex]),
                _colliding(model, flex, "geom", inner_geoms) + _colliding(model, flex, "flex", inner_flexes),
            )
            for flex in flexes[~fixed].tolist()
        ]
        self._soft_bodies = soft_bodies if any(soft.inside or soft.inner for soft in soft_bodies) else []

    def touching(self, data) -> bool:
        if not self._soft_bodies:
            return False
        listed = np.zeros(self._model.nv)
        mujoco.mj_mulJacTVec(self._model, data, listed, data.efc_force)
        largest = np.abs(np.concatenate([data.qfrc_constraint, data.efc_force])).max()
        loaded = np.abs(data.qfrc_constraint - listed) > ROUNDING * largest
        pressed = [soft for soft in self._soft_bodies if loaded[soft.dofs].any()]
        if any(self._near(data, soft, soft.obstacles if soft.inside else soft.inner) for soft in pressed):
            return True
        others = [soft for soft in pressed if not soft.inside]
        return len(others) < len(pressed) and not any(self._near(data, soft, soft.obstacles) for soft in others)

    def _elements(self, data, flex: int) -> tuple[np.ndarray, np.ndarray]:
        first, count = self._model.flex_elemadr[flex], self._model.flex_elemnum[flex]
        boxes = data.flexelem_aabb.reshape(-1, 6)[first : first + count]
        return boxes[:, :3], boxes[:, 3:]

    def _box(self, data, kind: str, index: int):
        if kind == "geom":
            return data.geom_xpos[index], data.geom_xmat[index].reshape(3, 3), *np.split(self._model.geom_aabb[index], 2)
        centers, sizes = self._elements(data, index)
        low, high = (centers - sizes).min(axis=0), (centers + sizes).max(axis=0)
        return np.zeros(3), np.eye(3), (low + high) / 2, (high - low) / 2

    def _near(self, data, soft: SoftBody, obstacles: list[tuple[str, int]]) -> bool:
        centers, sizes = self._elements(data, soft.flex)
        speed = np.linalg.norm(data.cvel[soft.bodies, 3:], axis=1).max()
        reach = NEAR * sizes.max(axis=1) + self._model.opt.timestep * speed
        for kind, index in obstacles:
            origin, axes, middle, size = self._box(data, kind, index)
            place, extent = (centers - origin) @ axes, sizes @ np.abs(axes)
            gaps = np.maximum(place - extent - (middle + size), middle - size - (place + extent))
            if np.any(gaps.max(axis=1) <= reach):
                return True
        return False
