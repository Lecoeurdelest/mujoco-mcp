from itertools import product

import mujoco
import numpy as np

from .names import Names

REACH = 10.0
MARGIN = 1.05
MAX_LISTED = 20
CORNERS = np.array(list(product((-1.0, 1.0), repeat=3)))
SPHERE = np.concatenate([np.eye(3), -np.eye(3), CORNERS / np.sqrt(3)])


def _moving_points(model, data, names: Names, option) -> tuple[np.ndarray, np.ndarray, list[str]]:
    kind = model.geom_type
    shown = (
        (model.body_weldid[model.geom_bodyid] != 0)
        & (kind != mujoco.mjtGeom.mjGEOM_PLANE)
        & (kind != mujoco.mjtGeom.mjGEOM_HFIELD)
        & (np.asarray(option.geomgroup)[np.clip(model.geom_group, 0, 5)] != 0)
        & (model.geom_rgba[:, 3] > 0)
    )
    geoms = np.flatnonzero(shown)
    box = model.geom_aabb[geoms]
    local = box[:, None, :3] + CORNERS * box[:, None, 3:]
    rotation = data.geom_xmat[geoms].reshape(-1, 3, 3)
    points = [(data.geom_xpos[geoms][:, None] + local @ rotation.transpose(0, 2, 1)).reshape(-1, 3)]
    owners = [np.repeat(model.geom_bodyid[geoms], len(CORNERS))]
    for flex in range(model.nflex):
        first, count = int(model.flex_vertadr[flex]), int(model.flex_vertnum[flex])
        points.append(data.flexvert_xpos[first : first + count])
        owners.append(np.full(count, model.nbody + flex))
    points, owners = np.concatenate(points), np.concatenate(owners)
    finite = np.isfinite(points).all(axis=1)
    return points[finite], owners[finite], [*names.all("body"), *names.all("flex")]


class FreeCamera:
    def __init__(self, model, aspect: float, azimuth=None, elevation=None, distance=None, lookat=None):
        self.view = view = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, view)
        for name, value in (("azimuth", azimuth), ("elevation", elevation), ("distance", distance)):
            if value is not None:
                setattr(view, name, value)
        if lookat is not None:
            view.lookat[:] = lookat
        self._fixed = distance is not None or lookat is not None
        self._half_height = np.radians(model.vis.global_.fovy) / 2
        self._half_width = np.arctan(np.tan(self._half_height) * aspect)
        self._clip = np.array([model.vis.map.znear, model.vis.map.zfar]) * model.stat.extent
        self._orthographic = bool(model.vis.global_.orthographic)

    def _inside(self, points: np.ndarray) -> np.ndarray:
        azimuth, elevation = np.radians([self.view.azimuth, self.view.elevation])
        level = np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
        vertical = np.array([0.0, 0.0, 1.0])
        forward = np.cos(elevation) * level + np.sin(elevation) * vertical
        up = np.cos(elevation) * vertical - np.sin(elevation) * level
        offset = points - self.view.lookat + self.view.distance * forward
        depth = offset @ forward
        return (
            (depth > self._clip[0])
            & (depth < self._clip[1])
            & (np.abs(offset @ up) <= depth * np.tan(self._half_height))
            & (np.abs(offset @ np.cross(forward, up)) <= depth * np.tan(self._half_width))
        )

    def _fit(self, points: np.ndarray, narrow: float) -> None:
        middle = (points.min(axis=0) + points.max(axis=0)) / 2
        self.view.lookat[:] = middle
        self.view.distance = MARGIN * float(np.linalg.norm(points - middle, axis=1).max()) / narrow

    def follow(self, model, data, names: Names, option) -> list[str]:
        if self._fixed or self._orthographic:
            return []
        points, owners, labels = _moving_points(model, data, names, option)
        if not points.size or self._inside(points).all():
            return []
        narrow = np.sin(min(self._half_height, self._half_width))
        center, radius = self.view.lookat.copy(), self.view.distance * narrow
        reach = radius * min(REACH, self._clip[1] / self.view.distance / 3)
        near = np.linalg.norm(points - center, axis=1) <= reach
        if not near.any():
            near = np.linalg.norm(points - np.median(points, axis=0), axis=1) <= reach
            near = near if near.any() else owners == owners[0]
            self._fit(points[near], narrow)
        elif not self._inside(points[near]).all():
            self._fit(np.concatenate([points[near], center + radius * SPHERE]), narrow)
        hidden = np.setdiff1d(owners, owners[self._inside(points)])
        listed = [labels[i] for i in hidden[:MAX_LISTED]]
        return listed + ([f"and {hidden.size - MAX_LISTED} more"] if hidden.size > MAX_LISTED else [])

    def describe(self) -> dict:
        view = self.view
        return {
            "azimuth": round(float(view.azimuth), 6), "elevation": round(float(view.elevation), 6),
            "distance": round(float(view.distance), 6), "lookat": (np.round(view.lookat, 6) + 0.0).tolist(),
        }
