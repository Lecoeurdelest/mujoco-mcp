from itertools import product

import mujoco
import numpy as np

from .names import Names

REACH = 10.0
MARGIN = 1.05
MAX_LISTED = 20
CORNERS = np.array(list(product((-1.0, 1.0), repeat=3)))
SPHERE = np.concatenate([np.eye(3), -np.eye(3), CORNERS / np.sqrt(3)])
UNSET_RGBA = (0.5, 0.5, 0.5, 1.0)


def _visible(model, kind: str, groups) -> np.ndarray:
    rgba, material, group = (getattr(model, f"{kind}_{field}") for field in ("rgba", "matid", "group"))
    part = np.arange(group.size)
    if material.size != group.size:
        part = np.repeat(part, model.flex_elemnum)
    alpha = np.concatenate([model.mat_rgba[:, 3], np.ones(1)])[material]
    own = (material < 0) | (rgba != UNSET_RGBA).any(axis=1)[part]
    solid = np.where(own, rgba[part, 3], alpha) > 0
    shown = np.asarray(groups)[np.clip(group, 0, len(groups) - 1)] != 0
    return shown & (np.bincount(part, solid, group.size) > 0)


def _site_boxes(model) -> np.ndarray:
    kind, size = model.site_type[:, None], model.site_size
    radius = np.repeat(size[:, :1], 3, axis=1)
    length = np.zeros_like(size)
    length[:, 2] = size[:, 1]
    shapes = mujoco.mjtGeom
    return np.select(
        [kind == shapes.mjGEOM_SPHERE, kind == shapes.mjGEOM_CAPSULE, kind == shapes.mjGEOM_CYLINDER],
        [radius, radius + length, radius * (1.0, 1.0, 0.0) + length],
        size,
    )


def _site_poses(model, data, scene) -> tuple[np.ndarray, np.ndarray]:
    positions, rotations = data.site_xpos.copy(), data.site_xmat.copy()
    if np.any(model.site_type == mujoco.mjtGeom.mjGEOM_MESH):
        for geom in scene.geoms[: scene.ngeom]:
            if geom.objtype == mujoco.mjtObj.mjOBJ_SITE and geom.type == mujoco.mjtGeom.mjGEOM_MESH:
                positions[geom.objid], rotations[geom.objid] = geom.pos, geom.mat.reshape(-1)
    return positions, rotations


def _corners(positions, rotations, centers, sizes) -> np.ndarray:
    local = centers[:, None] + CORNERS * sizes[:, None]
    return (positions[:, None] + local @ rotations.reshape(-1, 3, 3).transpose(0, 2, 1)).reshape(-1, 3)


def _moving_points(model, data, names: Names, option, scene, radius: float):
    moving = (model.body_weldid != 0) | (model.body_mocapid[model.body_rootid] >= 0)
    kind, size = model.geom_type, model.geom_size[:, :2]
    plane, field = kind == mujoco.mjtGeom.mjGEOM_PLANE, kind == mujoco.mjtGeom.mjGEOM_HFIELD
    endless = plane & (size <= 0).any(axis=1)
    geoms = np.flatnonzero(moving[model.geom_bodyid] & ~endless & _visible(model, "geom", option.geomgroup))
    sites = np.flatnonzero(moving[model.site_bodyid] & _visible(model, "site", option.sitegroup))
    ground = (plane | field) & (size > radius).any(axis=1)
    box = np.where(plane[geoms, None], np.pad(size[geoms], ((0, 0), (3, 1))), model.geom_aabb[geoms])
    site_xpos, site_xmat = _site_poses(model, data, scene)
    points = [
        _corners(data.geom_xpos[geoms], data.geom_xmat[geoms], box[:, :3], box[:, 3:]),
        _corners(site_xpos[sites], site_xmat[sites], np.zeros((sites.size, 3)), _site_boxes(model)[sites]),
    ]
    owners = [np.repeat(model.geom_bodyid[geoms], len(CORNERS)), np.repeat(model.site_bodyid[sites], len(CORNERS))]
    boxes = geoms.size + sites.size
    for skin in np.flatnonzero(_visible(model, "skin", option.skingroup)):
        first, bones = model.skin_boneadr[skin], model.skin_bonenum[skin]
        bodies = np.repeat(model.skin_bonebodyid[first : first + bones], model.skin_bonevertnum[first : first + bones])
        start = model.skin_bonevertadr[first]
        vertices = scene.skinvertadr[skin] + model.skin_bonevertid[start : start + bodies.size]
        points.append(scene.skinvert.reshape(-1, 3)[vertices][moving[bodies]].astype(float))
        owners.append(bodies[moving[bodies]])
    for flex in np.flatnonzero(_visible(model, "flex", option.flexgroup)):
        first, count = int(model.flex_vertadr[flex]), int(model.flex_vertnum[flex])
        points.append(data.flexvert_xpos[first : first + count])
        owners.append(np.full(count, model.nbody + flex))
    points, owners = np.concatenate(points), np.concatenate(owners)
    corners = boxes * len(CORNERS)
    parts = np.concatenate([np.repeat(np.arange(boxes), len(CORNERS)), np.arange(corners, len(points))])
    followed = np.ones(len(points), dtype=bool)
    followed[: geoms.size * len(CORNERS)] = np.repeat(~ground[geoms], len(CORNERS))
    finite = np.isfinite(points).all(axis=1)
    labels = [*names.all("body"), *names.all("flex")]
    return points[finite], owners[finite], parts[finite], followed[finite], labels


class Lens:
    def __init__(self, scene, aspect: float):
        left, right = scene.camera
        self.position = (np.asarray(left.pos, dtype=float) + right.pos) / 2
        self.forward = np.array(left.forward, dtype=float)
        self.up = np.array(left.up, dtype=float)
        self.near, self.far = float(left.frustum_near), float(left.frustum_far)
        self.orthographic = bool(left.orthographic)
        unit = 1.0 if self.orthographic else self.near
        width, height = float(left.frustum_width), float(left.frustum_top - left.frustum_bottom)
        self.half_height = height / unit / 2
        self.middle = np.array([left.frustum_center, (left.frustum_top + left.frustum_bottom) / 2]) / unit
        self.aspect = 2 * width / height if width > 0 else aspect

    def measure(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        offset = points - self.position
        depth = offset @ self.forward
        scale = np.ones_like(depth) if self.orthographic else depth
        half = self.half_height * scale
        above = offset @ self.up - self.middle[1] * scale
        across = offset @ np.cross(self.forward, self.up) - self.middle[0] * scale
        beyond = np.stack([
            depth <= self.near, depth >= self.far, above > half, above < -half,
            across > half * self.aspect, across < -half * self.aspect,
        ], axis=1)
        return beyond, depth, half

    def contains(self, points: np.ndarray) -> np.ndarray:
        return ~self.measure(points)[0].any(axis=1)

    def misses(self, points: np.ndarray, starts: np.ndarray) -> np.ndarray:
        return np.logical_and.reduceat(self.measure(points)[0], starts).any(axis=1)


class FreeCamera:
    def __init__(self, model, azimuth=None, elevation=None, distance=None, lookat=None):
        self.view = view = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, view)
        self._standard = float(view.distance)
        for name, value in (("azimuth", azimuth), ("elevation", elevation)):
            if value is not None:
                setattr(view, name, value)
        self._distance, self._lookat = distance, lookat

    def _aim(self, radius: float) -> None:
        view, lens = self.view, self.lens
        azimuth, elevation = np.radians([view.azimuth, view.elevation])
        level = np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
        vertical = np.array([0.0, 0.0, 1.0])
        lens.forward = np.cos(elevation) * level + np.sin(elevation) * vertical
        lens.up = np.cos(elevation) * vertical - np.sin(elevation) * level
        back = float(view.distance)
        if lens.orthographic:
            lens.half_height = self._half_height * back / self._standard
            back = max(self._back, MARGIN * (radius + self._near))
        lens.position = view.lookat - back * lens.forward
        lens.near = self._near if back - radius > self._near else (back - radius) / 2
        lens.far = self._far if back + radius < self._far else 2 * (back + radius)

    def _fit(self, points: np.ndarray) -> None:
        middle = (points.min(axis=0) + points.max(axis=0)) / 2
        radius = max(float(np.linalg.norm(points - middle, axis=1).max()), self._near * 1e-3)
        self.view.lookat[:] = middle
        self.view.distance = MARGIN * radius / self._narrow
        self._aim(radius)

    def _chase(self, points: np.ndarray, parts: np.ndarray, owners: np.ndarray, radius: float) -> None:
        def around(middle: np.ndarray) -> np.ndarray:
            reached = np.linalg.norm(points - middle, axis=1) <= REACH * radius
            return points[np.isin(parts, parts[reached])]

        center = self.view.lookat.copy()
        near = around(center)
        if not near.size:
            strays = around(np.median(points, axis=0))
            self._fit(strays if strays.size else points[owners == owners[0]])
        elif not self.lens.contains(near).all():
            self._fit(np.concatenate([near, center + radius * SPHERE]))

    def follow(self, model, data, names: Names, option, scene, aspect: float) -> list[str]:
        view = self.view
        self.lens = lens = Lens(scene, aspect)
        self._near, self._far, self._half_height = lens.near, lens.far, lens.half_height
        self._back = float(np.linalg.norm(lens.position - view.lookat))
        width = lens.half_height * min(1.0, aspect)
        self._narrow = width / self._standard if lens.orthographic else float(np.sin(np.arctan(width)))
        if self._distance is not None or self._lookat is not None:
            view.distance = self._standard if self._distance is None else self._distance
            view.lookat[:] = view.lookat if self._lookat is None else self._lookat
            self._aim(view.distance * self._narrow / MARGIN)
            return []
        radius = view.distance * self._narrow
        self._aim(radius / MARGIN)
        points, owners, parts, followed, labels = _moving_points(model, data, names, option, scene, radius)
        if not points.size:
            return []
        if not lens.contains(points[followed]).all():
            self._chase(points[followed], parts[followed], owners[followed], radius)
        starts = np.flatnonzero(np.diff(parts, prepend=-1))
        hidden = np.setdiff1d(owners, owners[starts[~lens.misses(points, starts)]])
        listed = [labels[i] for i in hidden[:MAX_LISTED]]
        return listed + ([f"and {hidden.size - MAX_LISTED} more"] if hidden.size > MAX_LISTED else [])

    def apply(self, scene) -> None:
        lens = self.lens
        for eye in scene.camera:
            half = lens.half_height * (1.0 if lens.orthographic else lens.near)
            eye.frustum_near, eye.frustum_far = lens.near, lens.far
            eye.frustum_bottom, eye.frustum_top = -half, half
            if lens.orthographic:
                eye.pos[:] = lens.position

    def describe(self) -> dict:
        view = self.view
        return {
            "azimuth": round(float(view.azimuth), 6), "elevation": round(float(view.elevation), 6),
            "distance": round(float(view.distance), 6), "lookat": (np.round(view.lookat, 6) + 0.0).tolist(),
        }
