import struct
import threading
import zlib
from contextlib import nullcontext

import mujoco
import numpy as np

from .display import WINDOWS, has_window_system, offscreen_backend
from .folders import leave_unusable_folder
from .framing import FreeCamera, Lens
from .stepping import awake_view

ARROW_FRACTION = 0.4
DRAWN_ARROW_LENGTH = 0.5
SPARE_GEOMS = 10_000
_RENDER_LOCK = threading.Lock()


def encode_png(pixels: np.ndarray) -> bytes:
    height, width, _ = pixels.shape
    rows = np.zeros((height, 1 + width * 3), dtype=np.uint8)
    rows[:, 1:] = pixels.reshape(height, -1)

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
        + chunk(b"IEND", b"")
    )


def _scene(model, data, option, view) -> tuple["mujoco.MjvScene", int]:
    size = SPARE_GEOMS + 2 * (model.ngeom + model.nsite + model.nwrap + data.ncon)
    while True:
        scene = mujoco.MjvScene(model, maxgeom=size)
        mujoco.mjv_updateScene(model, data, option, None, view, int(mujoco.mjtCatBit.mjCAT_ALL), scene)
        if not scene.status:
            return scene, size
        size *= 2


def _arrow_scale(model, data, lens: Lens) -> tuple[float, float]:
    force, sizes = np.zeros(6), np.zeros(data.ncon)
    for index in range(data.ncon):
        mujoco.mj_contactForce(model, data, index, force)
        sizes[index] = np.linalg.norm(force[:3])
    loaded = np.isfinite(sizes) & (sizes > 0)
    if not loaded.any():
        return 0.0, 0.0
    sizes = sizes[loaded]
    beyond, depth, half_height = lens.measure(data.contact.pos[loaded])
    for shown in (~beyond.any(axis=1), depth > lens.near):
        if shown.any():
            scale = float(ARROW_FRACTION * (half_height[shown] / sizes[shown]).min())
            return (scale if np.isfinite(scale) else 0.0), float(sizes.max())
    return 0.0, float(sizes.max())


def _draw(model, data, option, view, width: int, height: int, max_geom: int, aim) -> np.ndarray:
    try:
        with _RENDER_LOCK:
            backend = offscreen_backend()
            if backend == "disabled":
                raise ValueError("rendering is disabled by MUJOCO_GL")
            if backend == "glfw":
                leave_unusable_folder()
                if not has_window_system():
                    raise ValueError("this server has no display, and no headless backend is loaded")
            alone = WINDOWS.exclusive() if backend == "glfw" else nullcontext()
            with alone, mujoco.Renderer(model, height=height, width=width, max_geom=max_geom) as renderer:
                renderer.update_scene(data, camera=view, scene_option=option)
                aim(renderer.scene)
                return renderer.render()
    except Exception as exc:
        raise ValueError(
            f"Offscreen rendering failed: {str(exc).rstrip('. ')}. On headless Linux install an EGL driver "
            "(packages libegl1 libegl-mesa0 libopengl0) or OSMesa (libosmesa6) and restart the server; "
            "MUJOCO_GL=egl|osmesa|glfw overrides the backend. Physics tools are unaffected."
        ) from exc


def render(model, data, names, camera, width: int, height: int, show_contacts: bool) -> tuple[bytes, dict]:
    option = mujoco.MjvOption()
    details = {}
    free = isinstance(camera, FreeCamera)
    if free:
        view = camera.view
    else:
        view = mujoco.MjvCamera()
        view.type, view.fixedcamid = mujoco.mjtCamera.mjCAMERA_FIXED, camera
    if show_contacts:
        data = awake_view(model, data)
        for flag in ("CONTACTPOINT", "CONTACTFORCE", "TRANSPARENT"):
            option.flags[getattr(mujoco.mjtVisFlag, f"mjVIS_{flag}")] = True
    buffer, mapping = model.vis.global_, model.vis.map
    original = buffer.offwidth, buffer.offheight, mapping.force
    try:
        buffer.offwidth, buffer.offheight = max(original[0], width), max(original[1], height)
        scene, max_geom = _scene(model, data, option, view)
        if free:
            out_of_view = camera.follow(model, data, names, option, scene, width / height)
            details["view"] = camera.describe()
            if out_of_view:
                details["out_of_view"] = out_of_view
        if show_contacts:
            lens = camera.lens if free else Lens(scene, width / height)
            scale, largest = _arrow_scale(model, data, lens)
            mapping.force = scale / DRAWN_ARROW_LENGTH * model.stat.meanmass
            details["contact_forces"] = {"count": int(data.ncon), "largest_N": largest, "arrow_m_per_N": scale}
        aim = camera.apply if free else lambda scene: None
        return encode_png(_draw(model, data, option, view, width, height, max_geom, aim)), details
    finally:
        buffer.offwidth, buffer.offheight, mapping.force = original
