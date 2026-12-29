import struct
import threading
import zlib

import mujoco
import numpy as np

from .display import has_window_system, offscreen_backend
from .framing import FreeCamera
from .stepping import awake_view

ARROW_FRACTION = 0.4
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


def _largest_contact(model, data) -> tuple[float, np.ndarray | None]:
    force, largest, where = np.zeros(6), 0.0, None
    for index in range(data.ncon):
        mujoco.mj_contactForce(model, data, index, force)
        size = float(np.linalg.norm(force[:3]))
        if np.isfinite(size) and size > largest:
            largest, where = size, data.contact.pos[index].copy()
    return largest, where


def _arrow_scale(model, data, scene) -> tuple[float, float]:
    largest, where = _largest_contact(model, data)
    if where is None:
        return 0.0, 0.0
    eye = scene.camera[0]
    depth = max(float((where - eye.pos) @ eye.forward), eye.frustum_near)
    half_height = eye.frustum_top * (1.0 if eye.orthographic else depth / eye.frustum_near)
    scale = float(ARROW_FRACTION * half_height / largest)
    return (scale, largest) if np.isfinite(scale) else (0.0, largest)


def _draw(model, data, option, view, width: int, height: int, max_geom: int) -> np.ndarray:
    try:
        with _RENDER_LOCK:
            backend = offscreen_backend()
            if backend == "disabled":
                raise ValueError("rendering is disabled by MUJOCO_GL")
            if backend == "glfw" and not has_window_system():
                raise ValueError("this server has no display, and no headless backend is loaded")
            with mujoco.Renderer(model, height=height, width=width, max_geom=max_geom) as renderer:
                renderer.update_scene(data, camera=view, scene_option=option)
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
    if isinstance(camera, FreeCamera):
        out_of_view = camera.follow(model, data, names, option)
        view = camera.view
        details["view"] = camera.describe()
        if out_of_view:
            details["out_of_view"] = out_of_view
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
        if show_contacts:
            scale, largest = _arrow_scale(model, data, scene)
            mapping.force = scale * model.stat.meanmass
            details["contact_forces"] = {"count": int(data.ncon), "largest_N": largest, "arrow_m_per_N": scale}
        return encode_png(_draw(model, data, option, view, width, height, max_geom)), details
    finally:
        buffer.offwidth, buffer.offheight, mapping.force = original
