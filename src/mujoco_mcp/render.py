import struct
import threading
import zlib

import mujoco
import numpy as np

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


def free_camera(model, azimuth=None, elevation=None, distance=None, lookat=None):
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    if azimuth is not None:
        camera.azimuth = azimuth
    if elevation is not None:
        camera.elevation = elevation
    if distance is not None:
        camera.distance = distance
    if lookat is not None:
        camera.lookat[:] = lookat
    return camera


def render(model, data, camera, width: int, height: int, show_contacts: bool) -> bytes:
    option = mujoco.MjvOption()
    option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = show_contacts
    option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = show_contacts
    buffer = model.vis.global_
    original = buffer.offwidth, buffer.offheight
    with _RENDER_LOCK:
        try:
            buffer.offwidth, buffer.offheight = max(original[0], width), max(original[1], height)
            with mujoco.Renderer(model, height=height, width=width) as renderer:
                renderer.update_scene(data, camera=camera, scene_option=option)
                return encode_png(renderer.render())
        except Exception as exc:
            raise ValueError(
                f"Offscreen rendering failed: {exc}. On headless Linux install an EGL or OSMesa "
                "driver (e.g. libegl1 with libegl-mesa0, or libosmesa6) and restart the server; "
                "MUJOCO_GL=egl|osmesa|glfw overrides the backend. Physics tools are unaffected."
            ) from exc
        finally:
            buffer.offwidth, buffer.offheight = original
