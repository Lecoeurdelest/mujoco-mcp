import ctypes.util
import os
import sys

__version__ = "0.3.0"


def _select_offscreen_backend() -> None:
    if sys.platform != "linux" or os.environ.get("MUJOCO_GL") or os.environ.get("PYOPENGL_PLATFORM"):
        return
    find = ctypes.util.find_library
    if find("EGL") and (find("GL") or find("OpenGL")):
        os.environ["MUJOCO_GL"] = "egl"
    elif find("OSMesa") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        os.environ["MUJOCO_GL"] = "osmesa"


_select_offscreen_backend()
