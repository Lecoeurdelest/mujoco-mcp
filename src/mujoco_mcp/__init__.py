import ctypes.util
import os
import sys

__version__ = "0.2.0"


def _select_offscreen_backend() -> None:
    if sys.platform != "linux" or os.environ.get("MUJOCO_GL") or os.environ.get("PYOPENGL_PLATFORM"):
        return
    for library, backend in (("EGL", "egl"), ("OSMesa", "osmesa")):
        if ctypes.util.find_library(library):
            os.environ["MUJOCO_GL"] = backend
            return


_select_offscreen_backend()
