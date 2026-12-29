import functools
import sys

import mujoco


def offscreen_backend() -> str:
    context = getattr(mujoco, "GLContext", None)
    return context.__module__.rpartition(".")[2] if context else "disabled"


@functools.cache
def _probe_window() -> bool:
    import glfw

    if not glfw.init():
        return False
    glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
    try:
        window = glfw.create_window(16, 16, "probe", None, None)
    finally:
        glfw.default_window_hints()
    if window:
        glfw.destroy_window(window)
    return bool(window)


def has_window_system() -> bool:
    if sys.platform != "linux" or _probe_window():
        return True
    _probe_window.cache_clear()
    return False
