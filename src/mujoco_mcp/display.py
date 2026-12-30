import functools
import sys
import threading
import time
from contextlib import contextmanager

import mujoco

CLOSE_SECONDS = 3.0
POLL_SECONDS = 0.005


def offscreen_backend() -> str:
    context = getattr(mujoco, "GLContext", None)
    return context.__module__.rpartition(".")[2] if context else "disabled"


class Windows:
    def __init__(self):
        self._lock = threading.RLock()
        self._viewer = None

    @contextmanager
    def exclusive(self):
        with self._lock:
            viewer = self._viewer
            if viewer is not None:
                with viewer.lock():
                    if viewer.is_running():
                        yield
                        return
                self._wait_closed(viewer)
            yield

    def show(self, launch):
        with self.exclusive():
            self._viewer = launch()
            return self._viewer

    def close(self, viewer) -> None:
        with self._lock:
            try:
                viewer.close()
                self._wait_closed(viewer)
            finally:
                if self._viewer is viewer:
                    self._viewer = None

    @staticmethod
    def _wait_closed(viewer) -> None:
        deadline = time.monotonic() + CLOSE_SECONDS
        while sys.platform != "darwin" and viewer.d is not None and time.monotonic() < deadline:
            time.sleep(POLL_SECONDS)


WINDOWS = Windows()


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
    if sys.platform != "linux":
        return True
    with WINDOWS.exclusive():
        if _probe_window():
            return True
        _probe_window.cache_clear()
        return False
