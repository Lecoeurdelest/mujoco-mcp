"""A native MuJoCo viewer sharing the exact model/data used by MCP tools."""

import logging
import threading
import time
from collections.abc import Callable

from .sessions import SimSession

logger = logging.getLogger(__name__)


class ViewerController:
    """Own one window per server, with serialized physics and viewer updates.

    All data access (including sync) takes the session lock. The lifecycle lock
    serializes opening/closing; the worker never takes it, so close can join.
    MuJoCo's macOS launcher supports one active passive viewer at a time.
    """

    def __init__(self, advance: Callable[[SimSession, int], None]):
        self._advance = advance
        self._lock = threading.Lock()
        self._session: SimSession | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def open(self, session: SimSession) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                if self._session is session:
                    return
                raise ValueError(
                    f"Viewer is displaying '{self._session.session_id}'. "
                    "Call mujoco_close_viewer for that session before opening another."
                )
            # Import lazily so the headless server never initializes GLFW.
            import mujoco.viewer

            with session.lock:
                deadline = time.monotonic() + 3
                while True:
                    try:
                        handle = mujoco.viewer.launch_passive(session.model, session.data)
                        break
                    except RuntimeError as exc:
                        # close() requests native teardown asynchronously. Wait
                        # for mjpython to finish releasing the previous window.
                        if "another MuJoCo viewer is already open" in str(exc) and time.monotonic() < deadline:
                            time.sleep(0.01)
                            continue
                        raise ValueError(
                            f"Cannot open MuJoCo viewer: {exc}. "
                            "On macOS, launch the server with ./start.sh or "
                            "mjpython -m mujoco_mcp.server."
                        ) from exc
                session.viewer_open = True
                session.running = False
            self._session = session
            self._stop = threading.Event()
            self._thread = threading.Thread(
                target=self._run,
                args=(session, handle, self._stop),
                name=f"mujoco-viewer-{session.session_id}",
                daemon=True,
            )
            self._thread.start()

    def close(self, session_id: str | None = None) -> None:
        with self._lock:
            if self._session is None:
                return
            if session_id is not None and self._session.session_id != session_id:
                return
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=5)
                if self._thread.is_alive():
                    raise RuntimeError("Viewer is still shutting down; retry closing it shortly.")
            self._thread = None
            self._session = None

    def _run(self, session, handle, stop) -> None:
        previous = time.monotonic()
        credit = 0.0
        generation = -1
        try:
            while not stop.is_set() and handle.is_running():
                tick = time.monotonic()
                # Bound catch-up work if the machine or another tool was busy.
                elapsed = min(tick - previous, 0.1)
                previous = tick
                with session.lock:
                    if session.run_generation != generation:
                        generation = session.run_generation
                        credit = 0.0
                        elapsed = 0.0
                    if session.running:
                        credit += elapsed
                        timestep = float(session.model.opt.timestep)
                        nsteps = min(int(credit / timestep), 1000)
                        if nsteps:
                            try:
                                self._advance(session, nsteps)
                            except Exception as exc:
                                session.running = False
                                session.runtime_error = str(exc)
                                logger.exception("Paused unstable session %s", session.session_id)
                            credit = max(0.0, credit - nsteps * timestep)
                    else:
                        credit = 0.0
                    # MuJoCo does not touch shared model/data outside sync.
                    handle.sync()
                stop.wait(max(0.0, 1 / 60 - (time.monotonic() - tick)))
        except Exception as exc:
            with session.lock:
                session.runtime_error = f"Viewer stopped: {exc}"
            logger.exception("Viewer stopped for %s", session.session_id)
        finally:
            try:
                handle.close()
            finally:
                with session.lock:
                    session.viewer_open = False
                    session.running = False
