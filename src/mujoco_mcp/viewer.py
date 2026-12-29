"""A native MuJoCo viewer sharing the exact model/data used by MCP tools."""

import copy
import logging
import threading
import time
from collections.abc import Callable

import numpy as np

from .display import WINDOWS, has_window_system, offscreen_backend
from .folders import leave_read_only_folder
from .sessions import SimSession
from .stepping import attempt, refresh, renew_awake, state_vector, state_warning, warning_counts

OPEN_SECONDS = 20.0
CLOSE_SECONDS = 5.0
TICK_SECONDS = 0.05
MAX_LAG = 0.1

logger = logging.getLogger(__name__)


def _launch(session: SimSession):
    # Import lazily so the headless server never initializes GLFW.
    import mujoco.viewer

    lock, finished = threading.Lock(), threading.Event()
    outcome: list = []
    abandoned = False

    def launch():
        try:
            result = mujoco.viewer.launch_passive(session.model, session.data)
        except Exception as exc:
            result = exc
        with lock:
            outcome.append(result)
            if abandoned and not isinstance(result, Exception):
                result.close()
        finished.set()

    threading.Thread(target=launch, name="mujoco-viewer-launch", daemon=True).start()
    finished.wait(OPEN_SECONDS)
    with lock:
        if not outcome:
            abandoned = True
            raise ValueError(
                f"The viewer window did not finish opening within {OPEN_SECONDS:.0f} s; "
                "it may have been closed while it was loading. Try mujoco_open_viewer again."
            )
    if isinstance(outcome[0], Exception):
        raise outcome[0]
    return outcome[0]


def _evaluate(session) -> None:
    model, data = session.model, session.data
    reason = attempt(lambda: refresh(model, data), data, warning_counts(data))
    session.engine_warning = state_warning(model, reason)


def _follow_edits(session, before: np.ndarray, active: np.ndarray, options) -> None:
    model, data = session.model, session.data
    renew_awake(model, data, before)
    unchanged = np.array_equal(state_vector(model, data), before) and np.array_equal(data.eq_active, active)
    if not unchanged or model.opt != options:
        _evaluate(session)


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
        self._handle = None
        self._stop = threading.Event()

    def open(self, session: SimSession) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive() and self._handle.is_running():
                if self._session is session:
                    return
                raise ValueError(
                    f"Viewer is displaying '{self._session.session_id}'. "
                    "Call mujoco_close_viewer for that session before opening another."
                )
            self._finish()
            if offscreen_backend() == "osmesa":
                raise ValueError(
                    "MUJOCO_GL=osmesa renders images only and cannot show a window. "
                    "Restart the server without it, or use mujoco_render."
                )
            if not has_window_system():
                raise ValueError(
                    "No display is available to this server. Use mujoco_render to see the scene, "
                    "or start the server on a machine with a desktop session."
                )
            leave_read_only_folder()
            with session.lock:
                deadline = time.monotonic() + 3
                with session.unchanged_data():
                    while True:
                        try:
                            handle = WINDOWS.show(lambda: _launch(session))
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
            self._session, self._handle = session, handle
            self._stop = threading.Event()
            seen = session.data.xfrc_applied.copy(), session.data.eq_active.copy(), copy.copy(session.model.opt)
            self._thread = threading.Thread(
                target=self._run,
                args=(session, handle, self._stop, *seen),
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
            self._finish()

    def _finish(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=CLOSE_SECONDS)
            if self._thread.is_alive():
                raise RuntimeError("The viewer window is still shutting down; try again shortly.")
        self._thread = self._handle = self._session = None

    def _run(self, session, handle, stop, applied, active, options) -> None:
        model, data = session.model, session.data
        shown = applied
        previous = time.monotonic()
        credit = step_cost = 0.0
        generation = -1
        try:
            while not stop.is_set() and handle.is_running():
                tick = time.monotonic()
                # Bound catch-up work if the machine or another tool was busy.
                elapsed = min(tick - previous, MAX_LAG)
                previous = tick
                with session.lock:
                    if session.run_generation != generation:
                        generation = session.run_generation
                        credit = 0.0
                        elapsed = 0.0
                    timestep = float(model.opt.timestep)
                    session.running = session.running and timestep > 0
                    if session.running:
                        credit = min(credit + elapsed, max(MAX_LAG, timestep))
                        affordable = int(TICK_SECONDS / step_cost) if step_cost else 1
                        nsteps = min(int(credit / timestep), max(affordable, 1))
                        if nsteps:
                            began = time.monotonic()
                            try:
                                self._advance(session, nsteps)
                            except Exception as exc:
                                session.running = False
                                session.runtime_error = str(exc)
                                logger.exception("Paused unstable session %s", session.session_id)
                            step_cost = (time.monotonic() - began) / nsteps
                            credit = max(0.0, credit - nsteps * timestep)
                    else:
                        credit = 0.0
                    if not np.array_equal(data.xfrc_applied, shown):
                        applied = data.xfrc_applied.copy()
                    before = state_vector(model, data)
                    data.xfrc_applied[:] = 0
                    handle.sync()
                    data.xfrc_applied[:] += applied
                    shown = data.xfrc_applied.copy()
                    _follow_edits(session, before, active, options)
                    active, options = data.eq_active.copy(), copy.copy(model.opt)
                stop.wait(max(0.0, 1 / 60 - (time.monotonic() - tick)))
        except Exception as exc:
            with session.lock:
                session.runtime_error = f"Viewer stopped: {exc}"
            logger.exception("Viewer stopped for %s", session.session_id)
        finally:
            try:
                WINDOWS.close(handle)
            finally:
                with session.lock:
                    session.viewer_open = False
                    session.running = False
                    if np.array_equal(data.xfrc_applied, shown) and not np.array_equal(shown, applied):
                        data.xfrc_applied[:] = applied
                        _evaluate(session)
