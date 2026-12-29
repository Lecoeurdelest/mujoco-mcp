import os
import re
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field

import mujoco
import numpy as np
from pydantic import BaseModel

from .actuators import Controls
from .cancellation import check_cancelled
from .names import Names
from .stepping import SimState, attempt, restore

MAX_SESSIONS_VARIABLE = "MUJOCO_MCP_MAX_SESSIONS"
DEFAULT_MAX_SESSIONS = 16
SESSION_ID_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")
STATUS_FIELDS = (
    "steps_taken", "state_revision", "running", "run_generation",
    "guard_triggered", "runtime_error", "engine_warning",
)


def session_limit() -> int:
    text = os.environ.get(MAX_SESSIONS_VARIABLE, "").strip()
    if not text:
        return DEFAULT_MAX_SESSIONS
    if not re.fullmatch(r"0*[1-9][0-9]{0,8}", text):
        raise ValueError(f"{MAX_SESSIONS_VARIABLE} must be a positive whole number, not '{text}'")
    return int(text)


def check_session_id(session_id: str) -> str:
    if not SESSION_ID_RE.fullmatch(session_id):
        raise ValueError(
            f"Invalid session_id {session_id!r}: use 1-64 chars from letters, digits, '_', '-', '.'"
        )
    return session_id


@dataclass
class SimSession:
    session_id: str
    model: "mujoco.MjModel"
    data: "mujoco.MjData"
    source: str
    lock: threading.Lock = field(default_factory=threading.Lock)
    steps_taken: int = 0
    running: bool = False
    viewer_open: bool = False
    runtime_error: str | None = None
    engine_warning: str | None = None
    run_generation: int = 0
    guard_triggered: bool = False
    state_revision: int = 0
    config: BaseModel | None = None
    experiment: dict = field(default_factory=dict)
    experiment_start: SimState | None = None
    names: Names = field(init=False)
    controls: Controls = field(init=False)
    ctrl_bias: np.ndarray = field(init=False)
    base_friction: np.ndarray = field(init=False)
    base_pair_friction: np.ndarray = field(init=False)
    _backup: "mujoco.MjData | None" = field(init=False, default=None)

    def __post_init__(self):
        self.names = Names(self.model)
        self.controls = Controls(self.model, self.names)
        self.ctrl_bias = np.zeros(self.model.nu)
        self.base_friction = self.model.geom_friction.copy()
        self.base_pair_friction = self.model.pair_friction.copy()

    def load(self, state: SimState) -> str | None:
        return attempt(lambda: restore(self.model, self.data, state), self.data, 0)

    def _back_up(self) -> None:
        if self._backup is None:
            self._backup = mujoco.MjData(self.model)
        mujoco.mj_copyData(self._backup, self.model, self.data)

    @contextmanager
    def unchanged_data(self):
        self._back_up()
        try:
            yield
        finally:
            mujoco.mj_copyData(self.data, self.model, self._backup)

    @contextmanager
    def transaction(self):
        self._back_up()
        status = {name: getattr(self, name) for name in STATUS_FIELDS}
        try:
            yield
            check_cancelled()
        except BaseException:
            mujoco.mj_copyData(self.data, self.model, self._backup)
            for name, value in status.items():
                setattr(self, name, value)
            raise


class SessionRegistry:
    def __init__(self):
        self._sessions: dict[str, SimSession] = {}
        self._reserved: set[str] = set()
        self._lock = threading.Lock()
        self._counter = 0

    @contextmanager
    def reserve(self, session_id: str | None = None):
        limit = session_limit()
        with self._lock:
            taken = self._sessions.keys() | self._reserved
            if session_id is not None and check_session_id(session_id) in taken:
                raise ValueError(
                    f"Session '{session_id}' already exists. Close it first with mujoco_close_session, "
                    "or omit session_id to auto-generate a new one."
                )
            if len(taken) >= limit:
                raise ValueError(
                    f"Session limit reached ({limit}). Active: {', '.join(sorted(taken))}. "
                    f"Close an unused session with mujoco_close_session, or raise {MAX_SESSIONS_VARIABLE}."
                )
            while session_id is None:
                self._counter += 1
                if f"sim{self._counter}" not in taken:
                    session_id = f"sim{self._counter}"
            self._reserved.add(session_id)
        try:
            yield session_id
        finally:
            with self._lock:
                self._reserved.discard(session_id)

    def add(self, session: SimSession) -> None:
        with self._lock:
            self._sessions[session.session_id] = session

    def _unknown(self, session_id: str) -> ValueError:
        active = ", ".join(sorted(self._sessions)) or "none"
        return ValueError(
            f"Unknown session '{session_id}'. Active sessions: {active}. Create one with mujoco_load_model."
        )

    def get(self, session_id: str) -> SimSession:
        with self._lock:
            if session_id not in self._sessions:
                raise self._unknown(session_id)
            return self._sessions[session_id]

    def close(self, session_id: str) -> SimSession:
        with self._lock:
            if session_id not in self._sessions:
                raise self._unknown(session_id)
            return self._sessions.pop(session_id)

    def list(self) -> list[SimSession]:
        with self._lock:
            return sorted(self._sessions.values(), key=lambda s: s.session_id)
