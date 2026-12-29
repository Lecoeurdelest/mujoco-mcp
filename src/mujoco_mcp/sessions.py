import os
import re
import threading
from dataclasses import dataclass, field

import mujoco
import numpy as np

DEFAULT_MAX_SESSIONS = int(os.environ.get("MUJOCO_MCP_MAX_SESSIONS", "16"))
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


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
    run_generation: int = 0
    guard_triggered: bool = False
    last_guard: dict | None = None
    state_revision: int = 0
    experiment: dict = field(default_factory=dict)
    experiment_initial_state: np.ndarray | None = None
    ctrl_bias: np.ndarray = field(init=False)
    base_friction: np.ndarray = field(init=False)
    base_pair_friction: np.ndarray = field(init=False)

    def __post_init__(self):
        self.ctrl_bias = np.zeros(self.model.nu)
        self.base_friction = self.model.geom_friction.copy()
        self.base_pair_friction = self.model.pair_friction.copy()


class SessionRegistry:
    def __init__(self, max_sessions: int = DEFAULT_MAX_SESSIONS):
        self.max_sessions = max_sessions
        self._sessions: dict[str, SimSession] = {}
        self._lock = threading.Lock()
        self._counter = 0

    def create(self, model: "mujoco.MjModel", source: str, session_id: str | None = None) -> SimSession:
        with self._lock:
            if session_id is not None:
                if not SESSION_ID_RE.match(session_id):
                    raise ValueError(
                        f"Invalid session_id '{session_id}': use 1-64 chars from letters, digits, '_', '-', '.'"
                    )
                if session_id in self._sessions:
                    raise ValueError(
                        f"Session '{session_id}' already exists. Close it first with mujoco_close_session, "
                        "or omit session_id to auto-generate a new one."
                    )
            else:
                self._counter += 1
                session_id = f"sim{self._counter}"
                while session_id in self._sessions:
                    self._counter += 1
                    session_id = f"sim{self._counter}"
            if len(self._sessions) >= self.max_sessions:
                active = ", ".join(sorted(self._sessions))
                raise ValueError(
                    f"Session limit reached ({self.max_sessions}). Active: {active}. "
                    "Close an unused session with mujoco_close_session, or raise MUJOCO_MCP_MAX_SESSIONS."
                )
            session = SimSession(session_id=session_id, model=model, data=mujoco.MjData(model), source=source)
            mujoco.mj_forward(model, session.data)
            self._sessions[session_id] = session
            return session

    def get(self, session_id: str) -> SimSession:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                active = ", ".join(sorted(self._sessions)) or "none"
                raise ValueError(
                    f"Unknown session '{session_id}'. Active sessions: {active}. "
                    "Create one with mujoco_load_model."
                )
            return session

    def close(self, session_id: str) -> SimSession:
        with self._lock:
            session = self._sessions.pop(session_id, None)
            if session is None:
                active = ", ".join(sorted(self._sessions)) or "none"
                raise ValueError(f"Unknown session '{session_id}'. Active sessions: {active}.")
            return session

    def list(self) -> list[SimSession]:
        with self._lock:
            return sorted(self._sessions.values(), key=lambda s: s.session_id)
