import json
import threading
import time

import mujoco.viewer
import pytest

from mujoco_mcp import server as S


def eventually(predicate):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("Timed out waiting for viewer worker")


@pytest.fixture
def window(monkeypatch):
    class Window:
        def __init__(self):
            self.closed = threading.Event()
            self.synced = threading.Event()

        def is_running(self):
            return not self.closed.is_set()

        def sync(self):
            self.synced.set()

        def close(self):
            self.closed.set()

    handle = Window()

    def launch(model, data):
        handle.model, handle.data = model, data
        return handle

    monkeypatch.setattr(mujoco.viewer, "launch_passive", launch)
    return handle


def load():
    return json.loads(S.mujoco_load_model(sample="pendulum"))["session_id"]


def state(sid):
    return json.loads(S.mujoco_get_state(sid))


def test_play_pause_and_shared_state(window):
    sid = load()
    S.mujoco_open_viewer(sid)
    session = S.REGISTRY.get(sid)
    assert window.model is session.model and window.data is session.data
    S.mujoco_set_running(sid, True, ctrl=[0.5])
    eventually(lambda: state(sid)["time"] >= 0.05)
    with pytest.raises(ValueError, match="running=false"):
        S.mujoco_step(sid)
    S.mujoco_set_running(sid, False)
    paused = state(sid)
    time.sleep(0.05)
    assert state(sid) == paused
    assert paused["ctrl"] == [0.5]
    assert window.data.qpos.tolist() != [0.0]
    stepped = json.loads(S.mujoco_step(sid, nsteps=100))
    assert stepped["time"] == pytest.approx(paused["time"] + 0.2)
    assert stepped["sensors"]["hinge_pos"] == stepped["qpos"][0]


def test_close_window_pauses_without_losing_session(window):
    sid = load()
    S.mujoco_open_viewer(sid)
    S.mujoco_set_running(sid, True)
    window.close()  # Simulate the user clicking the window's close button.
    eventually(lambda: not state(sid)["viewer_open"])
    assert not state(sid)["running"]
    assert json.loads(S.mujoco_list_sessions())["count"] == 1
    assert json.loads(S.mujoco_step(sid))["time"] > 0


def test_close_session_stops_worker(window):
    sid = load()
    S.mujoco_open_viewer(sid)
    S.mujoco_set_running(sid, True)
    S.mujoco_close_session(sid)
    assert window.closed.is_set()
    assert S.VIEWER._thread is None
    assert json.loads(S.mujoco_list_sessions())["count"] == 0


def test_instability_pauses_and_requires_reset(window):
    sid = load()
    S.mujoco_open_viewer(sid)
    S.mujoco_set_state(sid, qvel=[1e11])
    S.mujoco_set_running(sid, True)
    eventually(lambda: state(sid)["runtime_error"] is not None)
    assert not state(sid)["running"]
    with pytest.raises(ValueError, match="mujoco_reset"):
        S.mujoco_set_running(sid, True)
    reset = json.loads(S.mujoco_reset(sid))
    assert reset["time"] == 0 and reset["runtime_error"] is None
    S.mujoco_set_running(sid, True)
    eventually(lambda: state(sid)["time"] > 0)


def test_only_one_viewer_and_play_requires_window(window):
    a, b = load(), load()
    with pytest.raises(ValueError, match="Open a viewer"):
        S.mujoco_set_running(a, True)
    S.mujoco_open_viewer(a)
    S.mujoco_open_viewer(a)
    with pytest.raises(ValueError, match="mujoco_close_viewer"):
        S.mujoco_open_viewer(b)
    S.mujoco_close_viewer(b)
    assert state(a)["viewer_open"]
    S.mujoco_close_viewer(a)
    assert not state(a)["viewer_open"]


def test_failed_control_update_is_atomic(window):
    sid = load()
    S.mujoco_open_viewer(sid)
    with pytest.raises(ValueError, match="Unknown actuator"):
        S.mujoco_set_running(sid, True, ctrl={"hinge_motor": 1, "missing": 1})
    assert state(sid)["ctrl"] == [0.0]
    assert not state(sid)["running"]
