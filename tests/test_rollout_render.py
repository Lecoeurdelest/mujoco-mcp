import base64
import struct
import zlib

import mujoco
import numpy as np
import pytest

from mujoco_mcp import experiments as E
from mujoco_mcp import render as R
from mujoco_mcp import server as S

CAMERA_XML = """<mujoco><worldbody><light pos="0 0 3"/>
  <camera name="top" pos="0 0 2"/>
  <geom type="sphere" size=".3" rgba="1 0 0 1"/></worldbody></mujoco>"""


def load(sample="arm2"):
    return S.mujoco_load_model(sample=sample)["session_id"]


def test_rollout_matches_stepping_and_leaves_session_unchanged():
    sid = load()
    S.mujoco_configure_experiment(sid, {"ctrl_bias": [0.1, -0.2]})
    S.mujoco_step(sid, nsteps=37, ctrl=[0.3, 0.1])
    before = S.mujoco_get_snapshot(sid)
    candidates = [[[0.5, 0.0], {"elbow_motor": 0.4}], [[-0.5, 0.2]], [{"shoulder_motor": 1.0}] * 3]
    out = S.mujoco_rollout(sid, candidates, hold_steps=40, precision=12)
    assert S.mujoco_get_snapshot(sid) == before
    assert [r["index"] for r in out["results"]] == [0, 1, 2]
    for candidate, result in zip(candidates, out["results"]):
        S.mujoco_restore_snapshot(sid, before)
        for ctrl in candidate:
            state = S.mujoco_step(
                sid, nsteps=40, ctrl=ctrl, include=["qpos", "qvel", "sensors_raw"], precision=12
            )
        assert result["executed_steps"] == 40 * len(candidate)
        assert result["diverged"] is None
        assert {k: result[k] for k in ("time", "qpos", "qvel", "sensors_raw")} == {
            k: state[k] for k in ("time", "qpos", "qvel", "sensors_raw")
        }


def test_rollout_isolates_diverged_candidates():
    sid = S.mujoco_load_model(xml_string="""<mujoco><option gravity="0 0 0"/><worldbody>
      <body><joint name="j" type="slide"/><geom size=".1" mass="1"/></body></worldbody>
      <actuator><motor name="m" joint="j"/></actuator></mujoco>""")["session_id"]
    good, bad = S.mujoco_rollout(sid, [[[1.0]], [[1e15]]])["results"]
    assert good["diverged"] is None and good["qpos"][0] > 0
    assert bad["diverged"] and "qpos" not in bad
    assert S.mujoco_get_state(sid)["runtime_error"] is None


def test_rollout_validation():
    sid = load()
    for kwargs, match in (
        ({"candidates": []}, "non-empty"),
        ({"candidates": [[]]}, "non-empty"),
        ({"candidates": [[[1.0]]]}, "length"),
        ({"candidates": [[{"missing": 1.0}]]}, "Unknown actuator"),
        ({"candidates": [[[0, 0]] * 10] * 10, "hold_steps": 100000}, "limit"),
        ({"candidates": [[[0, 0]]], "include": ["sensors"]}, "include"),
    ):
        with pytest.raises(ValueError, match=match):
            S.mujoco_rollout(sid, **kwargs)


def test_long_step_stops_early_on_instability():
    sid = load("pendulum")
    S.mujoco_set_state(sid, qvel=[1e11])
    with pytest.raises(ValueError, match="unstable"):
        S.mujoco_step(sid, nsteps=100000)
    assert S.REGISTRY.get(sid).steps_taken == 1000


def test_png_encoding_roundtrip():
    pixels = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    png = R.encode_png(pixels)
    assert struct.unpack(">II", png[16:24]) == (5, 4)
    start = png.index(b"IDAT")
    size = struct.unpack(">I", png[start - 4 : start])[0]
    rows = np.frombuffer(zlib.decompress(png[start + 4 : start + 4 + size]), np.uint8).reshape(4, 16)
    assert not rows[:, 0].any()
    np.testing.assert_array_equal(rows[:, 1:].reshape(4, 5, 3), pixels)


def test_render_validation_and_actionable_backend_error(monkeypatch):
    sid = S.mujoco_load_model(xml_string=CAMERA_XML)["session_id"]
    assert S.mujoco_model_info(sid)["cameras"] == ["top"]
    with pytest.raises(ValueError, match="Unknown camera 'side'. Cameras: top"):
        S.mujoco_render(sid, camera="side")
    with pytest.raises(ValueError, match="only when camera is omitted"):
        S.mujoco_render(sid, camera="top", azimuth=10)
    before = E.model_hash(S.REGISTRY.get(sid).model)

    def broken(*args, **kwargs):
        raise RuntimeError("no GL")

    monkeypatch.setattr(mujoco, "Renderer", broken)
    with pytest.raises(ValueError, match="libosmesa6"):
        S.mujoco_render(sid, width=1280, height=720)
    assert E.model_hash(S.REGISTRY.get(sid).model) == before


def test_render_images():
    sid = S.mujoco_load_model(xml_string=CAMERA_XML)["session_id"]
    before = S.mujoco_get_snapshot(sid)
    try:
        meta, image = S.mujoco_render(sid, camera="top", width=1280, height=720)
    except ValueError as exc:
        pytest.skip(str(exc))
    assert meta["camera"] == "top"
    data = base64.b64decode(image.data)
    assert struct.unpack(">II", data[16:24]) == (1280, 720)
    _, free = S.mujoco_render(sid, azimuth=45, elevation=-30, distance=2, lookat=[0, 0, 0])
    assert free.data != image.data
    assert S.mujoco_get_snapshot(sid) == before
