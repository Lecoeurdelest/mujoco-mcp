import pytest

from mujoco_mcp import server as S
from mujoco_mcp.sessions import SessionRegistry

MINI_XML = '<mujoco><worldbody><body name="b"><joint name="j" type="hinge"/><geom size="0.1"/></body></worldbody></mujoco>'


def load(sample="pendulum", **kw):
    return S.mujoco_load_model(sample=sample, **kw)


def test_load_sample_summary():
    r = load("cartpole")
    assert r["session_id"] == "sim1"
    assert (r["nq"], r["nv"], r["nu"], r["nsensor"], r["nkey"]) == (2, 2, 1, 4, 2)
    assert r["joints"] == ["slide", "hinge"]
    assert r["actuators"] == ["slide_motor"]
    assert r["keyframes"] == ["balanced", "tilted"]
    assert r["timestep"] == 0.002


def test_load_xml_string_and_file(tmp_path):
    r = S.mujoco_load_model(xml_string=MINI_XML)
    assert r["source"] == "xml_string" and r["nq"] == 1
    p = tmp_path / "m.xml"
    p.write_text(MINI_XML)
    r2 = S.mujoco_load_model(file_path=str(p))
    assert r2["source"] == str(p) and r2["joints"] == ["j"]


def test_load_argument_validation():
    with pytest.raises(ValueError, match="exactly one"):
        S.mujoco_load_model()
    with pytest.raises(ValueError, match="exactly one"):
        S.mujoco_load_model(sample="pendulum", xml_string=MINI_XML)
    with pytest.raises(ValueError, match="Unknown sample"):
        S.mujoco_load_model(sample="humanoid")
    with pytest.raises(ValueError, match="not found"):
        S.mujoco_load_model(file_path="/does/not/exist.xml")
    with pytest.raises(ValueError, match="load failed"):
        S.mujoco_load_model(xml_string="<mujoco><invalid/></mujoco>")


def test_model_roots_restriction(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv("MUJOCO_MCP_MODEL_ROOTS", str(allowed))
    inside = allowed / "m.xml"
    inside.write_text(MINI_XML)
    outside = tmp_path / "m.xml"
    outside.write_text(MINI_XML)
    assert S.mujoco_load_model(file_path=str(inside))["nq"] == 1
    with pytest.raises(ValueError, match="MUJOCO_MCP_MODEL_ROOTS"):
        S.mujoco_load_model(file_path=str(outside))


def test_session_ids_and_limits(monkeypatch):
    monkeypatch.setattr(S, "REGISTRY", SessionRegistry(max_sessions=2))
    assert load()["session_id"] == "sim1"
    assert load("arm2", session_id="robot")["session_id"] == "robot"
    with pytest.raises(ValueError, match="already exists"):
        S.mujoco_load_model(sample="arm2", session_id="robot")
    with pytest.raises(ValueError, match="limit"):
        S.mujoco_load_model(sample="arm2")
    with pytest.raises(ValueError, match="Invalid session_id"):
        S.mujoco_load_model(sample="arm2", session_id="bad id!")


def test_step_physics_and_determinism():
    a = load("box_drop")["session_id"]
    b = load("box_drop")["session_id"]
    sa = S.mujoco_step(a, nsteps=500)
    sb = S.mujoco_step(b, nsteps=500)
    assert sa["qpos"] == sb["qpos"]
    assert sa["time"] == 1.0 and sa["steps_taken"] == 500
    assert sa["qpos"][2] < 0.5


def test_ctrl_forms_and_errors():
    sid = load("arm2")["session_id"]
    st = S.mujoco_step(sid, nsteps=10, ctrl={"shoulder_motor": 0.5})
    assert st["ctrl"] == [0.5, 0.0]
    st = S.mujoco_step(sid, nsteps=10, ctrl=[0.1, -0.2])
    assert st["ctrl"] == [0.1, -0.2]
    with pytest.raises(ValueError, match="Unknown actuator"):
        S.mujoco_step(sid, ctrl={"wrist": 1.0})
    with pytest.raises(ValueError, match="length"):
        S.mujoco_step(sid, ctrl=[1.0])
    box = load("box_drop")["session_id"]
    with pytest.raises(ValueError, match="no actuators"):
        S.mujoco_step(box, ctrl=[0.1])


def test_unknown_session_errors():
    load()
    for fn in (S.mujoco_get_state, S.mujoco_model_info, S.mujoco_close_session):
        with pytest.raises(ValueError, match="Unknown session 'ghost'"):
            fn("ghost")


def test_get_state_includes_and_contacts():
    sid = load("box_drop")["session_id"]
    S.mujoco_step(sid, nsteps=1500)
    st = S.mujoco_get_state(sid, include=["bodies", "contacts"])
    assert "qpos" not in st and "sensors" not in st
    assert st["bodies"]["box"]["pos"][2] < 0.1
    assert st["contacts"]["ncon"] >= 3
    total = sum(c["normal_force"] for c in st["contacts"]["contacts"])
    assert total == pytest.approx(9.81, rel=0.05)
    with pytest.raises(ValueError, match="include"):
        S.mujoco_get_state(sid, include=["velocity"])


def test_set_state_roundtrip_and_validation():
    sid = load()["session_id"]
    st = S.mujoco_set_state(sid, qpos=[1.5], qvel=[-0.25], time=2.0)
    assert st["qpos"] == [1.5] and st["qvel"] == [-0.25] and st["time"] == 2.0
    assert st["sensors"]["hinge_pos"] == pytest.approx(1.5)
    with pytest.raises(ValueError, match="nq"):
        S.mujoco_set_state(sid, qpos=[1.0, 2.0])
    with pytest.raises(ValueError, match="nv"):
        S.mujoco_set_state(sid, qvel=[1.0, 2.0])


def test_reset_keyframes():
    sid = load()["session_id"]
    S.mujoco_step(sid, nsteps=100, ctrl=[1.0])
    st = S.mujoco_reset(sid, keyframe="up")
    assert st["qpos"][0] == pytest.approx(3.14159) and st["time"] == 0.0
    assert S.mujoco_reset(sid)["qpos"] == [0.0]
    assert S.mujoco_reset(sid, keyframe=1)["qpos"][0] == pytest.approx(3.14159)
    with pytest.raises(ValueError, match="Unknown keyframe"):
        S.mujoco_reset(sid, keyframe="sideways")
    with pytest.raises(ValueError, match="out of range"):
        S.mujoco_reset(sid, keyframe=7)


def test_instability_detection():
    sid = load()["session_id"]
    with pytest.raises(ValueError, match="non-finite"):
        S.mujoco_set_state(sid, qvel=[float("nan")])
    with pytest.raises(ValueError, match="non-finite"):
        S.mujoco_step(sid, ctrl=[float("inf")])
    S.mujoco_set_state(sid, qvel=[1e11])
    with pytest.raises(ValueError, match="unstable"):
        S.mujoco_step(sid, nsteps=10)


def test_model_info_details():
    sid = load("cartpole")["session_id"]
    info = S.mujoco_model_info(sid)
    joints = {j["name"]: j for j in info["joints"]}
    assert joints["slide"]["type"] == "slide" and joints["hinge"]["type"] == "hinge"
    assert joints["slide"]["range"] == [-0.9, 0.9]
    assert joints["hinge"]["range"] is None
    act = info["actuators"][0]
    assert act["ctrlrange"] == [-1.0, 1.0] and act["gear"] == 10.0
    sensors = {s["name"]: s for s in info["sensors"]}
    assert sensors["slide_pos"]["type"] == "jointpos" and sensors["slide_pos"]["dim"] == 1
    assert info["sizes"]["nbody"] == 3
    assert info["options"]["timestep"] == 0.002


def test_precision_rounding():
    sid = load()["session_id"]
    st = S.mujoco_step(sid, nsteps=37, ctrl=[0.7], precision=3)
    assert all(round(v, 3) == v for v in st["qpos"] + st["qvel"])


def test_sessions_lifecycle():
    a = load()["session_id"]
    b = load("arm2")["session_id"]
    ls = S.mujoco_list_sessions()
    assert ls["count"] == 2
    assert [s["session_id"] for s in ls["sessions"]] == [a, b]
    assert S.mujoco_close_session(a) == {"closed": a, "remaining": [b]}
    with pytest.raises(ValueError, match="Unknown session"):
        S.mujoco_close_session(a)


def test_sample_schema_matches_bundled_files():
    schema = S.mcp._tool_manager.get_tool("mujoco_load_model").parameters["properties"]["sample"]
    assert next(o["enum"] for o in schema["anyOf"] if "enum" in o) == S._samples()


def test_transport_security_accepts_only_loopback_and_configured_hosts():
    loopback = S._transport_security("127.0.0.1", [])
    assert loopback.enable_dns_rebinding_protection
    assert "127.0.0.1:*" in loopback.allowed_hosts
    remote = S._transport_security("0.0.0.0", ["robot.lan"])
    assert {"robot.lan", "robot.lan:*"} <= set(remote.allowed_hosts)
    assert "https://robot.lan" in remote.allowed_origins
    assert not any("0.0.0.0" in h for h in S._transport_security("0.0.0.0", []).allowed_hosts)
