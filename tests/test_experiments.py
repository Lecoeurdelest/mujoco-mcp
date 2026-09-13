"""Generic physics contracts consumed by external control/experiment projects."""

import json

import mujoco
import numpy as np
import pytest

from mujoco_mcp import experiments as E
from mujoco_mcp import server as S


def call(fn, *args, **kwargs):
    return json.loads(fn(*args, **kwargs))


def load(sample="pendulum", **kwargs):
    return call(S.mujoco_load_model, **({"sample": sample} if not kwargs else kwargs))["session_id"]


def test_resting_box_wrench_units_sign_and_torque():
    sid = load("box_drop")
    S.mujoco_step(sid, nsteps=1500)
    wrench = call(S.mujoco_get_wrench, sid, "box")
    assert wrench["source_type"] == "sim"
    assert wrench["n_contacts"] == 4
    assert wrench["force_xyz_N"] == pytest.approx([0, 0, 9.81], abs=1e-5)
    assert wrench["force_N"] == pytest.approx(9.81, abs=1e-5)
    assert wrench["torque_xyz_Nm"] == pytest.approx([0, 0, 0], abs=1e-5)


def test_wrench_includes_descendants_and_all_contacts():
    # More than the 20 contacts in the ordinary get_state display summary.
    children = "".join(
        f'<body pos="{0.12 * i} 0 0"><geom type="sphere" size=".05" mass="1"/></body>'
        for i in range(22)
    )
    sid = load(xml_string=f'''<mujoco><worldbody>
      <geom type="plane" size="5 5 .1"/>
      <body name="assembly" pos="0 0 .049"><joint type="slide" axis="0 0 1"/>
        {children}
      </body></worldbody></mujoco>''')
    wrench = call(S.mujoco_get_wrench, sid, "assembly")
    contacts = call(S.mujoco_get_state, sid, include=["contacts"])["contacts"]
    assert wrench["n_contacts"] == contacts["ncon"] == 22
    assert contacts["listed"] == 20
    assert wrench["force_N"] > sum(c["normal_force"] for c in contacts["contacts"])
    # Symmetric equal loads have a resultant acting at the average child offset.
    assert wrench["torque_xyz_Nm"][1] == pytest.approx(-1.26 * wrench["force_N"])


def test_opposing_jamming_contacts_do_not_cancel_guard_load():
    sid = load(xml_string='''<mujoco><option gravity="0 0 0"/><worldbody>
      <geom type="plane" size="2 2 .1" pos="-.09 0 0" quat="1 0 1 0"/>
      <geom type="plane" size="2 2 .1" pos=".09 0 0" quat="1 0 -1 0"/>
      <body name="part"><freejoint/><geom size=".1" mass="1"/></body>
      </worldbody></mujoco>''')
    wrench = call(S.mujoco_get_wrench, sid, "part")
    assert wrench["n_contacts"] == 2
    assert wrench["force_N"] > 1
    assert np.linalg.norm(wrench["force_xyz_N"]) < 1e-8
    guarded = call(S.mujoco_step_guarded, sid, "part", 1, nsteps=10)
    assert guarded["guard"]["tripped"]
    assert guarded["guard"]["executed_steps"] == 0


def test_guard_stops_at_impact_and_latches_all_step_paths():
    sid = load("box_drop")
    start = call(S.mujoco_get_snapshot, sid)
    result = call(S.mujoco_step_guarded, sid, "box", 20, nsteps=1000, record_every=25)
    guard = result["guard"]
    assert guard["tripped"] and result["guard_triggered"]
    assert guard["peak_force_N"] > 20
    assert 0 < guard["executed_steps"] == result["steps_taken"] < 1000
    assert result["time"] == pytest.approx(result["steps_taken"] * .002)
    assert result["trace"][0]["steps_taken"] == 0
    assert result["trace"][-1]["steps_taken"] == result["steps_taken"]
    assert result["trace"][-1]["guard_triggered"]
    assert result["trace_hash"] == E.digest(result["trace"])
    assert all(frame["peak_force_N"] >= frame["wrench"]["force_N"] for frame in result["trace"])
    for name in ("model_hash", "experiment_hash", "server_code_hash"):
        assert len(result["provenance"][name]) == 64
    session = S.REGISTRY.get(sid)
    stopped_state = E.integration_state(session.model, session.data)
    session.viewer_open = True  # exercise playback preconditions without a GUI
    try:
        for fn, kwargs in (
            (S.mujoco_step, {}),
            (S.mujoco_step_guarded, {"body_name": "box", "force_limit": 1e6}),
            (S.mujoco_set_running, {"running": True}),
        ):
            with pytest.raises(ValueError, match="latched"):
                fn(sid, **kwargs)
    finally:
        session.viewer_open = False
    np.testing.assert_array_equal(E.integration_state(session.model, session.data), stopped_state)
    stopped = call(S.mujoco_get_snapshot, sid)
    S.mujoco_reset(sid)
    S.mujoco_restore_snapshot(sid, stopped)
    assert session.guard_triggered
    S.mujoco_restore_snapshot(sid, start)
    assert not session.guard_triggered
    replay = call(S.mujoco_step_guarded, sid, "box", 20, nsteps=1000, record_every=25)
    assert replay["trace_hash"] == result["trace_hash"]
    assert not call(S.mujoco_reset, sid)["guard_triggered"]


def test_initial_overload_does_not_advance_and_trace_includes_terminal():
    sid = load("box_drop")
    S.mujoco_step(sid, nsteps=1500)
    result = call(S.mujoco_step_guarded, sid, "box", 5, nsteps=100, record_every=10)
    assert result["guard"]["executed_steps"] == 0
    assert result["steps_taken"] == 1500
    assert len(result["trace"]) == 1
    assert result["trace"][0]["guard_triggered"]


def test_trace_terminal_sampling_and_peak_across_unsampled_steps():
    sid = load("box_drop")
    result = call(S.mujoco_step_guarded, sid, "box", 1e6, nsteps=1000, record_every=1000)
    assert len(result["trace"]) == 2
    assert not result["guard"]["tripped"]
    assert result["guard"]["peak_force_N"] > 100
    assert result["guard"]["peak_force_N"] > result["guard"]["force_N"]
    S.mujoco_reset(sid)
    result = call(S.mujoco_step_guarded, sid, "box", 1e6, nsteps=17, record_every=10)
    assert [f["steps_taken"] for f in result["trace"]] == [0, 10, 17]


@pytest.mark.parametrize("kwargs", [
    {"body_name": "missing"}, {"body_name": "world"}, {"force_limit": float("nan")},
    {"force_limit": 0}, {"nsteps": 0}, {"record_every": -1},
    {"nsteps": 10000, "record_every": 1},
])
def test_guard_validates_before_mutation(kwargs):
    sid = load()
    before = call(S.mujoco_get_snapshot, sid)
    args = {"body_name": "pole", "force_limit": 20, "ctrl": [.7], **kwargs}
    with pytest.raises(ValueError):
        S.mujoco_step_guarded(sid, **args)
    assert call(S.mujoco_get_snapshot, sid) == before


def test_seed_noise_and_reset_are_reproducible():
    sid = load()
    config = {"seed": 42, "joint_offsets": {"hinge": .1}, "joint_noise_std": {"hinge": .02},
              "sensor_noise_std": {"hinge_pos": .2}, "wrench_force_noise_std": .1}
    result = call(S.mujoco_configure_experiment, sid, config)
    initial = call(S.mujoco_get_snapshot, sid)
    state = call(S.mujoco_get_state, sid, include=["sensors", "sensors_raw"], precision=12)
    assert state["sensors"]["hinge_pos"] != state["sensors_raw"]["hinge_pos"]
    assert state == call(S.mujoco_get_state, sid, include=["sensors", "sensors_raw"], precision=12)
    wrench = call(S.mujoco_get_wrench, sid, "pole")
    assert wrench["force_N"] == 0
    assert wrench["force_xyz_N"] == [0, 0, 0]
    assert wrench["observed_force_xyz_N"] != [0, 0, 0]
    assert wrench == call(S.mujoco_get_wrench, sid, "pole")
    first = call(S.mujoco_step_guarded, sid, "pole", 20, ctrl=[.5], nsteps=10, record_every=1)
    S.mujoco_reset(sid)
    assert call(S.mujoco_get_snapshot, sid) == initial
    second = call(S.mujoco_step_guarded, sid, "pole", 20, ctrl=[.5], nsteps=10, record_every=1)
    assert first["trace_hash"] == second["trace_hash"]
    assert call(S.mujoco_configure_experiment, sid, config) == result
    changed = call(S.mujoco_configure_experiment, sid, {**config, "seed": 43})
    assert changed["state"]["qpos"] != result["state"]["qpos"]


def test_control_bias_applied_once_and_persists_with_named_updates():
    sid = load("arm2")
    initial = call(S.mujoco_configure_experiment, sid, {"ctrl_bias": [.1, -.2]})["state"]
    assert initial["ctrl"] == [.1, -.2]
    assert initial["commanded_ctrl"] == [0, 0]
    first = call(S.mujoco_step, sid, ctrl=[.5, .4])
    assert first["ctrl"] == [.6, .2]
    assert call(S.mujoco_step, sid)["ctrl"] == [.6, .2]
    assert call(S.mujoco_step, sid, ctrl={"shoulder_motor": .7})["ctrl"] == [.8, .2]
    assert call(S.mujoco_set_state, sid, ctrl={"elbow_motor": .1})["ctrl"] == [.8, -.1]
    assert call(S.mujoco_reset, sid)["ctrl"] == [.1, -.2]
    cleared = call(S.mujoco_configure_experiment, sid, {})["state"]
    assert cleared["ctrl"] == [0, 0]
    assert "commanded_ctrl" not in cleared


@pytest.mark.parametrize("bad", [
    {"geom_friction": {"missing": [.2, .1, .01]}},
    {"geom_friction": {"rod": [-1, .1, .01]}},
    {"geom_friction": {"rod": [.1]}},
    {"joint_offsets": {"missing": .1}},
    {"joint_noise_std": {"hinge": -.1}},
    {"mocap_positions": {"pole": [0, 0, 0]}},
    {"sensor_noise_std": {"missing": 1}},
    {"ctrl_bias": [1, 2]}, {"seed": -1}, {"unknown_option": True},
])
def test_experiment_configuration_is_atomic(bad):
    sid = load()
    S.mujoco_configure_experiment(sid, {"geom_friction": {"rod": [.3, .01, .001]}})
    S.mujoco_step(sid, nsteps=10, ctrl=[.5])
    before = call(S.mujoco_get_snapshot, sid)
    with pytest.raises(ValueError):
        S.mujoco_configure_experiment(sid, bad)
    assert call(S.mujoco_get_snapshot, sid) == before


def test_friction_provenance_and_empty_config_restore_model_defaults():
    sid = load()
    initial = call(S.mujoco_get_provenance, sid)
    result = call(S.mujoco_configure_experiment, sid, {
        "geom_friction": {"rod": [.3, .01, .001]}, "metadata": {"code_commit": "caller-owned"},
    })
    assert result["provenance"]["model_hash"] != initial["model_hash"]
    info = call(S.mujoco_model_info, sid)
    assert next(g for g in info["geoms"] if g["name"] == "rod")["friction"] == [.3, .01, .001]
    assert result["provenance"]["experiment"]["metadata"]["code_commit"] == "caller-owned"
    S.mujoco_configure_experiment(sid, {})
    assert call(S.mujoco_get_provenance, sid)["model_hash"] == initial["model_hash"]


def test_explicit_contact_pair_friction_configuration():
    sid = load(xml_string='''<mujoco><worldbody>
      <geom name="floor" type="plane" size="2 2 .1"/>
      <body name="box" pos="0 0 .049"><freejoint/>
        <geom name="part" type="box" size=".05 .05 .05"/>
      </body></worldbody><contact><pair name="fit" geom1="floor" geom2="part"/></contact>
      </mujoco>''')
    initial = call(S.mujoco_model_info, sid)["contact_pairs"]
    friction = [.2, .3, .01, .001, .002]
    S.mujoco_configure_experiment(sid, {"pair_friction": {"fit": friction}})
    assert call(S.mujoco_model_info, sid)["contact_pairs"][0]["friction"] == friction
    session = S.REGISTRY.get(sid)
    assert session.data.ncon == 4
    np.testing.assert_allclose(session.data.contact[0].friction, friction)
    saved = call(S.mujoco_get_snapshot, sid)
    with pytest.raises(ValueError):
        S.mujoco_configure_experiment(sid, {"pair_friction": {"fit": [1, 2]}})
    assert call(S.mujoco_get_snapshot, sid) == saved
    S.mujoco_configure_experiment(sid, {})
    assert call(S.mujoco_model_info, sid)["contact_pairs"] == initial


def test_mocap_pose_configuration_and_snapshot_activation_state():
    sid = load(xml_string='''<mujoco><worldbody>
      <body name="target" mocap="true"><geom size=".02" contype="0" conaffinity="0"/></body>
      <body name="part"><joint name="j"/><geom size=".1"/></body>
      </worldbody><actuator><general name="drive" joint="j" dyntype="filter" dynprm=".1"/></actuator>
      </mujoco>''')
    assert call(S.mujoco_model_info, sid)["mocap_bodies"] == ["target"]
    S.mujoco_configure_experiment(sid, {"mocap_positions": {"target": [.1, .2, .3]},
                                     "mocap_quaternions": {"target": [0, 0, 0, 1]}})
    session = S.REGISTRY.get(sid)
    initial = call(S.mujoco_get_snapshot, sid)
    S.mujoco_step(sid, nsteps=30, ctrl=[.5])
    saved = call(S.mujoco_get_snapshot, sid)
    assert session.data.act[0] > 0
    S.mujoco_step(sid, nsteps=40, ctrl=[-.1])
    expected = call(S.mujoco_get_snapshot, sid)
    S.mujoco_restore_snapshot(sid, saved)
    assert call(S.mujoco_get_snapshot, sid) == saved
    S.mujoco_step(sid, nsteps=40, ctrl=[-.1])
    assert call(S.mujoco_get_snapshot, sid) == expected
    S.mujoco_reset(sid)
    assert call(S.mujoco_get_snapshot, sid) == initial
    assert session.data.mocap_pos[0].tolist() == [.1, .2, .3]
    assert session.data.mocap_quat[0].tolist() == [0, 0, 0, 1]


@pytest.mark.parametrize("change", [
    {"model_hash": "different"}, {"experiment_hash": "different"}, {"mujoco_version": "different"},
    {"state_spec": 0}, {"schema_version": 2}, {"state": [0]}, {"state": [float("nan")]},
])
def test_incompatible_snapshot_rejected_without_mutation(change):
    sid = load()
    original = call(S.mujoco_get_snapshot, sid)
    with pytest.raises(ValueError):
        S.mujoco_restore_snapshot(sid, {**original, **change})
    assert call(S.mujoco_get_snapshot, sid) == original


def test_snapshot_contact_continuation_preserves_warmstart():
    sid = load("box_drop")
    S.mujoco_step(sid, nsteps=160)
    saved = call(S.mujoco_get_snapshot, sid)
    session = S.REGISTRY.get(sid)
    assert np.linalg.norm(session.data.qacc_warmstart) > 0
    S.mujoco_step_guarded(sid, "box", 1e6, nsteps=20)
    expected = call(S.mujoco_get_snapshot, sid)
    S.mujoco_restore_snapshot(sid, saved)
    assert call(S.mujoco_get_snapshot, sid) == saved
    S.mujoco_step_guarded(sid, "box", 1e6, nsteps=20)
    assert call(S.mujoco_get_snapshot, sid) == expected


def test_configuration_and_snapshot_pause_requirements():
    sid = load()
    saved = call(S.mujoco_get_snapshot, sid)
    session = S.REGISTRY.get(sid)
    session.viewer_open = True
    with pytest.raises(ValueError, match="Close the viewer"):
        S.mujoco_configure_experiment(sid, {})
    session.running = True
    with pytest.raises(ValueError, match="Pause"):
        S.mujoco_get_snapshot(sid)
    with pytest.raises(ValueError, match="Pause"):
        S.mujoco_restore_snapshot(sid, saved)
    with pytest.raises(ValueError, match="Pause"):
        S.mujoco_step_guarded(sid, "pole", 20)
    session.viewer_open = session.running = False


def test_unstable_guarded_run_latches_error_until_reset():
    sid = load()
    S.mujoco_set_state(sid, qvel=[1e11])
    with pytest.raises(ValueError, match="instability"):
        S.mujoco_step_guarded(sid, "pole", 20)
    assert call(S.mujoco_get_state, sid)["runtime_error"]
    with pytest.raises(ValueError, match="reset"):
        S.mujoco_step(sid)
    assert call(S.mujoco_reset, sid)["runtime_error"] is None
