"""Real-scene coverage for selectable grippers across the reasoning catalogue."""

from __future__ import annotations

import pytest

pytest.importorskip("abc_sim", reason="Requires the declared envs/abc-sim environment.")

import mujoco
import numpy as np

from ora.sim.abc.grippers import YamGripperCfg
from ora.sim.abc.scene import AbcSceneCfg, compose_grippers
from ora.sim.abc.tasks.reasoning_pnp.registry import V1_GROUP_MODULES, collect_group_tasks

_TASKS = {task.sim_task_spec.name: task for task in collect_group_tasks(V1_GROUP_MODULES)}
assert len(_TASKS) == 62
_CONTROL = "reasoning_pnp_ctrl_move_one_colored_cube"
# Cover each scene family in routine CI: welded clues, varied shapes, bars,
# towers, and the fixed stack. Certification checks composition on every scene.
_GRIPPER_REGRESSIONS = {
    _CONTROL,
    "reasoning_pnp_a_clear_passage",
    "reasoning_pnp_b_sort_by_shape",
    "reasoning_pnp_c_multicolor_order",
    "reasoning_pnp_d_change_unit",
    "reasoning_pnp_e_fill_gap",
    "reasoning_pnp_f_castle_path",
    "stack_mixed_shapes",
}
assert _GRIPPER_REGRESSIONS <= _TASKS.keys()


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=[] if name in _GRIPPER_REGRESSIONS else pytest.mark.reasoning_pnp_validation)
        for name in sorted(_TASKS)
    ],
)
def test_default_linear_gripper_preserves_arm_camera_and_object_frames(name):
    reference = mujoco.MjModel.from_xml_path(str(_TASKS[name].scene_task_spec.scene_xml))
    reference_data = mujoco.MjData(reference)
    mujoco.mj_forward(reference, reference_data)
    cfg = AbcSceneCfg()
    env = cfg.module_cls(cfg).make_env(name, render_cameras=False)
    try:
        model, data = env.model, env.data
        mujoco.mj_forward(model, data)
        assert (model.nq, model.nv, model.nu, model.nkey) == (reference.nq, reference.nv, reference.nu, reference.nkey)
        for camera in ("top", "left", "right"):
            np.testing.assert_allclose(data.camera(camera).xpos, reference_data.camera(camera).xpos, atol=1e-9)
            np.testing.assert_allclose(data.camera(camera).xmat, reference_data.camera(camera).xmat, atol=1e-9)
        for side in ("left", "right"):
            for site in ("tcp_site", "grasp_site"):
                name_ = f"{side}_{site}"
                np.testing.assert_allclose(data.site(name_).xpos, reference_data.site(name_).xpos, atol=1e-8)
                np.testing.assert_allclose(data.site(name_).xmat, reference_data.site(name_).xmat, atol=1e-8)
            assert model.body(f"{side}_gripper_base").mass[0] == pytest.approx(0.553219)
            assert model.body(f"{side}_link_6").mass[0] == pytest.approx(1e-6)
        for joint in range(reference.njnt):
            name_ = reference.joint(joint).name
            if "finger" in name_:
                continue
            np.testing.assert_allclose(model.joint(name_).axis, reference.joint(joint).axis, atol=1e-12)
            np.testing.assert_allclose(model.joint(name_).range, reference.joint(joint).range, atol=1e-12)
            np.testing.assert_allclose(data.joint(name_).qpos, reference_data.joint(joint).qpos, atol=1e-12)
        env.reset(seed=3)
        target = env.get_state().copy()
        target[[6, 13]] = 1
        env.step(target)
        for side in ("left", "right"):
            np.testing.assert_allclose(env.data.actuator(f"{side}_gripper").ctrl, 0.0475)
        assert np.isfinite(env.data.qpos).all()
    finally:
        env.close()


def test_reset_reload_and_cached_model_keep_linear_fingers():
    cfg = AbcSceneCfg()
    env = cfg.module_cls(cfg).make_env(_CONTROL, render_cameras=False)
    try:
        for seed, opened in ((0, True), (1, False), (2, True)):
            env.reset(seed=seed)
            target = env.get_state().copy()
            target[[6, 13]] = float(opened)
            env._set_qpos_from_state(target)
            for side in ("left", "right"):
                for finger in ("left", "right"):
                    np.testing.assert_allclose(env.data.joint(f"{side}_{finger}_finger").qpos, 0.0475 * opened)
        xml = env._scene_xml_string
        for reload in (lambda: env.reload_from_xml(xml), lambda: env.reload_from_model(env.model)):
            reload()
            env.reset(seed=4)
            assert env.model.body("left_gripper_base").mass[0] == pytest.approx(0.553219)
            assert np.isfinite(env.data.qpos).all()
        legacy = mujoco.MjModel.from_xml_path(str(_TASKS[_CONTROL].scene_task_spec.scene_xml))
        with pytest.raises(ValueError, match="unconfigured cached model"):
            env.reload_from_model(legacy)
    finally:
        env.close()


@pytest.mark.parametrize("source_kind", ["direct", "serialized", "reserved"])
def test_named_keyframes_survive_actuator_reordering_and_finger_coupling(source_kind):
    spec = mujoco.MjSpec.from_file(str(_TASKS[_CONTROL].scene_task_spec.scene_xml))
    base = _TASKS[_CONTROL].scene_task_spec.scene_xml.parent
    for directory in ("meshdir", "texturedir"):
        setattr(spec, directory, str((base / getattr(spec, directory)).resolve()))
    source = spec.compile()
    qpos = source.key_qpos[0].copy()
    qvel = np.arange(source.nv, dtype=float) / 1000
    ctrl = np.arange(source.nu, dtype=float) / 100
    for side in ("left", "right"):
        qpos[source.joint(f"{side}_left_finger").qposadr[0]] = 0.03
        qpos[source.joint(f"{side}_right_finger").qposadr[0]] = -0.03
    spec.add_key(name="sentinel", qpos=qpos, qvel=qvel, ctrl=ctrl, time=0.5)
    if source_kind == "reserved":
        spec.nkey = len(spec.keys) + 2
    if source_kind != "direct":
        spec = mujoco.MjSpec.from_string(spec.to_xml())
    source = spec.compile()
    composed = compose_grippers(spec, YamGripperCfg())
    result = composed.compile()
    assert result.nkey == source.nkey
    assert [result.key(i).name for i in range(result.nkey)] == [source.key(i).name for i in range(source.nkey)]
    assert result.key("sentinel").time == pytest.approx(0.5)
    for joint in range(source.njnt):
        name = source.joint(joint).name
        old, new = source.joint(name), result.joint(name)
        if name.endswith("_right_finger"):
            old = source.joint(name.replace("_right_finger", "_left_finger"))
        width = 7 if old.type[0] == mujoco.mjtJoint.mjJNT_FREE else 1
        np.testing.assert_allclose(
            result.key("sentinel").qpos[new.qposadr[0] : new.qposadr[0] + width],
            source.key("sentinel").qpos[old.qposadr[0] : old.qposadr[0] + width],
        )
        width = 6 if old.type[0] == mujoco.mjtJoint.mjJNT_FREE else 1
        np.testing.assert_allclose(
            result.key("sentinel").qvel[new.dofadr[0] : new.dofadr[0] + width],
            source.key("sentinel").qvel[old.dofadr[0] : old.dofadr[0] + width],
        )
    for actuator in range(source.nu):
        name = source.actuator(actuator).name
        assert result.key("sentinel").ctrl[result.actuator(name).id] == source.key("sentinel").ctrl[actuator]
    serialized = composed.to_xml()
    assert compose_grippers(composed, YamGripperCfg()).to_xml() == serialized
    with pytest.raises(ValueError, match="different gripper configuration"):
        compose_grippers(composed, YamGripperCfg(kp=250))


def test_explicit_scene_preserves_legacy_model():
    cfg = AbcSceneCfg(gripper="scene")
    env = cfg.module_cls(cfg).make_env(_CONTROL, render_cameras=False)
    try:
        source = mujoco.MjModel.from_xml_path(str(_TASKS[_CONTROL].scene_task_spec.scene_xml))
        np.testing.assert_array_equal(env.model.body_mass, source.body_mass)
        np.testing.assert_array_equal(env.model.eq_data, source.eq_data)
        np.testing.assert_array_equal(env.model.actuator_ctrlrange, source.actuator_ctrlrange)
        assert mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "left_gripper_base") == -1
    finally:
        env.close()



def test_native_reset_preserves_distinct_measured_finger_coordinates():
    cfg = AbcSceneCfg()
    env = cfg.module_cls(cfg).make_env(_CONTROL, render_cameras=False)
    measured = {
        "left_left_finger": 0.011,
        "left_right_finger": 0.037,
        "right_left_finger": 0.023,
        "right_right_finger": 0.041,
    }
    try:
        env.reset(seed=3, randomize=False)
        for joint, position in measured.items():
            env.data.joint(joint).qpos[:] = position
        env.reset(seed=4, randomize=False, options={"keep_arm_state": True})
        for joint, position in measured.items():
            np.testing.assert_array_equal(env.data.joint(joint).qpos, [position])
    finally:
        env.close()
