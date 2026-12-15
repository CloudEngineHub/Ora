"""Hardware calibration, reset determinism, and camera projection contracts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from ora.sim.abc.hardware import (
    VARIANT_LABELS,
    YamVariantCfg,
    all_yam_variants,
    sample_yam_variant,
)
from ora.sim.abc.scene import AbcSceneCfg

pytestmark = pytest.mark.cpu


def test_camera_source_bytes_match_pinned_provenance():
    source = Path(__file__).resolve().parents[3] / "sim/abc/models/stations/i2rt"
    manifest = json.loads((source / "provenance.json").read_text())
    for filename, item in manifest["files"].items():
        data = (source / filename).read_bytes()
        assert hashlib.sha256(data).hexdigest() == item["sha256"]
        if "derived_from" in item:  # our mounts, trimmed from a pinned i2rt mesh (hash recorded)
            assert len(item["source_sha256"]) == 64
        else:
            assert len(data) == item["size_bytes"]
            assert manifest["revision"] in item["source_url"]
    models = source.parents[1]
    for bundle in ("cameras", "platforms/linearbot"):
        root = models / bundle
        for filename, item in json.loads((root / "provenance.json").read_text())["files"].items():
            assert hashlib.sha256((root / filename).read_bytes()).hexdigest() == item["sha256"]


def test_hardware_sampling_replays_and_does_not_consume_numpy_global_rng():
    variants = all_yam_variants()
    np.random.seed(88)
    before = np.random.get_state()
    names = [sample_yam_variant(variants, seed).name for seed in range(1000)]
    after = np.random.get_state()
    assert set(names) == set(VARIANT_LABELS)
    for a, b in zip(before, after, strict=True):
        np.testing.assert_equal(a, b)
    assert names == [sample_yam_variant(variants, seed).name for seed in range(1000)]
    assert all(abs(names.count(name) - 1000 / len(VARIANT_LABELS)) < 50 for name in VARIANT_LABELS)
    assert all(sample_yam_variant((variants[2],), seed) == variants[2] for seed in range(20))
    with pytest.raises(ValueError, match="At least one"):
        sample_yam_variant((), 1)


def test_variant_config_is_replayable_and_nominal_mounts_are_identified():
    for cfg in all_yam_variants():
        restored = YamVariantCfg.model_validate_json(cfg.model_dump_json())
        assert restored.metadata() == cfg.metadata()
    zed = YamVariantCfg(name="yam_cell_zed").resolved_cameras()
    assert all("Visually fitted" in camera.provenance for camera in zed.values())
    molmo = YamVariantCfg(name="molmoact2").resolved_cameras()
    assert "nominal" in molmo["top"].provenance
    with pytest.raises(ValueError):
        YamVariantCfg(name="unknown")
    with pytest.raises(ValueError, match="unit length"):
        molmo["top"].model_validate(molmo["top"].model_dump() | {"quaternion": [0, 0, 0, 0]})


@pytest.mark.parametrize("variant", all_yam_variants()[1:], ids=list(VARIANT_LABELS)[1:])
def test_intrinsics_scale_uniformly_and_reject_wrong_sensor_aspect(variant):
    for camera in variant.resolved_cameras().values():
        width, height = camera.resolution
        scaled = camera.intrinsics_at((height // 2, width // 2))
        np.testing.assert_allclose(scaled["focal_pixels"], np.array(camera.focal_pixels) / 2)
        np.testing.assert_allclose(scaled["principal_pixels"], np.array(camera.principal_pixels) / 2)
        with pytest.raises(ValueError, match="Camera requires.*got 600x450"):
            camera.intrinsics_at((450, 600))


@pytest.mark.parametrize("variant", all_yam_variants(), ids=list(VARIANT_LABELS))
def test_native_render_sizes_match_calibration_before_allocating_views(monkeypatch, variant):
    mujoco = pytest.importorskip("mujoco")
    pytest.importorskip("abc_sim")

    allocated = []

    def renderer(model, *, height, width):
        allocated.append((height, width))
        return SimpleNamespace(
            close=lambda: None,
            _gl_context=SimpleNamespace(make_current=lambda: None),
        )

    monkeypatch.setattr(mujoco, "Renderer", renderer)
    scene_cfg = AbcSceneCfg(variant=variant)
    scene = scene_cfg.module_cls(scene_cfg)
    native = scene.make_env("put_plastic_bottles_in_bin")
    try:
        expected = variant.default_camera_sizes().get("top", (480, 640))
        assert set(allocated) == {expected}
        assert (native._camera_height, native._camera_width) == expected
    finally:
        native.close()
    if variant.name != "abc_crank":
        with pytest.raises(ValueError, match="Camera requires"):
            scene.make_env("put_plastic_bottles_in_bin", camera_size=(480, 640))


def test_direct_hardware_constructor_rejects_unconfigured_native_viewports():
    pytest.importorskip("abc_sim")
    from ora.sim.abc.grippers import YamGripperCfg
    from ora.sim.abc.tasks.gripper_env import LinearGripperEnv

    with pytest.raises(ValueError, match="Camera requires"):
        LinearGripperEnv(gripper_cfg=YamGripperCfg(), variant_cfg=YamVariantCfg(name="yam_cell_zed"))


@pytest.mark.parametrize("variant", all_yam_variants(), ids=list(VARIANT_LABELS))
def test_scene_preserves_caller_factory_construction_options(monkeypatch, variant):
    pytest.importorskip("abc_sim")
    import abc_sim

    native = Mock()
    monkeypatch.setattr(abc_sim, "make_env", native)
    cfg = AbcSceneCfg(variant=variant)
    caller = Mock(side_effect=lambda task, **options: abc_sim.make_env(task=task, seed=23, **options))
    cfg.module_cls(cfg).make_env("inhand_transfer_item_to_other_side", default_factory=caller, render_cameras=False)
    caller.assert_called_once()
    assert native.call_args.kwargs["seed"] == 23
    assert native.call_args.kwargs["environment_factory"].keywords["variant_cfg"] == cfg.variant


@pytest.mark.parametrize("variant", all_yam_variants(), ids=list(VARIANT_LABELS))
@pytest.mark.parametrize("use_caller_factory", [False, True])
def test_native_task_factory_receives_selected_hardware(variant, use_caller_factory):
    abc_sim = pytest.importorskip("abc_sim")

    def caller(task, **options):
        return abc_sim.make_env(task, render_cameras=False, **options)

    cfg = AbcSceneCfg(variant=variant)
    env = cfg.module_cls(cfg).make_env(
        "put_plastic_bottles_in_bin",
        default_factory=caller if use_caller_factory else None,
        render_cameras=False,
    )
    try:
        if variant.name == "abc_crank":
            from abc_sim.env import MuJoCoYAMEnv

            assert type(env) is MuJoCoYAMEnv
        else:
            variant.module_cls(variant).validate_model(env.model)
    finally:
        env.close()


def test_explicit_crank_variant_preserves_native_environment():
    abc_sim = pytest.importorskip("abc_sim")
    from abc_sim.env import MuJoCoYAMEnv

    cfg = AbcSceneCfg(variant=YamVariantCfg(name="abc_crank"))
    baseline = abc_sim.make_env("put_plastic_bottles_in_bin", render_cameras=False, chunk_dim=1)
    env = cfg.module_cls(cfg).make_env("put_plastic_bottles_in_bin", render_cameras=False, chunk_dim=1)
    try:
        assert type(env) is MuJoCoYAMEnv
        baseline.reset(seed=11)
        env.reset(seed=11)
        assert env.get_state().shape == (14,)
        np.testing.assert_array_equal(env.data.qpos, baseline.data.qpos)
        np.testing.assert_array_equal(env.model.actuator_ctrlrange, baseline.model.actuator_ctrlrange)
        np.testing.assert_array_equal(env.model.cam_quat, baseline.model.cam_quat)
    finally:
        env.close()
        baseline.close()


@pytest.fixture
def make_scene():
    pytest.importorskip("abc_sim")
    pytest.importorskip("mujoco")
    environments = []

    def create(variant, task="reasoning_pnp_tic_tac_toe"):
        cfg = AbcSceneCfg(variant=variant)
        env = cfg.module_cls(cfg).make_env(task, render_cameras=False, chunk_dim=1)
        environments.append(env)
        env.reset(seed=11, randomize=task == "spell_random_4_appearance")
        return env

    yield create
    for env in environments:
        env.close()


@pytest.mark.parametrize("variant", all_yam_variants(), ids=list(VARIANT_LABELS))
def test_variants_preserve_task_state_action_names_and_replay_after_xml_reload(make_scene, variant):
    import mujoco

    env = make_scene(variant)
    state = env.get_state().copy()
    initial = env.data.qpos.copy()
    cameras = env.model.cam_quat.copy()
    for side in ("left", "right"):
        for index in range(1, 7):
            assert env.model.joint(f"{side}_joint{index}").id >= 0
        assert env.model.site(f"{side}_grasp_site").id >= 0
    assert state.shape == (14,)
    assert "Tic-tac-toe" in env.prompt
    assert np.isfinite(initial).all()
    env.data.joint("ttt_x_0_joint").qpos[0] += 0.1
    env.reset(seed=11, randomize=False)
    np.testing.assert_array_equal(env.data.qpos, initial)
    if variant.name != "abc_crank":
        spec = mujoco.MjSpec.from_file(str(env._scene_xml))
        spec.meshdir = str((env._scene_xml.parent / spec.meshdir).resolve())
        spec.texturedir = str((env._scene_xml.parent / spec.texturedir).resolve())
        env.reload_from_xml(spec.to_xml())
        env.reset(seed=11, randomize=False)
        np.testing.assert_array_equal(env.data.qpos, initial)
        np.testing.assert_allclose(env.model.cam_quat, cameras, rtol=0, atol=1e-15)
        variant.module_cls(variant).validate_model(env.model)


@pytest.mark.parametrize("variant", [None, *all_yam_variants()[1:]], ids=["linear", *list(VARIANT_LABELS)[1:]])
def test_hardware_metadata_survives_drawer_scene_rebuild_and_reset(variant):
    pytest.importorskip("abc_sim")
    mujoco = pytest.importorskip("mujoco")
    if variant is not None:
        camera = variant.resolved_cameras()["top"]
        camera = camera.model_copy(update={"provenance": 'Calibration "quoted" & <measured>\nsecond line'})
        variant = variant.model_copy(update={"cameras": {"top": camera}})
    cfg = AbcSceneCfg(variant=variant)
    env = cfg.module_cls(cfg).make_env("multi_drawer_search_2_shaped", render_cameras=False, chunk_dim=1)
    try:
        cameras = env.model.cam_intrinsic.copy()
        for seed in (11, 19, 11):
            env.reset(seed=seed)
            assert np.isfinite(env.data.qpos).all()
            np.testing.assert_array_equal(env.model.cam_intrinsic, cameras)
            marker = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_TEXT, "one_model_gripper")
            assert marker >= 0
            start, size = env.model.text_adr[marker], env.model.text_size[marker]
            identity = bytes(env.model.text_data[start : start + size]).rstrip(b"\0").decode()
            assert identity == env.gripper_cfg.model_dump_json()
            if variant is not None:
                variant.module_cls(variant).validate_model(env.model)
    finally:
        env.close()


def test_d405_mounts_match_cad_after_frame_conversion_and_camera_rays_point_into_workspace(make_scene):
    import mujoco

    cfg = YamVariantCfg(name="yam_cell_d405")
    env = make_scene(cfg)
    model, data = env.model, env.data
    for name, camera in cfg.resolved_cameras().items():
        cid = model.camera(name).id
        if name == "top":
            midpoint = (data.body("left_arm").xpos + data.body("right_arm").xpos) / 2
            np.testing.assert_allclose(data.cam_xpos[cid] - midpoint, camera.position, atol=1e-12)
            ray = -data.cam_xmat[cid].reshape(3, 3)[:, 2]
            assert ray[0] > 0
            assert ray[2] < -0.8
        else:
            parent = data.body(f"{name}_link_6")
            r = parent.xmat.reshape(3, 3)
            np.testing.assert_allclose(r.T @ (data.cam_xpos[cid] - parent.xpos), camera.position, atol=1e-12)
            optical = np.empty(9)
            mujoco.mju_quat2Mat(optical, np.array(camera.quaternion))
            # MuJoCo's viewing -Z becomes the OpenCV optical +Z.
            np.testing.assert_allclose(-data.cam_xmat[cid].reshape(3, 3)[:, 2], r @ optical.reshape(3, 3)[:, 2])
        assert model.geom(f"{name}_cam_col").contype[0] == 1
        assert model.geom(f"{name}_cam_col").conaffinity[0] == 1
        assert model.geom(f"{name}_cam_col").group[0] == 3
        assert model.geom(f"{name}_camera_front_shell").type[0] == mujoco.mjtGeom.mjGEOM_MESH


def test_portable_station_removes_enclosure_and_preserves_task_support(make_scene):
    cell = make_scene(YamVariantCfg(name="yam_cell_d405"))
    portable = make_scene(YamVariantCfg(name="abc_box_d405"))
    assert cell.model.geom("back_wall_collision").contype[0] != 0
    with pytest.raises(KeyError):
        portable.model.geom("back_wall_collision")
    for name in ("table_plane", "ttt_x_0_geom"):
        np.testing.assert_array_equal(cell.model.geom(name).size, portable.model.geom(name).size)
    np.testing.assert_array_equal(cell.data.qpos, portable.data.qpos)


@pytest.mark.parametrize(
    ("name", "height", "parts"),
    [
        ("linearbot", 0.945, ("linear_lift", "motor2_tire", "base_white_panels")),
        ("molmoact2", 0.9205, ("rail_2060", "camera_pole", "ball_head")),
    ],
)
def test_platform_keeps_arm_height_and_task_table_with_its_own_top_camera(make_scene, name, height, parts):
    cell = make_scene(YamVariantCfg(name="yam_cell_d405"))
    env = make_scene(YamVariantCfg(name=name))
    for body in ("left_arm", "right_arm"):  # same arm bases (table height), same action frame
        np.testing.assert_array_equal(cell.data.body(body).xpos, env.data.body(body).xpos)
    np.testing.assert_array_equal(cell.model.geom("table_plane").size, env.model.geom("table_plane").size)
    with pytest.raises(KeyError):
        env.model.geom("back_wall_collision")
    midpoint = (env.data.body("left_arm").xpos + env.data.body("right_arm").xpos) / 2
    np.testing.assert_allclose(env.data.cam_xpos[env.model.camera("top").id][2] - midpoint[2], height, atol=1e-4)
    for part in parts:
        geom = env.model.geom(f"{name}_platform_{part}")
        assert geom.contype[0] == geom.conaffinity[0] == 0


def test_calibration_override_is_compiled_and_rejects_wrong_cached_model(make_scene):
    cfg = YamVariantCfg(name="yam_cell_d405")
    original = make_scene(cfg)
    top = cfg.resolved_cameras()["top"]
    adjusted = top.model_validate(top.model_dump() | {"position": [-0.1, 0, 1.0], "focal_pixels": [1000, 1000]})
    override = YamVariantCfg(name=cfg.name, cameras={"top": adjusted})
    replacement = make_scene(override)
    assert not np.array_equal(original.model.cam_intrinsic, replacement.model.cam_intrinsic)
    with pytest.raises(ValueError, match="does not match"):
        replacement.reload_from_model(original.model)


@pytest.mark.parametrize("name", ["yam_cell_d405", "yam_cell_zed", "molmoact2", "linearbot"])
def test_mujoco_projection_preserves_focal_lengths_and_off_axis_principal_point(make_scene, name):
    import mujoco

    cfg = YamVariantCfg(name=name)
    # Exercise asymmetric principal points and unequal fx/fy, hidden by centred camera defaults.
    replacements = {
        key: camera.model_validate(
            camera.model_dump() | {"principal_pixels": [camera.resolution[0] * 0.54, camera.resolution[1] * 0.43]}
        )
        for key, camera in cfg.resolved_cameras().items()
    }
    cfg = YamVariantCfg(name=name, cameras=replacements)
    env = make_scene(cfg)
    scene = mujoco.MjvScene(env.model, maxgeom=10000)
    view = mujoco.MjvCamera()
    view.type = mujoco.mjtCamera.mjCAMERA_FIXED
    for name, camera in replacements.items():
        view.fixedcamid = env.model.camera(name).id
        mujoco.mjv_updateScene(env.model, env.data, mujoco.MjvOption(), None, view, mujoco.mjtCatBit.mjCAT_ALL, scene)
        gl = scene.camera[0]
        for factor in (2, 4):
            width, height = (value // factor for value in camera.resolution)
            horizontal = 2 * gl.frustum_width
            vertical = gl.frustum_top - gl.frustum_bottom
            k = camera.intrinsics_at((height, width))
            fx, fy = k["focal_pixels"]
            cx, cy = k["principal_pixels"]
            # Recover pixels from the actual MuJoCo/OpenGL frustum in OpenCV optical axes.
            for x, y, z in ((0, 0, 1), (-0.3, 0.2, 1.5), (0.4, -0.1, 2)):
                u = width * (gl.frustum_near * x / z - gl.frustum_center + gl.frustum_width) / horizontal
                v = height * (gl.frustum_top + gl.frustum_near * y / z) / vertical
                np.testing.assert_allclose((u, v), (fx * x / z + cx, fy * y / z + cy), atol=1e-4)


@pytest.mark.parametrize("name", ["yam_cell_d405", "yam_cell_zed", "abc_box_d405", "molmoact2", "linearbot"])
def test_spelling_randomizer_preserves_hardware_after_cached_resets(make_scene, name):
    cfg = YamVariantCfg(name=name)
    env = make_scene(cfg, "spell_random_4_appearance")
    states = []
    for seed in (8, 9, 8):
        env.forget_arm_state()
        env.reset(seed=seed, randomize=True)
        cfg.module_cls(cfg).validate_model(env.model)
        assert env.model.camera("top").id >= 0
        states.append(env.data.qpos.copy())
    np.testing.assert_array_equal(states[0], states[2])


def test_zed_optics_and_pose_reproduce_robodojo_alignment(make_scene):
    from scipy.spatial.transform import Rotation

    env = make_scene(YamVariantCfg(name="yam_cell_zed"))
    midpoint = (env.data.body("left_arm").xpos + env.data.body("right_arm").xpos) / 2
    w_to_p = Rotation.from_euler("z", -90, degrees=True)
    head_rotation = w_to_p * Rotation.from_euler("x", 45, degrees=True)
    source_head = np.array([-0.06, -0.6664948803978528, 1.7098205295851616])
    source_base = np.array([0, -0.5, 0.7745])
    np.testing.assert_allclose(env.data.camera("top").xpos, midpoint + w_to_p.apply(source_head - source_base))
    np.testing.assert_allclose(env.data.camera("top").xmat.reshape(3, 3), head_rotation.as_matrix(), atol=1e-12)
    fixed = Rotation.from_euler("x", 2.26798)
    fit = Rotation.from_quat(
        [0.98768495584249, 0.15643392894807712, -0.0004095440039534331, -0.00258575907528707],
        scalar_first=True,
    )
    flange = Rotation.from_euler("z", 180, degrees=True)
    expected_position = flange.apply([0.0017, -0.095, 0.0617]) + [0, 0, 0.0003]
    expected_position += flange.apply(fixed.apply([0, 0.0224, -0.0113]))
    for side in ("left", "right"):
        parent = env.data.body(f"{side}_link_6")
        rotation = Rotation.from_matrix(parent.xmat.reshape(3, 3))
        camera = env.data.camera(side)
        np.testing.assert_allclose(camera.xpos, parent.xpos + rotation.apply(expected_position), atol=1e-12)
        np.testing.assert_allclose(camera.xmat.reshape(3, 3), (rotation * flange * fixed * fit).as_matrix(), atol=1e-12)
    for camera in ("top", "left", "right"):
        index = env.model.camera(camera).id
        intrinsic = env.model.cam_intrinsic[index]
        sensor = env.model.cam_sensorsize[index]
        resolution = env.model.cam_resolution[index]
        np.testing.assert_allclose(intrinsic[:2] / sensor * resolution, [2200 / 3] * 2, rtol=1e-6)
