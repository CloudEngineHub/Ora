"""Offline source-parity and physics checks for the vendored linear gripper."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from ora.sim.abc.grippers import YamGripperCfg

if importlib.util.find_spec("pytest") is not None:
    import pytest

    pytestmark = pytest.mark.cpu


class AssetTests(unittest.TestCase):
    def test_provenance_covers_every_upstream_file(self):
        bundle = YamGripperCfg().xml_path.parent
        provenance = json.loads((bundle / "provenance.json").read_text())
        self.assertEqual(provenance["repository"], "https://github.com/i2rt-robotics/i2rt")
        self.assertEqual(provenance["revision"], "570ef66681ff12bd8298aba34084307cfecc9f05")
        self.assertEqual(provenance["license"], "MIT")
        paths = {str(path.relative_to(bundle)) for path in bundle.rglob("*") if path.is_file()}
        self.assertEqual(paths, {*provenance["files"], "provenance.json"})
        for name, metadata in provenance["files"].items():
            with self.subTest(file=name):
                data = (bundle / name).read_bytes()
                self.assertEqual(len(data), metadata["size_bytes"])
                self.assertEqual(hashlib.sha256(data).hexdigest(), metadata["sha256"])
                git_blob = b"blob " + str(len(data)).encode() + b"\0" + data
                self.assertEqual(hashlib.sha1(git_blob).hexdigest(), metadata["git_blob_sha1"])
                source_path = name if name == "LICENSE" else f"i2rt/robot_models/gripper/linear_4310/{name}"
                self.assertEqual(
                    metadata["source_url"],
                    f"https://raw.githubusercontent.com/i2rt-robotics/i2rt/{provenance['revision']}/{source_path}",
                )

    def test_all_mesh_references_are_local_and_manifested(self):
        cfg = YamGripperCfg()
        root = ET.parse(cfg.xml_path).getroot()
        meshdir = Path(root.find("compiler").attrib["meshdir"])
        meshes = {str(meshdir / mesh.attrib["file"]) for mesh in root.findall("./asset/mesh")}
        self.assertEqual(meshes, {"assets/gripper.stl", "assets/tip_left.stl", "assets/tip_right.stl"})
        manifest = json.loads((cfg.xml_path.parent / "provenance.json").read_text())
        self.assertTrue(meshes <= manifest["files"].keys())
        self.assertIn("MIT License", (cfg.xml_path.parent / "LICENSE").read_text())

    def test_collision_parts_identify_the_pinned_visual_sources(self):
        cfg = YamGripperCfg()
        path = cfg.xml_path.parents[2] / "gripper_collisions" / "linear_4310.json"
        parts = json.loads(path.read_text())
        self.assertEqual(parts["frame"], "finger body")
        self.assertEqual(set(parts["fingers"]), {"tip_left", "tip_right"})
        for name, digest in parts["source_sha256"].items():
            asset = cfg.xml_path.parent / "assets" / f"{name}.stl"
            self.assertEqual(hashlib.sha256(asset.read_bytes()).hexdigest(), digest)

    def test_config_is_serializable_and_rejects_unsupported_variants(self):
        cfg = YamGripperCfg(kp=250, kv=10)
        self.assertEqual(YamGripperCfg.model_validate_json(cfg.model_dump_json()), cfg)
        for values in (
            {"model": "crank_4310"},
            {"model": "../../untrusted"},
            {"kp": 0},
            {"kp": float("inf")},
            {"kv": -1},
            {"kv": float("nan")},
            {"unknown": True},
        ):
            with self.subTest(values=values), self.assertRaises(ValidationError):
                YamGripperCfg(**values)


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "Requires the declared envs/abc-sim environment.")
class GripperTests(unittest.TestCase):
    def setUp(self):
        import mujoco

        self.mujoco = mujoco
        self.cfg = YamGripperCfg()
        self.gripper = self.cfg.module_cls(self.cfg)

    def _source(self):
        return self.mujoco.MjModel.from_xml_path(str(self.cfg.xml_path))

    def _vertices(self, model, data, geom_id):
        mesh_id = model.geom_dataid[geom_id]
        start, count = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
        vertices = model.mesh_vert[start : start + count]
        return vertices @ data.geom_xmat[geom_id].reshape(3, 3).T + data.geom_xpos[geom_id]

    def _pad_gap(self, model, data):
        pads = []
        for name in ("link_left_finger_visual", "link_right_finger_visual"):
            vertices = self._vertices(model, data, model.geom(name).id)
            pads.append(vertices[vertices[:, 2] < -0.14])
        return pads[1][:, 1].min() - pads[0][:, 1].max()

    def test_component_preserves_source_geometry_inertias_joints_and_sites(self):
        reference = self._source()
        actual = self.gripper.build_spec().compile()
        self.assertEqual((actual.nq, actual.nv, actual.nu), (2, 2, 1))
        np.testing.assert_allclose(actual.body_mass, reference.body_mass, atol=1e-12)
        np.testing.assert_allclose(actual.body_inertia, reference.body_inertia, atol=1e-12)
        np.testing.assert_allclose(actual.body_ipos, reference.body_ipos, atol=1e-12)
        np.testing.assert_allclose(actual.body_iquat, reference.body_iquat, atol=1e-12)
        np.testing.assert_allclose(actual.jnt_axis, reference.jnt_axis, atol=1e-12)
        np.testing.assert_allclose(actual.jnt_range, reference.jnt_range, atol=1e-12)
        np.testing.assert_allclose(actual.eq_data, reference.eq_data, atol=1e-12)
        np.testing.assert_array_equal(actual.exclude_signature, reference.exclude_signature)

        expected_data, data = self.mujoco.MjData(reference), self.mujoco.MjData(actual)
        for opening in (0.0, 0.25, 0.5, 1.0):
            with self.subTest(opening=opening):
                expected_data.qpos[:] = opening * 0.0475
                data.qpos[:] = self.gripper.joint_position(opening)
                self.mujoco.mj_forward(reference, expected_data)
                self.mujoco.mj_forward(actual, data)
                np.testing.assert_allclose(data.xpos, expected_data.xpos, atol=1e-12)
                np.testing.assert_allclose(data.xmat, expected_data.xmat, atol=1e-12)
                np.testing.assert_allclose(data.site_xpos, expected_data.site_xpos, atol=1e-12)
                np.testing.assert_allclose(data.site_xmat, expected_data.site_xmat, atol=1e-12)
                for index, body in enumerate(("gripper_base", "link_left_finger", "link_right_finger")):
                    visual_id = actual.geom(f"{body}_visual").id
                    np.testing.assert_allclose(
                        self._vertices(actual, data, visual_id),
                        self._vertices(reference, expected_data, index),
                        atol=1e-10,
                    )
                    if body == "gripper_base":
                        np.testing.assert_allclose(
                            self._vertices(actual, data, actual.geom(f"{body}_collision").id),
                            self._vertices(reference, expected_data, index),
                            atol=1e-10,
                        )
        np.testing.assert_allclose(data.site("grasp_site").xpos, [0, 0, -0.1347], atol=1e-12)

    def test_opening_is_measured_at_distal_pads(self):
        model = self.gripper.build_spec().compile()
        data = self.mujoco.MjData(model)
        gaps = []
        for opening in (0.0, 0.5, 1.0):
            data.qpos[:] = self.gripper.joint_position(opening)
            self.mujoco.mj_forward(model, data)
            gaps.append(self._pad_gap(model, data))
        np.testing.assert_allclose(gaps, [-0.00104, 0.04646, 0.09396], atol=5e-5)
        np.testing.assert_allclose(np.diff(gaps), [0.0475, 0.0475], atol=1e-6)
        for opening in (-0.01, 1.01, float("nan"), float("inf")):
            with self.subTest(opening=opening), self.assertRaises(ValueError):
                self.gripper.joint_position(opening)

    def test_camera_scene_excludes_tool_markers(self):
        model = self.gripper.build_spec().compile()
        data = self.mujoco.MjData(model)
        self.mujoco.mj_forward(model, data)
        scene = self.mujoco.MjvScene(model, maxgeom=100)
        self.mujoco.mjv_updateScene(
            model,
            data,
            self.mujoco.MjvOption(),
            None,
            self.mujoco.MjvCamera(),
            self.mujoco.mjtCatBit.mjCAT_ALL,
            scene,
        )
        self.assertGreater(scene.ngeom, 0)
        self.assertFalse(any(geom.objtype == self.mujoco.mjtObj.mjOBJ_SITE for geom in scene.geoms[: scene.ngeom]))

    def test_two_attachments_have_independent_names_and_mount_transforms(self):
        parent = self.mujoco.MjSpec()
        mounts = (
            ("left_", [0.2, 0.3, 0.4], [1, 0, 0, 0]),
            ("right_", [-0.1, -0.2, 0.5], [0.5, 0.5, -0.5, 0.5]),
        )
        for prefix, pos, quat in mounts:
            mount = parent.worldbody.add_frame(name=f"{prefix}mount", pos=pos, quat=quat)
            self.gripper.attach(parent, mount=mount, prefix=prefix)
        model = parent.compile()
        data = self.mujoco.MjData(model)
        self.assertEqual((model.nq, model.nu, model.neq, model.nexclude), (4, 2, 2, 6))
        for prefix, _, _ in mounts:
            for joint in ("left_finger", "right_finger"):
                data.joint(f"{prefix}{joint}").qpos[0] = self.gripper.joint_position(0.6)
        self.mujoco.mj_forward(model, data)
        for prefix, pos, quat in mounts:
            rotation = np.empty(9)
            self.mujoco.mju_quat2Mat(rotation, np.asarray(quat, dtype=float))
            rotation = rotation.reshape(3, 3)
            expected_position = np.asarray(pos) + rotation @ np.array([0, 0, -0.1347])
            np.testing.assert_allclose(data.site(f"{prefix}grasp_site").xpos, expected_position, atol=1e-12)
            np.testing.assert_allclose(
                data.site(f"{prefix}grasp_site").xmat.reshape(3, 3),
                rotation @ np.diag([1, -1, -1]),
                atol=1e-12,
            )
            actuator = model.actuator(f"{prefix}gripper")
            self.assertEqual(model.joint(f"{prefix}left_finger").id, int(actuator.trnid[0]))

    def test_servo_moves_both_fingers_and_honors_configured_gains(self):
        cfg = YamGripperCfg(kp=300, kv=12)
        gripper = cfg.module_cls(cfg)
        spec = gripper.build_spec()
        spec.option.timestep = 0.002
        model = spec.compile()
        data = self.mujoco.MjData(model)
        np.testing.assert_allclose(model.actuator_gainprm[0, 0], 300)
        np.testing.assert_allclose(model.actuator_biasprm[0, 1:3], [-300, -12])
        np.testing.assert_allclose(model.actuator_ctrlrange[0], [0, 0.0475])
        for opening in (1.0, 0.25, 0.0):
            target = gripper.joint_position(opening)
            data.ctrl[0] = target
            for _ in range(1500):
                self.mujoco.mj_step(model, data)
            np.testing.assert_allclose(data.qpos, [target, target], atol=4e-4)
            np.testing.assert_allclose(data.qvel, 0, atol=1e-4)

    def test_fingers_contact_a_block_and_release_when_opened(self):
        spec = self.gripper.build_spec()
        spec.option.timestep = 0.002
        spec.worldbody.add_geom(
            name="block",
            type=self.mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0, 0, -0.138],
            size=[0.004, 0.01, 0.003],
            priority=1,
            friction=[3, 0.005, 0.0001],
        )
        model = spec.compile()
        data = self.mujoco.MjData(model)
        data.qpos[:] = self.gripper.joint_position(1.0)
        for opening in (1.0, 0.0, 1.0):
            with self.subTest(opening=opening):
                data.ctrl[0] = self.gripper.joint_position(opening)
                for _ in range(1500):
                    self.mujoco.mj_step(model, data)
                self.assertTrue(np.isfinite(data.qpos).all())
                if opening == 0:
                    contact_geoms = {
                        model.geom(index).name for contact in data.contact for index in (contact.geom1, contact.geom2)
                    }
                    self.assertEqual(
                        contact_geoms, {"block", "link_left_finger_pad_collision", "link_right_finger_pad_collision"}
                    )
                    self.assertTrue((data.qpos > 0.009).all())
                    self.assertTrue((data.qpos < 0.012).all())
                    for contact in data.contact:
                        self.assertEqual(contact.dim, 6)
                        np.testing.assert_allclose(contact.friction, [4, 4, 0.005, 0.0001, 0.0001])
                        self.assertLess(abs(contact.dist), 0.0002)
                else:
                    self.assertEqual(data.ncon, 0)
                    np.testing.assert_allclose(data.qpos, [0.0475, 0.0475], atol=4e-4)

    def test_collision_parts_use_reduced_rotational_friction_and_original_solver_parameters(self):
        model = self.gripper.build_spec().compile()
        collisions = np.flatnonzero(model.geom_group == 3)
        self.assertGreater(len(collisions), 3)
        for geom in collisions:
            with self.subTest(geom=model.geom(geom).name):
                np.testing.assert_array_equal(model.geom_friction[geom], [4, 0.005, 0.0001])
                np.testing.assert_array_equal(model.geom_solref[geom], [0.004, 1])
                np.testing.assert_array_equal(model.geom_solimp[geom], [0.998, 0.998, 0.001, 0.5, 2])
                self.assertEqual(model.geom_condim[geom], 6)
                self.assertEqual(model.geom_priority[geom], 2)
                self.assertEqual(model.geom_contype[geom], 1)
                self.assertEqual(model.geom_conaffinity[geom], 1)

    def test_triangular_finger_openings_do_not_contact_a_probe(self):
        for side in (-1, 1):
            for z in (-0.100, -0.110, -0.120):
                with self.subTest(side=side, z=z):
                    spec = self.gripper.build_spec()
                    spec.worldbody.add_geom(
                        name="probe",
                        type=self.mujoco.mjtGeom.mjGEOM_BOX,
                        pos=[0, side * 0.028, z],
                        size=[0.003, 0.012, 0.003],
                    )
                    model = spec.compile()
                    data = self.mujoco.MjData(model)
                    data.qpos[:] = 0.025
                    self.mujoco.mj_forward(model, data)
                    self.assertEqual(data.ncon, 0)

    def test_pad_contact_starts_at_the_visible_surface(self):
        spec = self.gripper.build_spec()
        probe = spec.worldbody.add_body(name="probe_body")
        probe.add_freejoint(name="probe_joint")
        probe.add_geom(name="probe", type=self.mujoco.mjtGeom.mjGEOM_BOX, size=[0.002, 0.001, 0.001])
        model = spec.compile()
        data = self.mujoco.MjData(model)
        for side in ("left", "right"):
            data.joint(f"{side}_finger").qpos[0] = 0.025
        self.mujoco.mj_forward(model, data)
        for side, inward in (("left", 1), ("right", -1)):
            visual = model.geom(f"link_{side}_finger_visual").id
            vertices = self._vertices(model, data, visual)
            pad = vertices[vertices[:, 2] < -0.133]
            face_y = inward * (inward * pad[:, 1]).max()
            for gap in (0.0001, -0.00005):
                with self.subTest(side=side, gap=gap):
                    data.joint("probe_joint").qpos[:3] = [0, face_y + inward * (0.001 + gap), -0.139]
                    self.mujoco.mj_forward(model, data)
                    if gap > 0:
                        self.assertEqual(data.ncon, 0)
                    else:
                        self.assertGreater(data.ncon, 0)
                        for contact in data.contact:
                            names = {model.geom(g).name for g in (contact.geom1, contact.geom2)}
                            self.assertEqual(names, {"probe", f"link_{side}_finger_pad_collision"})
                            self.assertAlmostEqual(contact.dist, gap, delta=0.00001)

    def _lift_cube(self, height, *, x_offset=0.0, hold_steps=500):
        spec = self.gripper.build_spec()
        spec.option.timestep = 0.002
        spec.option.integrator = self.mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.body("gripper_base").add_joint(name="lift", type=self.mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
        lift = spec.add_actuator(name="lift_motor", target="lift", trntype=self.mujoco.mjtTrn.mjTRN_JOINT)
        lift.set_to_position(kp=10000, kv=100)
        cube = spec.worldbody.add_body(name="cube", pos=[x_offset, 0, height])
        cube.add_freejoint(name="cube_joint")
        cube.add_geom(
            name="cube_geom",
            type=self.mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.019] * 3,
            mass=0.05,
            condim=6,
            priority=1,
            friction=[3, 0.1, 0.01],
            solref=[0.004, 1],
            solimp=[0.998, 0.998, 0.001, 0.5, 2],
        )
        spec.worldbody.add_geom(
            name="table",
            type=self.mujoco.mjtGeom.mjGEOM_PLANE,
            pos=[0, 0, height - 0.019],
            size=[1, 1, 0.01],
        )
        model = spec.compile()
        data = self.mujoco.MjData(model)
        for side in ("left", "right"):
            data.joint(f"{side}_finger").qpos[0] = self.gripper.open_position
        data.actuator("gripper").ctrl[0] = self.gripper.open_position
        self.mujoco.mj_step(model, data, nstep=250)
        initial = data.body("cube").xpos[2]
        data.actuator("gripper").ctrl[0] = self.gripper.closed_position
        self.mujoco.mj_step(model, data, nstep=750)
        for step in range(500 + hold_steps):
            data.actuator("lift_motor").ctrl[0] = 0.1 * min(step / 500, 1)
            self.mujoco.mj_step(model, data)
        return model, data, initial

    def test_free_cube_lift_release_and_missed_grasp(self):
        # The task cube is 38 mm wide and 50 g. Exercise a deep grasp, a
        # shallow tip grasp, and a cube entirely below the fingertips.
        for height, should_lift in ((-0.130, True), (-0.160, True), (-0.170, False)):
            with self.subTest(height=height):
                model, data, initial = self._lift_cube(height)
                displacement = data.body("cube").xpos[2] - initial
                if should_lift:
                    self.assertGreater(displacement, 0.09)
                    self.assertLess(displacement, 0.105)
                    contacted = {model.geom(g).name for c in data.contact for g in (c.geom1, c.geom2)}
                    for side in ("left", "right"):
                        self.assertIn(f"link_{side}_finger_pad_collision", contacted)
                else:
                    self.assertAlmostEqual(displacement, 0, delta=0.0001)
                data.actuator("gripper").ctrl[0] = self.gripper.open_position
                self.mujoco.mj_step(model, data, nstep=1500)
                self.assertAlmostEqual(data.body("cube").xpos[2], initial, delta=0.001)
                self.assertLess(np.linalg.norm(data.joint("cube_joint").qvel), 0.01)
                contacted = {model.geom(g).name for c in data.contact for g in (c.geom1, c.geom2)}
                self.assertEqual(contacted, {"table", "cube_geom"})

    def test_eccentric_grasp_rotates_while_remaining_supported(self):
        for offset in (0.0, -0.025, 0.025):
            with self.subTest(x_offset=offset):
                model, data, initial = self._lift_cube(-0.160, x_offset=offset, hold_steps=2500)
                up = data.body("cube").xmat.reshape(3, 3)[:, 2]
                tilt = np.degrees(np.arctan2(np.linalg.norm(up[:2]), up[2]))
                if offset == 0:
                    self.assertLess(tilt, 5)
                else:
                    # An eccentric shallow pinch must be free to seek a hanging
                    # equilibrium instead of retaining its initial upright pose.
                    self.assertGreater(tilt, 30)
                    self.assertLess(tilt, 65)
                self.assertGreater(data.body("cube").xpos[2] - initial, 0.08)
                self.assertLess(data.body("cube").xpos[2] - initial, 0.105)
                contacted = {model.geom(g).name for c in data.contact for g in (c.geom1, c.geom2)}
                self.assertNotIn("table", contacted)
                for side in ("left", "right"):
                    self.assertIn(f"link_{side}_finger_pad_collision", contacted)

    def test_builds_are_independent(self):
        first = self.gripper.build_spec()
        first.body("gripper_base").pos = [1, 2, 3]
        first.joint("left_finger").range = [0, 1]
        second = self.gripper.build_spec().compile()
        np.testing.assert_allclose(second.body("gripper_base").pos, 0)
        np.testing.assert_allclose(second.joint("left_finger").range, [0, 0.0475])


@unittest.skipUnless(
    importlib.util.find_spec("mujoco") and importlib.util.find_spec("abc_sim"),
    "Requires the declared envs/abc-sim environment.",
)
class ShapeBoardContactTests(unittest.TestCase):
    def test_both_grippers_contact_table_and_slot_walls_after_reset(self):
        import mujoco
        from abc_sim.task_eval.contacts import subtree_geom_ids

        from ora.sim.abc.scene import GRIPPER_MODELS, AbcSceneCfg

        for gripper in GRIPPER_MODELS:
            with self.subTest(gripper=gripper):
                cfg = AbcSceneCfg(gripper=gripper)
                env = cfg.module_cls(cfg).make_env("shape_matching", render_cameras=False)
                try:
                    env.reset(seed=11)
                    model, data = env.model, env.data
                    requested = env.evaluate_task().metrics["piece_requested_mask"][0]
                    self.assertEqual(int(requested.sum()), 8)
                    np.testing.assert_array_equal(
                        np.flatnonzero(requested), env._last_randomization.metadata["selected"]
                    )
                    table = model.geom("table_plane").id
                    wall = model.geom("shape_slot_00_0").id
                    robot = set().union(
                        *(subtree_geom_ids(model, model.body(f"{side}_arm").id) for side in ("left", "right"))
                    )
                    robot = {geom for geom in robot if model.geom_contype[geom] or model.geom_conaffinity[geom]}
                    for target in (table, wall):
                        for geom in robot:
                            self.assertTrue(
                                (model.geom_contype[geom] & model.geom_conaffinity[target])
                                or (model.geom_contype[target] & model.geom_conaffinity[geom]),
                                (gripper, model.geom(geom).name, model.geom(target).name),
                            )
                    finger = subtree_geom_ids(model, model.body("left_link_left_finger").id) & robot
                    self.assertTrue(finger)
                    fingertip = min(finger)
                    table_position = model.geom_pos[table].copy()
                    model.geom_pos[table] = data.geom_xpos[fingertip]
                    # Rebuild static collision bounds with scratch data to preserve the reset pose.
                    mujoco.mj_setConst(model, mujoco.MjData(model))
                    mujoco.mj_forward(model, data)
                    self.assertTrue(
                        any(
                            table in (contact.geom1, contact.geom2) and bool(finger & {contact.geom1, contact.geom2})
                            for contact in data.contact
                        )
                    )
                    model.geom_pos[table] = table_position
                    mujoco.mj_setConst(model, mujoco.MjData(model))
                    data.joint("shape_board_joint").qpos[:3] += data.geom_xpos[fingertip] - data.geom_xpos[wall]
                    mujoco.mj_forward(model, data)
                    self.assertTrue(
                        any(
                            wall in (contact.geom1, contact.geom2) and bool(finger & {contact.geom1, contact.geom2})
                            for contact in data.contact
                        )
                    )
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main()
