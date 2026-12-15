# YAM gripper components

`linear_4310/` contains the unmodified i2rt `linear_4310` MJCF, its three STL
meshes, and its MIT license. The source revision is
`570ef66681ff12bd8298aba34084307cfecc9f05`, the i2rt revision pinned by
`envs/yam-hardware/pyproject.toml` when this bundle was imported.
`linear_4310/provenance.json` records an immutable source URL, Git blob SHA-1,
SHA-256, and byte count for each upstream file. The meshes total 1,200,252 bytes
and are stored directly in Git.

## Composition

The reusable component is `ora.sim.abc.grippers.YamGripper`. It dispatches
from `YamGripperCfg` and loads these local assets without importing the i2rt
hardware SDK or downloading files:

```python
import mujoco

from ora.sim.abc.grippers import YamGripperCfg

cfg = YamGripperCfg(model="linear_4310")
gripper = cfg.module_cls(cfg)
station = mujoco.MjSpec()
mount = station.worldbody.add_frame(name="left_wrist", pos=[0, 0, 0.3])
gripper.attach(station, mount=mount, prefix="left_")
model = station.compile()
data = mujoco.MjData(model)
position = gripper.joint_position(opening=1.0)
data.joint("left_left_finger").qpos[0] = position
data.joint("left_right_finger").qpos[0] = position
data.ctrl[model.actuator("left_gripper").id] = position
mujoco.mj_forward(model, data)
```

The mount transform in this example is an independent fixture. An actual
station must define its wrist-to-gripper transform and remove any previously
embedded gripper housing, fingers, and inertia before attaching this component.
The component preserves the upstream mesh geometry, inertias, joint axes and
ranges, and `tcp_site`/`grasp_site` frames. MuJoCo prefixes bodies, joints,
meshes, sites, actuators, equality references, and contact exclusions for each
attachment.

ABC adaptations live in `grippers.py`, separate from the upstream bundle:

- Stable names such as `left_left_finger`, `left_right_finger`,
  `left_gripper`, and `left_grasp_site` after applying the `left_` prefix.
- One position servo per gripper, with configurable simulation gains
  (`kp=400 N/m`, `kv=14 N s/m`).
- ABC finger armature/friction and gravity compensation.
- Convex collision hulls from the three source meshes, ABC contact parameters,
  contact priority 2, and zero collision density to preserve the explicit
  source inertias.
- TCP/grasp markers in hidden site group 4 so policy cameras render the physical
  gripper without simulator tool-marker spheres.

## Coordinate and frame contract

Both finger coordinates are equal. In this source model, `q=0` is closed and
`q=0.0475 m` is open. The distal pads have approximately 94 mm clearance when
fully open. `joint_position(opening)` maps a fraction from 0
(closed) to 1 (open) into the actuator target and both reset coordinates.
It rejects invalid fractions rather than clipping them.

The pinned model's grasp site is `[0, 0, -0.1347]` in the gripper root frame.
This is the upstream declared tool frame, not a newly measured distal-tip
center. The source tip meshes extend to approximately `z=-0.14472 m`.

## Runtime selection

The `abc_crank` station uses the task's native gripper. Use the Robot panel to select a linear gripper or
construct a linear-gripper scene directly:

```python
from ora.sim.abc.scene import AbcSceneCfg

cfg = AbcSceneCfg(gripper="linear_4310")
env = cfg.module_cls(cfg).make_env("stack_mixed_shapes", render_cameras=False)
try:
    env.reset(seed=0)
finally:
    env.close()
```

`AbcSceneCfg` dispatches scene construction. `scene.py` replaces the embedded
housing, fingers, inertia, actuator, and coupling at both wrists, preserving
the named arm joints, cameras, task objects, keyframes, and ABC TCP/grasp frames.
`LinearGripperEnv` applies the composition on XML reload and validates the
gripper identity on cached-model reload. Both fingers receive the same reset
coordinate. Trial records include the selected model and pinned source revision.
The policy's existing gripper convention is unchanged: canonical
`0=open, 1=closed` converts to ABC's raw opening fraction.

The runtime integration is tested across all 62 reasoning tasks. Composition
requires the standard legacy YAM wrist structure. The upstream
`inhand_transfer` scene generator requires a separate factory integration and
rejects `linear_4310`; use `scene` for that task. This selection does not affect
raw XML loading, the upstream `abc_sim.make_env`, or the MuJoCo-Warp batched
factory called directly.

Use a fresh evaluation output directory when changing the gripper. The suite resumes existing per-seed results.

## Updating the bundle

Use a new evaluation output directory after updating the bundle. Discard compiled-model caches and restart runtimes so their assets and recorded
revision agree.

Download the five files from a deliberately selected commit of
<https://github.com/i2rt-robotics/i2rt>. Preserve their bytes, including the
license. Update the source URLs and checksums in `provenance.json`, then run:

```bash
MUJOCO_GL=disable PYTHONPATH="$PWD" \
  uv run --locked --project envs/abc-sim \
  python -m unittest ora.tests.sim.abc.test_yam_grippers -v
```

The tests verify the source manifest and compare the composed component with
the independently loaded upstream model, including geometry, inertias, opening
widths, site frames, namespacing, contact behavior, and coupled actuation.
The real-scene runtime tests are in
`ora/tests/sim/reasoning_pnp/test_gripper_selection.py` and require the
separately provisioned `i2rt_yam` arm assets.
