"""Configurable ABC scene construction and gripper composition."""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from ora.sim.abc.grippers import YamGripperCfg
from ora.sim.abc.hardware import YamVariantCfg

if TYPE_CHECKING:
    import mujoco
    from abc_sim.task_specs import SimTaskSpec

GRIPPER_MODELS = ("scene", "linear_4310")
DEFAULT_GRIPPER = "linear_4310"
_GRIPPER_MARKER = "one_model_gripper"


class AbcSceneCfg(BaseModel):
    """Select the gripper used when constructing an ABC environment.

    Attributes:
        gripper: Defaults to ``linear_4310``, composing the vendored linear
            gripper at each YAM wrist. Explicit ``scene`` preserves the task XML.
        physics_profile: Opt-in upstream profile name or complete recorded definition.
        variant: Hardware preset controlling gripper, camera calibration, and enclosure.
            When specified, its gripper takes precedence over the legacy gripper field.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    module_cls: ClassVar[type[AbcScene]]
    gripper: Literal["scene", "linear_4310"] = DEFAULT_GRIPPER
    physics_profile: str | dict[str, Any] | None = Field(default=None, exclude_if=lambda value: value is None)
    variant: YamVariantCfg | None = Field(default=None, exclude_if=lambda value: value is None)

    @property
    def effective_gripper(self) -> Literal["scene", "linear_4310"]:
        return self.gripper if self.variant is None else self.variant.gripper

    def metadata(self) -> dict[str, Any]:
        """Serializable gripper identity and source revision for trial records."""
        result: dict[str, Any] = {"model": self.effective_gripper}
        if self.effective_gripper == "linear_4310":
            provenance = YamGripperCfg().xml_path.parent / "provenance.json"
            result["revision"] = json.loads(provenance.read_text())["revision"]
        if self.variant is not None:
            result["variant"] = self.variant.metadata()
        return result


class AbcScene:
    """Construct environments through the selected scene configuration."""

    def __init__(self, cfg: AbcSceneCfg):
        self.cfg = cfg

    def make_env(
        self,
        task: str | SimTaskSpec,
        *,
        default_factory: Callable[..., Any] | None = None,
        render_cameras: bool = True,
        camera_size: tuple[int, int] | None = None,
        chunk_dim: int = 30,
        control_decimation: int = 17,
    ) -> Any:
        """Build the configured environment, preserving the baseline factory."""
        import abc_sim

        from ora.sim.abc.tasks.registry import resolve_task_spec

        native_task = resolve_task_spec(task).name if isinstance(task, str) else task
        options = {}
        if self.cfg.physics_profile is not None:
            from abc_sim.physics import PhysicsProfile, resolve_physics_profile

            profile = self.cfg.physics_profile
            options["physics_profile"] = (
                PhysicsProfile.from_dict(profile) if isinstance(profile, dict) else resolve_physics_profile(profile)
            )
        if render_cameras:
            if camera_size is None and self.cfg.variant is not None:
                camera_size = self.cfg.variant.default_camera_sizes().get("top")
            if camera_size is not None:
                if min(camera_size) <= 0:
                    raise ValueError("Native camera size must be positive (height, width).")
                if self.cfg.variant is not None:
                    self.cfg.variant.validate_camera_sizes(dict.fromkeys(("top", "left", "right"), camera_size))
                options.update(camera_height=camera_size[0], camera_width=camera_size[1])
        if self.cfg.effective_gripper != "scene":
            from ora.sim.abc.tasks.gripper_env import LinearGripperEnv

            options["environment_factory"] = partial(
                LinearGripperEnv,
                gripper_cfg=YamGripperCfg(model=self.cfg.effective_gripper),
                **({"variant_cfg": self.cfg.variant} if self.cfg.variant is not None else {}),
            )
        elif self.cfg.variant is not None and self.cfg.variant.resolved_cameras():  # the crank + a top camera / station
            from ora.sim.abc.tasks.gripper_env import SceneVariantEnv

            options["environment_factory"] = partial(SceneVariantEnv, variant_cfg=self.cfg.variant)
        elif self.cfg.variant is not None:
            options["environment_factory"] = partial(_make_scene_env, variant_cfg=self.cfg.variant)
        if default_factory is not None:
            return default_factory(native_task, **options)
        return abc_sim.make_env(
            task=native_task,
            render_cameras=render_cameras,
            chunk_dim=chunk_dim,
            control_decimation=control_decimation,
            **options,
        )


def _make_scene_env(*, variant_cfg: YamVariantCfg, **kwargs: Any) -> Any:
    """Carry scene variant identity to plugins and consume it for the native constructor."""
    from abc_sim.env import MuJoCoYAMEnv

    return MuJoCoYAMEnv(**kwargs)


def compose_grippers(spec: mujoco.MjSpec, cfg: YamGripperCfg) -> mujoco.MjSpec:
    """Replace the legacy YAM wrist grippers and preserve named keyframe state.

    The legacy wrist body contains the crank housing inertia. It becomes an
    inertial placeholder, matching the arm-only wrist convention used by i2rt;
    the attached gripper supplies its complete inertia. Wrist joints and
    camera bodies retain their transforms.
    """
    import mujoco
    import numpy as np

    marker = spec.text(_GRIPPER_MARKER)
    identity = cfg.model_dump_json()
    if marker is not None:
        if marker.data != identity:
            raise ValueError(f"scene already has a different gripper configuration: {marker.data}")
        return spec

    source = spec.compile()
    for key in list(spec.keys):
        spec.delete(key)
    # Clear serialized keyframe capacity before compiling the replacement topology.
    # Every source key, including unnamed reserved slots, is restored below.
    spec.nkey = 0
    component = cfg.module_cls(cfg)
    for side in ("left", "right"):
        prefix = f"{side}_"
        wrist = spec.body(f"{prefix}link_6")
        if wrist is None:
            raise ValueError(f"scene is missing the YAM wrist {prefix}link_6")
        tcp = spec.site(f"{prefix}tcp_site")
        if tcp is None:
            raise ValueError(f"scene is missing the YAM mount site {prefix}tcp_site")
        mount_pos = tcp.pos.copy()
        target_quat = tcp.quat / np.linalg.norm(tcp.quat)
        # The pinned gripper's TCP site is Rx(pi) relative to its root body.
        mount_quat = np.empty(4)
        mujoco.mju_mulQuat(mount_quat, target_quat, np.array([0.0, -1.0, 0.0, 0.0]))

        fingers = {f"{prefix}left_finger", f"{prefix}right_finger"}
        for equality in list(spec.equalities):
            if {equality.name1, equality.name2} == fingers:
                spec.delete(equality)
        spec.delete(spec.actuator(f"{prefix}gripper"))
        for name in ("link_left_finger", "link_right_finger"):
            body = spec.body(f"{prefix}{name}")
            if body is None:
                raise ValueError(f"scene does not contain the legacy YAM finger {prefix}{name}")
            spec.delete(body)
        for geom in list(wrist.geoms):
            spec.delete(geom)
        spec.delete(tcp)
        spec.delete(spec.site(f"{prefix}grasp_site"))
        wrist.mass = 1e-6
        wrist.inertia = [1e-9, 1e-9, 1e-9]
        wrist.ipos = [0, 0, 0]
        wrist.iquat = [1, 0, 0, 0]
        mount = wrist.add_frame(name=f"{prefix}gripper_mount", pos=mount_pos, quat=mount_quat)
        component.attach(spec, mount=mount, prefix=prefix)

    target = spec.compile()
    for index in range(source.nkey):
        qpos, qvel = target.qpos0.copy(), np.zeros(target.nv)
        for joint in range(target.njnt):
            name = target.joint(joint).name
            old_joint = source.joint(name).id
            qstart = target.jnt_qposadr[joint]
            qend = target.jnt_qposadr[joint + 1] if joint + 1 < target.njnt else target.nq
            vstart = target.jnt_dofadr[joint]
            vend = target.jnt_dofadr[joint + 1] if joint + 1 < target.njnt else target.nv
            old_qstart, old_vstart = source.jnt_qposadr[old_joint], source.jnt_dofadr[old_joint]
            qpos[qstart:qend] = source.key_qpos[index, old_qstart : old_qstart + qend - qstart]
            qvel[vstart:vend] = source.key_qvel[index, old_vstart : old_vstart + vend - vstart]
        for side in ("left", "right"):
            near, far = target.joint(f"{side}_left_finger"), target.joint(f"{side}_right_finger")
            qpos[far.qposadr[0]] = qpos[near.qposadr[0]]
            qvel[far.dofadr[0]] = qvel[near.dofadr[0]]
        ctrl = [source.key_ctrl[index, source.actuator(target.actuator(i).name).id] for i in range(target.nu)]
        spec.add_key(
            name=source.key(index).name,
            time=source.key_time[index],
            qpos=qpos,
            qvel=qvel,
            ctrl=ctrl,
            act=source.key_act[index],
            mpos=source.key_mpos[index],
            mquat=source.key_mquat[index],
        )
    spec.add_text(name=_GRIPPER_MARKER, data=identity)
    return spec


AbcSceneCfg.module_cls = AbcScene
