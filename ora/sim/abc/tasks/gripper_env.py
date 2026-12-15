"""ABC environment that composes a linear gripper on every model load."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import abc_sim
import mujoco
import numpy as np
from abc_sim.env import MuJoCoYAMEnv

from ora.sim.abc.grippers import YamGripperCfg
from ora.sim.abc.hardware import YamVariantCfg
from ora.sim.abc.scene import _GRIPPER_MARKER, compose_grippers


class LinearGripperEnv(MuJoCoYAMEnv):
    """Preserve gripper selection through scene reloads and cached models."""

    def __init__(self, *, gripper_cfg: YamGripperCfg | None, variant_cfg: YamVariantCfg | None = None, **kwargs: Any):
        self.gripper_cfg = gripper_cfg
        self.variant_cfg = variant_cfg
        if variant_cfg is not None and kwargs.get("render_cameras", True):
            size = (kwargs.get("camera_height", 480), kwargs.get("camera_width", 640))
            variant_cfg.validate_camera_sizes(dict.fromkeys(("top", "left", "right"), size))
        super().__init__(**kwargs)

    def setup_model(self) -> None:
        if self._scene_xml_string is None:
            spec = mujoco.MjSpec.from_file(str(self._scene_xml))
            base = self._scene_xml.parent
            if self._background is not None:
                # Expand includes before adding background texture slots.
                spec = mujoco.MjSpec.from_string(self.background_xml(spec.to_xml()))
        else:
            spec = mujoco.MjSpec.from_string(self.background_xml(self._scene_xml_string))
            # ABC's generated scene XML resolves relative assets under models/.
            base = Path(abc_sim.__file__).parent / "models"
        spec = self._compose_scene_spec(spec, base)
        model = spec.compile()
        scene_xml = ElementTree.fromstring(spec.to_xml())
        # Task rewrites discard CDATA boundaries; MuJoCo requires CDATA or a data attribute.
        for text in scene_xml.findall("./custom/text"):
            if text.text is not None:
                text.set("data", text.text)
                text.text = None
        self._scene_xml_string = ElementTree.tostring(scene_xml, encoding="unicode")
        self._bind_model(model)

    def _compose_scene_spec(self, spec: mujoco.MjSpec, base: Path) -> mujoco.MjSpec:
        spec.meshdir = str((base / spec.meshdir).resolve())
        spec.texturedir = str((base / spec.texturedir).resolve())
        spec = compose_grippers(spec, self.gripper_cfg)
        if self.variant_cfg is not None:
            spec = self.variant_cfg.module_cls(self.variant_cfg).compose(spec)
        return spec

    def _compile_scene_xml(self, xml_string: str, *, base_dir: str | Path | None = None) -> mujoco.MjModel:
        spec = self._compose_scene_spec(
            mujoco.MjSpec.from_string(self.background_xml(xml_string)),
            Path(base_dir) if base_dir is not None else Path(abc_sim.__file__).parent / "models",
        )
        return spec.compile()

    def _validate_gripper_model(self, model: mujoco.MjModel) -> None:
        marker_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, _GRIPPER_MARKER)
        if marker_id < 0:
            raise ValueError("linear gripper environment cannot load an unconfigured cached model")
        start, size = model.text_adr[marker_id], model.text_size[marker_id]
        identity = bytes(model.text_data[start : start + size]).rstrip(b"\0").decode()
        if identity != self.gripper_cfg.model_dump_json():
            raise ValueError(f"cached gripper configuration mismatch: {identity}")
        if self.variant_cfg is not None:
            self.variant_cfg.module_cls(self.variant_cfg).validate_model(model)

    def reload_from_model(self, model: mujoco.MjModel) -> None:
        self._validate_gripper_model(model)
        super().reload_from_model(model)

    def _bind_model(self, model: mujoco.MjModel) -> None:
        self._validate_gripper_model(model)
        super()._bind_model(model)

    def _write_policy_qpos(self, qpos: np.ndarray, state: np.ndarray) -> None:
        super()._write_policy_qpos(qpos, state)
        for side in ("left", "right"):
            near = self.model.joint(f"{side}_left_finger").qposadr[0]
            far = self.model.joint(f"{side}_right_finger").qposadr[0]
            qpos[far] = qpos[near]


class SceneVariantEnv(LinearGripperEnv):
    """The task XML's own (crank) grippers with a hardware variant composed on every model load (ABC's top camera swap)."""

    def __init__(self, *, variant_cfg: YamVariantCfg, **kwargs: Any):
        super().__init__(gripper_cfg=None, variant_cfg=variant_cfg, **kwargs)

    def _compose_scene_spec(self, spec: mujoco.MjSpec, base: Path) -> mujoco.MjSpec:
        spec.meshdir = str((base / spec.meshdir).resolve())
        spec.texturedir = str((base / spec.texturedir).resolve())
        return self.variant_cfg.module_cls(self.variant_cfg).compose(spec)

    def _validate_gripper_model(self, model: mujoco.MjModel) -> None:
        self.variant_cfg.module_cls(self.variant_cfg).validate_model(model)

    def _write_policy_qpos(self, qpos: np.ndarray, state: np.ndarray) -> None:
        MuJoCoYAMEnv._write_policy_qpos(self, qpos, state)
