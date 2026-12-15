"""Vendored YAM gripper components for MuJoCo scene composition."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    import mujoco

_MODELS_DIR = Path(__file__).parent / "models" / "grippers"
_BODY_NAMES = {
    "gripper": "gripper_base",
    "tip_left": "link_left_finger",
    "tip_right": "link_right_finger",
}
_JOINT_NAMES = {"joint7": "left_finger", "joint8": "right_finger"}


class YamGripperCfg(BaseModel):
    """Select a vendored gripper and its simulator position-servo gains.

    Attributes:
        model: Name of the pinned gripper asset bundle.
        kp: Position gain in N/m.
        kv: Velocity gain in N s/m.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    module_cls: ClassVar[type[YamGripper]]

    model: Literal["linear_4310"] = "linear_4310"
    kp: float = Field(default=400.0, gt=0, allow_inf_nan=False)
    kv: float = Field(default=14.0, ge=0, allow_inf_nan=False)

    @property
    def xml_path(self) -> Path:
        """Path to the unmodified upstream model bundled with this package."""
        return _MODELS_DIR / self.model / f"{self.model}.xml"


class YamGripper:
    """Compose a pinned linear gripper at an explicit, empty wrist mount.

    The component owns its housing, two fingers, inertias, collision meshes,
    joint coupling, position actuator, and TCP/grasp sites. A mount must not
    already contain a gripper's geometry or inertia. Mount transforms belong
    to the station that defines the wrist frame.

    The upstream joint coordinates increase toward opening. Use
    ``joint_position()`` to convert an opening fraction into the position
    actuator's target; both finger joints take that same coordinate at reset.
    The grasp site retains the location declared by the pinned upstream XML.
    """

    def __init__(self, cfg: YamGripperCfg):
        import mujoco

        self.cfg = cfg
        self._source = mujoco.MjSpec.from_file(str(cfg.xml_path))
        self.closed_position, self.open_position = map(float, self._source.joint("joint7").range)

    def joint_position(self, opening: float) -> float:
        """Convert opening fraction (0 closed, 1 open) to finger position in meters."""
        if not 0.0 <= opening <= 1.0:
            raise ValueError(f"opening must be in [0, 1], got {opening}")
        return self.closed_position + opening * (self.open_position - self.closed_position)

    def build_spec(self) -> mujoco.MjSpec:
        """Build an independent gripper with ABC names, collisions, and a servo.

        Visual geometry, inertias, joint axes/ranges, and site frames come from
        the vendored XML. Fingers use convex parts that preserve their openings;
        the housing uses its mesh hull. Collision geoms add no mass. Adjacent
        gripper bodies retain the source model's collision exclusions.

        ABC finger armature, friction, gravity compensation, and contact
        parameters are applied here. Servo gains are simulation parameters;
        they do not model the motor transmission.
        """
        import mujoco

        spec = self._source.copy()
        collision_path = _MODELS_DIR.parent / "gripper_collisions" / f"{self.cfg.model}.json"
        finger_parts = json.loads(collision_path.read_text())["fingers"]
        for site in spec.sites:
            site.group = 4
        for mesh in spec.meshes:
            mesh.file = str((self.cfg.xml_path.parent / spec.meshdir / mesh.file).resolve())
        for source_name, name in _BODY_NAMES.items():
            body = spec.body(source_name)
            body.name = name
            body.gravcomp = 1.0
            visual = body.geoms[0]
            visual.name = f"{name}_visual"
            visual.contype = visual.conaffinity = 0
            visual.group = 2
            visual.density = 0
            # ABC's robot visual palette uses opaque dark gray.
            visual.rgba = [0.3, 0.3, 0.3, 1.0]
            if source_name == "gripper":
                shapes = [(f"{name}_collision", visual.meshname, visual.pos, visual.quat)]
            else:
                shapes = []
                for part, vertices in finger_parts[source_name].items():
                    mesh_name = f"{name}_{part}_collision"
                    spec.add_mesh(name=mesh_name, uservert=[v for point in vertices for v in point])
                    shapes.append((mesh_name, mesh_name, [0, 0, 0], [1, 0, 0, 0]))
            for geom_name, mesh_name, pos, quat in shapes:
                body.add_geom(
                    name=geom_name,
                    type=mujoco.mjtGeom.mjGEOM_MESH,
                    meshname=mesh_name,
                    pos=pos,
                    quat=quat,
                    density=0,
                    group=3,
                    contype=1,
                    conaffinity=1,
                    condim=6,
                    priority=2,
                    # Sliding is dimensionless; torsional/rolling scales are in metres.
                    friction=[4.0, 0.005, 0.0001],
                    solref=[0.004, 1.0],
                    solimp=[0.998, 0.998, 0.001, 0.5, 2.0],
                )

        for source_name, name in _JOINT_NAMES.items():
            joint = spec.joint(source_name)
            joint.name = name
            joint.armature = 0.1
            joint.frictionloss = 0.1
        for equality in spec.equalities:
            equality.name1 = _JOINT_NAMES[equality.name1]
            equality.name2 = _JOINT_NAMES[equality.name2]
        for exclude in spec.excludes:
            exclude.bodyname1 = _BODY_NAMES[exclude.bodyname1]
            exclude.bodyname2 = _BODY_NAMES[exclude.bodyname2]

        actuator = spec.add_actuator(
            name="gripper",
            target="left_finger",
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrllimited=True,
            ctrlrange=[self.closed_position, self.open_position],
        )
        actuator.set_to_position(kp=self.cfg.kp, kv=self.cfg.kv)
        return spec

    def attach(self, parent: mujoco.MjSpec, *, mount: mujoco.MjsFrame, prefix: str) -> mujoco.MjsFrame:
        """Attach a fresh component at a station-defined wrist frame.

        Args:
            parent: Station specification that owns the mount.
            mount: Empty attachment frame with an explicit station-to-gripper transform.
            prefix: Namespace for this gripper, for example ``"left_"``.

        Returns:
            The frame created by MuJoCo's model attachment.
        """
        return parent.attach(self.build_spec(), frame=mount, prefix=prefix)


YamGripperCfg.module_cls = YamGripper
