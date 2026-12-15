"""YAM hardware presets, optical calibration, and seeded episode selection."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal
from xml.etree import ElementTree

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    import mujoco

YamVariantName = Literal["abc_crank", "yam_cell_d405", "yam_cell_zed", "abc_box_d405", "molmoact2", "linearbot"]
VARIANT_LABELS: dict[YamVariantName, str] = {
    "abc_crank": "ABC · crank gripper",
    "yam_cell_d405": "YAM cell · linear · D405",
    "yam_cell_zed": "YAM cell · linear · ZED 2i top + ZED X One wrists",
    "abc_box_d405": "ABC box · linear · D405",
    "molmoact2": "MolmoAct 2 kit · linear · D435i top + D405 wrists",
    "linearbot": "LinearBot · linear · D405 at the mast head + D405 wrists",
}
_SOURCE = Path(__file__).parent / "models/stations/i2rt"
_CAMERAS = Path(__file__).parent / "models/cameras"
_PLATFORMS = Path(__file__).parent / "models/platforms"  # baked platform visuals in the arm-midpoint frame
# Housing visuals per camera: the vendor-accurate component model (models/cameras/<name>/component.xml, its front is +z)
# placed in the optical-frame body (OpenCV axes) by a fixed offset and a half turn about the optical axis, plus our i2rt
# mount where the station has one. Optical frames, intrinsics and the collision proxies do not depend on these.
_HOUSINGS: dict[str, tuple[str, tuple[float, float, float], str | None]] = {
    "d405_top": ("realsense_d405", (0.009, 0, 0.001), "d405_top_mount"),
    "d405_wrist_linear_4310": ("realsense_d405", (0.009, 0, 0), "d405_wrist_linear_4310_mount"),
    "d405_head": ("realsense_d405", (0.009, 0, 0), None),  # LinearBot: at the mast head, no mount geometry
    "zed_x_stereo": ("zed2i", (0.12, 0, 0), None),  # optical frame = left eye; the component origin is the right lens
    "d435": ("realsense_d435i", (0.0325, 0, 0), None),  # optical frame = the RGB pupil
}
_VARIANT_MARKER = "one_model_yam_variant"
_CAMERA_NAMES = ("top", "left", "right")
Positive = Annotated[float, Field(gt=0)]
CameraSize = tuple[Annotated[int, Field(gt=0)], Annotated[int, Field(gt=0)]]
CameraSizes = tuple[CameraSize, CameraSize, CameraSize]


class YamCameraCfg(BaseModel):
    """Pinhole camera calibration in an ABC robot attachment frame.

    Attributes:
        parent: Body carrying the optical frame, or the midpoint of the arm bases.
        position: Optical centre in the parent frame, in metres.
        quaternion: Unit wxyz quaternion, OpenCV optical axes: right, down, forward.
        resolution: Native sensor width and height.
        focal_pixels: Focal lengths fx and fy at the native resolution.
        principal_pixels: Principal point cx and cy at the native resolution.
        housing: Camera and mount geometry to render and collide.
        provenance: Source and calibration limitations.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    parent: Literal["arm_midpoint", "left_link_6", "right_link_6"]
    position: tuple[float, float, float]
    quaternion: tuple[float, float, float, float]
    resolution: tuple[Annotated[int, Field(gt=0)], Annotated[int, Field(gt=0)]]
    focal_pixels: tuple[Positive, Positive]
    principal_pixels: tuple[float, float]
    housing: Literal["d405_top", "d405_head", "d405_wrist_linear_4310", "zed_gs_wide", "zed_x_stereo", "d435"]
    provenance: str

    @model_validator(mode="after")
    def validate_rotation(self) -> YamCameraCfg:
        if not math.isclose(sum(x * x for x in self.quaternion), 1.0, abs_tol=1e-6):
            raise ValueError("Camera quaternion must have unit length (wxyz).")
        return self

    def intrinsics_at(self, size: tuple[int, int]) -> dict[str, tuple[float, float]]:
        """Scale pinhole intrinsics to an H/W image without cropping or stretching."""
        height, width = size
        native_width, native_height = self.resolution
        if min(size) <= 0 or width * native_height != height * native_width:
            divisor = math.gcd(native_width, native_height)
            raise ValueError(
                f"Camera requires {native_width // divisor}:{native_height // divisor} images "
                f"(native {native_width}x{native_height}); got {width}x{height}."
            )
        scale = width / native_width
        return {
            "focal_pixels": tuple(value * scale for value in self.focal_pixels),
            "principal_pixels": tuple(value * scale for value in self.principal_pixels),
        }


def _multiply(a: tuple | np.ndarray, b: tuple | np.ndarray) -> tuple[float, ...]:
    w, x, y, z = a
    v, i, j, k = b
    return (
        w * v - x * i - y * j - z * k,
        w * i + x * v + y * k - z * j,
        w * j - x * k + y * v + z * i,
        w * k + x * j - y * i + z * v,
    )


def _lens(width: int, height: int, horizontal: float, vertical: float) -> dict[str, Any]:
    return {
        "resolution": (width, height),
        "focal_pixels": (
            width / (2 * math.tan(math.radians(horizontal / 2))),
            height / (2 * math.tan(math.radians(vertical / 2))),
        ),
        "principal_pixels": (width / 2, height / 2),
    }


def _d405_cameras() -> dict[str, YamCameraCfg]:
    source = ElementTree.parse(_SOURCE / "linear_d405.xml")
    top = source.find(".//body[@name='top_camera']")
    wrist = source.find(".//body[@name='left_camera']")
    top_position = np.fromstring(top.attrib["pos"], sep=" ")
    # Express the gantry calibration about the midpoint of the CAD's 610 mm arm baseline.
    top_position[1] += 0.305
    # The CAD base is 9.5 mm below ABC's arm body; its flange is 0.3 mm beyond link_6.
    top_position[2] -= 0.0095
    wrist_position = np.fromstring(wrist.attrib["pos"], sep=" ") * [-1, -1, 1]
    wrist_position[2] += 0.0003
    # ABC link_6 and the CAD flange differ by a 180-degree rotation about the tool axis.
    wrist_quaternion = _multiply((0, 0, 0, 1), np.fromstring(wrist.attrib["quat"], sep=" "))
    provenance = (
        "i2rt e46d04786a23bb0c32131000e5ad4c2ddc1bdad0 station CAD optical frames; "
        "D405 nominal RGB FOV 87 x 58 degrees. ABC arm baseline and kinematics retained."
    )
    common = {**_lens(1280, 720, 87, 58), "provenance": provenance}
    return {
        "top": YamCameraCfg(
            parent="arm_midpoint",
            position=tuple(top_position),
            quaternion=tuple(np.fromstring(top.attrib["quat"], sep=" ")),
            housing="d405_top",
            **common,
        ),
        **{
            side: YamCameraCfg(
                parent=f"{side}_link_6",
                position=tuple(wrist_position),
                quaternion=wrist_quaternion,
                housing="d405_wrist_linear_4310",
                **common,
            )
            for side in ("left", "right")
        },
    }


def _robodojo_cameras() -> dict[str, YamCameraCfg]:
    """Reuse RoboDojo's November 15 ZED fit in the ABC attachment frames."""
    # RoboDojo uses +Y forward and USD camera axes (-Z forward, +Y up).
    world_to_abc = (2**-0.5, 0, 0, -(2**-0.5))
    usd_to_optical = (0, 1, 0, 0)
    head = (0.9238795325112867, 0.3826834323650898, 0, 0)
    angle = 2.26798
    wrist_frame = (math.cos(angle / 2), math.sin(angle / 2), 0, 0)
    fitted = (0.98768495584249, 0.15643392894807712, -0.0004095440039534331, -0.00258575907528707)
    # The fitted translation is expressed in the fixed wrist_camera link.
    offset_y = math.cos(angle) * 0.0224 + math.sin(angle) * 0.0113
    offset_z = math.sin(angle) * 0.0224 - math.cos(angle) * 0.0113
    wrist_position = (-0.0017, 0.095 - offset_y, 0.062 + offset_z)
    wrist_quaternion = _multiply(_multiply(_multiply((0, 0, 0, 1), wrist_frame), fitted), usd_to_optical)
    common = {
        "resolution": (1920, 1200),
        "focal_pixels": (2200 / 3, 2200 / 3),
        "principal_pixels": (960, 600),
        "provenance": (
            "ZED X stereo left-eye head and ZED X One GS wrists. "
            "Visually fitted extrinsics, nominal undistorted 2.2 mm / 3 um optics; no factory calibration."
        ),
    }
    return {
        "top": YamCameraCfg(
            parent="arm_midpoint",
            # W head [-.06, -.66649488, 1.70982053], W arm midpoint [0, -.5, .7745].
            position=(-0.1664948803978528, 0.06, 0.9353205295851616),
            quaternion=_multiply(_multiply(world_to_abc, head), usd_to_optical),
            housing="zed_x_stereo",
            **common,
        ),
        **{
            side: YamCameraCfg(
                parent=f"{side}_link_6",
                position=wrist_position,
                quaternion=wrist_quaternion,
                housing="zed_gs_wide",
                **common,
            )
            for side in ("left", "right")
        },
    }


# Both top-camera poses use the arm-mount midpoint. The MolmoAct 2 D435i sits on the pole;
# the LinearBot D405 sits at the mast head, angled toward the table.
_PLATFORM_TOPS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float], str, dict[str, Any], str]] = {
    "linearbot": ((-0.085, 0.0, 0.945), (0.1602667, -0.688705, 0.688705, -0.1602667), "d405_head", _lens(1280, 720, 87, 58),
                  "Mast-head mount chosen to match the YAM cell's top view (the robot's own carriage mount is too low); "
                  "optical frame about the arm-mount midpoint."),
    "molmoact2": ((0.05, 0.0325, 0.9205), (0.13996841, -0.69311532, 0.69311532, -0.13996841), "d435", _lens(1920, 1080, 69.4, 42.5),
                  "D435i pole mount with nominal height and aim, optical frame relative to the "
                  "arm-mount midpoint; ABC arm bodies are 9.5 mm above the CAD mounts."),
}


class YamVariantCfg(BaseModel):
    """A complete selectable YAM hardware preset.

    Attributes:
        name: Preset identity, including the unchanged original ABC robot.
        cameras: Per-camera calibration replacements. Omitted cameras use the preset.
            The original ABC preset uses its task XML cameras; it accepts a top camera swap only (its wrist
            cameras sit on the crank gripper).
        gripper_model: Gripper in place of the preset's own (``abc_crank``: the task XML's crank; the others:
            ``linear_4310``). ``scene`` on another preset keeps the task XML's crank grippers and their wrist
            cameras on that station; only its top camera is the preset's (or a swap).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    module_cls: ClassVar[type[YamVariant]]
    name: YamVariantName
    cameras: dict[Literal["top", "left", "right"], YamCameraCfg] = Field(default_factory=dict)
    gripper_model: Literal["scene", "linear_4310"] | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def validate_cameras(self) -> YamVariantCfg:
        if self.name == "abc_crank" and self.gripper_model == "linear_4310":
            raise ValueError("abc_crank is the task XML's crank scene; the linear gripper on this cell is yam_cell_d405.")
        if self.gripper == "scene" and set(self.cameras) - {"top"}:
            raise ValueError("The crank gripper keeps its task XML wrist cameras; only the top camera can be swapped.")
        for name, camera in self.cameras.items():
            expected = "arm_midpoint" if name == "top" else f"{name}_link_6"
            if camera.parent != expected:
                raise ValueError(f"{name} camera must be attached to {expected}.")
        return self

    @property
    def gripper(self) -> Literal["scene", "linear_4310"]:
        return self.gripper_model or ("scene" if self.name == "abc_crank" else "linear_4310")

    def resolved_cameras(self) -> dict[str, YamCameraCfg]:
        """Resolve full, serializable optical calibration for this preset."""
        if self.name == "abc_crank":
            return dict(self.cameras)
        if self.gripper == "scene":  # the crank on this station: its top camera; the wrists ride the crank (task XML)
            top = YamVariantCfg(name=self.name).resolved_cameras()["top"]
            return {"top": self.cameras.get("top", top)}
        cameras = _d405_cameras()
        if self.name == "yam_cell_zed":
            cameras = _robodojo_cameras()
        elif self.name in _PLATFORM_TOPS:
            position, quaternion, housing, lens, source = _PLATFORM_TOPS[self.name]
            cameras["top"] = YamCameraCfg(
                parent="arm_midpoint", position=position, quaternion=quaternion, housing=housing, **lens,
                provenance=f"{source} ABC arm baseline and kinematics retained.",
            )
        return {**cameras, **self.cameras}

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "gripper": self.gripper,
            "station": {"abc_box_d405": "table", "molmoact2": "table", "linearbot": "linearbot"}.get(self.name, "cell"),
            "cameras": {name: camera.model_dump(mode="json") for name, camera in self.resolved_cameras().items()},
        }

    def validate_camera_sizes(self, sizes: Mapping[str, tuple[int, int]]) -> None:
        """Require proportional viewports for every supplied calibrated camera."""
        cameras = self.resolved_cameras()
        if cameras:
            for name, size in sizes.items():
                if name in cameras:  # ABC + a top swap: its task XML wrists take any size
                    cameras[name].intrinsics_at(size)

    def default_camera_sizes(self) -> dict[str, tuple[int, int]]:
        """Use 640-pixel-wide top and 320-pixel-wide wrists at native aspect."""
        cameras = self.resolved_cameras()
        sizes = {
            name: (width * cameras[name].resolution[1] // cameras[name].resolution[0], width)
            for name, width in zip(_CAMERA_NAMES, (640, 320, 320), strict=True)
            if name in cameras
        }
        self.validate_camera_sizes(sizes)
        return sizes


def all_yam_variants() -> tuple[YamVariantCfg, ...]:
    """The original ABC robot and all four new hardware presets."""
    return tuple(YamVariantCfg(name=name) for name in VARIANT_LABELS)


def sample_yam_variant(variants: tuple[YamVariantCfg, ...], seed: int) -> YamVariantCfg:
    """Uniform episode choice without consuming the native task randomizer's RNG."""
    if not variants:
        raise ValueError("At least one YAM variant is required.")
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0x59414D,)))
    return variants[int(rng.integers(len(variants)))]


def _add_component(spec: Any, body: Any, prefix: str, component: str, pos: tuple, quat: tuple) -> None:
    """Add a camera component's visual geoms to body at (pos, quat); its assets are added once per spec."""
    import mujoco

    root = ElementTree.parse(_CAMERAS / component / "component.xml").getroot()
    tag = f"hw_{component}_"
    if not any(mesh.name.startswith(tag) for mesh in spec.meshes):
        for a in root.find("asset"):
            n, file = tag + a.get("name"), str(_CAMERAS / component / a.get("file", ""))
            if a.tag == "mesh":
                mesh = spec.add_mesh(name=n, file=file)
                if a.get("scale"):
                    mesh.scale = np.fromstring(a.get("scale"), sep=" ")
                if a.get("inertia") == "shell":
                    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
            elif a.tag == "texture":
                spec.add_texture(name=n, type=mujoco.mjtTexture.mjTEXTURE_2D, file=file)
            elif a.tag == "material":
                m = spec.add_material(name=n, specular=float(a.get("specular", 0.5)), shininess=float(a.get("shininess", 0.5)))
                if a.get("rgba"):
                    m.rgba = np.fromstring(a.get("rgba"), sep=" ")
                if a.get("texture"):
                    m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tag + a.get("texture")
    types = {"mesh": mujoco.mjtGeom.mjGEOM_MESH, "box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}
    for i, g in enumerate(root.find("worldbody/body").findall("geom")):
        gpos = np.fromstring(g.get("pos", "0 0 0"), sep=" ")
        gquat = np.fromstring(g.get("quat", "1 0 0 0"), sep=" ")
        p = np.zeros(3)
        mujoco.mju_rotVecQuat(p, gpos, np.asarray(quat, dtype=float))
        kw = {"material": tag + g.get("material")} if g.get("material") else {"rgba": np.fromstring(g.get("rgba", "1 1 1 1"), sep=" ")}
        geom = body.add_geom(
            name=f"{prefix}_{g.get('name', f'part{i}')}",
            type=types[g.get("type", "mesh")],
            pos=np.asarray(pos) + p,
            quat=_multiply(quat, gquat),
            contype=0,
            conaffinity=0,
            group=2,
            density=0,
            **kw,
        )
        if g.get("mesh"):
            geom.meshname = tag + g.get("mesh")
        if g.get("size"):
            size = np.fromstring(g.get("size"), sep=" ")
            geom.size = np.pad(size, (0, 3 - len(size)))


class YamVariant:
    """Compose station and camera geometry without changing the ABC action frame."""

    def __init__(self, cfg: YamVariantCfg):
        self.cfg = cfg

    def compose(self, spec: mujoco.MjSpec) -> mujoco.MjSpec:
        import mujoco

        identity = json.dumps(self.cfg.metadata(), sort_keys=True)
        marker = spec.text(_VARIANT_MARKER)
        if marker is not None:
            if marker.data != identity:
                raise ValueError("Scene already carries a different YAM variant/calibration.")
            return spec
        if self.cfg.name == "abc_crank" and not self.cfg.cameras:
            spec.add_text(name=_VARIANT_MARKER, data=identity)
            return spec
        source = spec.compile()
        data = mujoco.MjData(source)
        mujoco.mj_forward(source, data)
        midpoint = (data.body("left_arm").xpos + data.body("right_arm").xpos) / 2
        # Keep element handles: MjSpec's compiled name indices become stale during deletion.
        bodies = {body.name: body for body in spec.bodies}
        for name in self.cfg.resolved_cameras():  # all three, or the top one alone under the crank gripper
            # These bodies own both the previous optical frame and its physical housing.
            spec.delete(bodies[f"{name}_camera_d405"])
        if self.cfg.name in ("abc_box_d405", *_PLATFORM_TOPS):
            # The platform carries the arms in place of the cell frame; the task table stays in front.
            self._open_station(spec, plate=self.cfg.name == "abc_box_d405")
        if self.cfg.name in _PLATFORM_TOPS:
            self._platform(spec, self.cfg.name, midpoint)
        for name, camera in self.cfg.resolved_cameras().items():
            parent = spec.worldbody if camera.parent == "arm_midpoint" else bodies[camera.parent]
            position = np.asarray(camera.position)
            if camera.parent == "arm_midpoint":
                position = position + midpoint
            body = parent.add_body(
                name=f"{name}_hardware_camera",
                pos=position,
                quat=camera.quaternion,
                gravcomp=1,
            )
            self._housing(spec, body, name, camera)
            width, height = camera.resolution
            body.add_camera(
                name=name,
                quat=[0, 1, 0, 0],
                resolution=[width, height],
                sensor_size=[1, 1],
                focal_pixel=camera.focal_pixels,
                # MuJoCo offsets its frustum centre; OpenCV locates the optical axis in the image.
                principal_pixel=[width / 2 - camera.principal_pixels[0], height / 2 - camera.principal_pixels[1]],
            )
        spec.add_text(name=_VARIANT_MARKER, data=identity)
        return spec

    @staticmethod
    def _platform(spec: mujoco.MjSpec, name: str, midpoint: np.ndarray) -> None:
        """Static platform visuals (models/platforms/<name>/platform.json), in the arm-midpoint frame."""
        import mujoco

        root = _PLATFORMS / name
        desc = json.loads((root / "platform.json").read_text())
        visual = {"contype": 0, "conaffinity": 0, "group": 2, "density": 0}
        for part in desc["parts"]:
            mesh = f"{name}_platform_{part['mesh']}"
            spec.add_mesh(name=mesh, file=str(root / f"{part['mesh']}.stl"))
            spec.worldbody.add_geom(name=mesh, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, pos=midpoint,
                                    rgba=part["rgba"], **visual)
        types = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER, "sphere": mujoco.mjtGeom.mjGEOM_SPHERE}
        for i, prim in enumerate(desc["prims"]):
            spec.worldbody.add_geom(name=f"{name}_platform_{prim.get('name', i)}", type=types[prim["type"]],
                                    pos=midpoint + prim["pos"], quat=prim["quat"], size=np.pad(prim["size"], (0, 3 - len(prim["size"]))),
                                    rgba=prim["rgba"], **visual)

    @staticmethod
    def _open_station(spec: mujoco.MjSpec, plate: bool = True) -> None:
        import mujoco

        geoms = {geom.name: geom for geom in spec.geoms}
        for wall in ("back", "left", "right"):
            for suffix in ("wall", "wall_collision"):
                geom = geoms.get(f"{wall}_{suffix}")
                if geom is not None:
                    spec.delete(geom)
        gate = next((body for body in spec.bodies if body.name == "gate_collision"), None)
        if gate is not None:
            spec.delete(gate)
        for geom in list(spec.worldbody.geoms):
            if geom.meshname == "base_visual_gate":
                spec.delete(geom)
        # Without the cell frame the task table needs its own legs (visual only; the table and its objects are unchanged).
        table = next((geom for geom in spec.geoms if geom.name == "table_plane"), None)  # some tasks (the conveyor) have none
        (x, y, z), (hx, hy) = (table.pos, table.size[:2]) if table is not None else ((0, 0, 0), (0, 0))  # a plane at the table top
        for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)) if table is not None else ()):
            spec.worldbody.add_geom(
                name=f"open_table_leg_{i}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[x + sx * (hx - 0.03), y + sy * (hy - 0.03), (z - 0.01) / 2],
                size=[0.02, 0.02, (z - 0.01) / 2],
                rgba=[0.62, 0.63, 0.64, 1],
                contype=0,
                conaffinity=0,
                group=2,
            )
        if not plate:
            return
        # Portable fixtures use a plain bench; the task's work surface and objects stay intact.
        spec.worldbody.add_geom(
            name="portable_mount_plate",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.24, 0, 0.745],
            size=[0.09, 0.40, 0.005],
            rgba=[0.12, 0.13, 0.14, 1],
            contype=0,
            conaffinity=0,
            group=2,
        )

    @staticmethod
    def _housing(spec: mujoco.MjSpec, body: Any, name: str, camera: YamCameraCfg) -> None:
        import mujoco

        if camera.housing in _HOUSINGS:
            component, offset, mount = _HOUSINGS[camera.housing]
            _add_component(spec, body, f"{name}_camera", component, offset, (0, 0, 0, 1))
            if mount is not None:
                mesh_name = f"hardware_{mount}"
                if not any(mesh.name == mesh_name for mesh in spec.meshes):
                    spec.add_mesh(name=mesh_name, file=str(_SOURCE / f"{mount}.stl"))
                body.add_geom(
                    name=f"{name}_camera_mount",
                    type=mujoco.mjtGeom.mjGEOM_MESH,
                    meshname=mesh_name,
                    contype=0,
                    conaffinity=0,
                    group=2,
                    density=0,
                    rgba=[0.28, 0.29, 0.30, 1],
                )
        if camera.housing.startswith("d405"):
            halfsize = [0.021, 0.021, 0.0115]
            mass = 0.060
        elif camera.housing == "zed_gs_wide":
            halfsize, mass = [0.0155, 0.0155, 0.0263], 0.055
        elif camera.housing == "zed_x_stereo":
            halfsize, mass = [0.0875, 0.015, 0.0215], 0.239
        else:
            halfsize, mass = [0.045, 0.0125, 0.0125], 0.072
        # A convex housing proxy lets cameras contact objects without filling mount recesses.
        body.add_geom(
            name=f"{name}_cam_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.06 if camera.housing == "zed_x_stereo" else 0, 0, -halfsize[2]],
            size=halfsize,
            mass=mass,
            group=3 if camera.housing in _HOUSINGS else 2,  # hidden where a housing model draws the camera
            friction=[0.5, 0.005, 0.0001],
            rgba=[0.22, 0.23, 0.24, 1],
        )

    def validate_model(self, model: mujoco.MjModel) -> None:
        import mujoco

        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, _VARIANT_MARKER)
        if index < 0:
            raise ValueError("Cached model has no YAM hardware identity.")
        start, size = model.text_adr[index], model.text_size[index]
        identity = bytes(model.text_data[start : start + size]).rstrip(b"\0").decode()
        if identity != json.dumps(self.cfg.metadata(), sort_keys=True):
            raise ValueError("Cached YAM variant/calibration does not match the requested hardware.")


YamVariantCfg.module_cls = YamVariant
