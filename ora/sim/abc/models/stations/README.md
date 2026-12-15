# YAM station camera sources

`i2rt/provenance.json` pins the source revision and SHA-256 of each vendored
file. The XML and URDF are unmodified reference kinematic models; their arm
mesh paths refer to the upstream tree, so they are **not standalone ABC scenes**.
The composer reads their camera transforms and uses the two vendored camera
assembly meshes, retaining ABC's task geometry and arm kinematics.

The CAD optical frames use OpenCV axes (+X right, +Y down, +Z forward).
MuJoCo cameras use -Z forward and +Y up, so an Rx(180°) camera rotation is
attached to each optical body. The i2rt flange is ABC `link_6` rotated 180°
about Z and translated 0.3 mm along Z; the CAD base is 9.5 mm below ABC's
arm body. The CAD's 610 mm baseline is centred on ABC's existing 620 mm baseline.

## RoboDojo ZED alignment

RoboDojo's W frame points forward along +Y. Rotating W by -90° about Z
produces ABC's axes. Its arm midpoint is `[0, -0.5, 0.7745]`;
the head is `[-0.06, -0.6664948803978528, 1.7098205295851616]`.
Use their relative transform about ABC's physical arm midpoint. The head
looks 45° below horizontal. The stereo body remains centred on the rig,
while the optical centre is 60 mm to its left.

Both wrists compose the URDF fixed transform
`xyz=[.0017,-.095,.0617], Rx(2.26798 radians)` with the camera fit
`xyz=[0,.0224,-.0113]`,
`wxyz=[.98768495584249,.15643392894807712,-.0004095440039534331,-.00258575907528707]`,
then convert the flange and camera conventions described above.

All three cameras use 1920×1200 native intrinsics,
fx=fy=733.333333333 pixels and cx=960, cy=600
(2.2 mm lens / 3 µm pixel pitch). They are undistorted pinhole approximations
with visually fitted mounts, not measured factory calibrations.

## MolmoAct 2 research kit

- [i2rt product](https://i2rt.com/products/molmoact-2-research-kit):
  80 cm 2060 extrusion, two YAM Standard arms, extendable camera desk mount.
- [Ai2 reference assembly](https://github.com/allenai/molmoact2/blob/6070080a20321b4f498ab30f28e1d09ac465edb7/assets/m.png):
  D435 overhead, D405 wrists and central adjustable mast. The file named
  `m.png` contains AVIF data.

The product and assembly references show the physical kit. The simulator
uses a nominal D435i pose. Its optical centre is `(0.05, 0.0325, 0.9205)` metres relative to
the ABC arm-base midpoint. The D405 wrists use the sourced i2rt linear mounts.
Each camera supports an explicit calibration override through `YamVariantCfg.cameras`.
The platform manifest records how the rail, feet and pole were imported.
[Platform provenance](../platforms/molmoact2/provenance.json)

Ai2's separate ManiSkill bimanual model uses a different baseline and head
pose; it is not treated as a calibrated representation of this kit.

## Render geometry

Native image shapes are D405 1280×720, D435 RGB 1920×1080 (16:9), and
ZED 1920×1200 (16:10). Uniform resizing preserves each pinhole projection;
`YamCameraCfg.intrinsics_at((height, width))` rejects a different aspect ratio
and returns scaled fx/fy/cx/cy. Native calibration remains on the MuJoCo camera
while the renderer chooses a proportional viewport.

MuJoCo 3.8+ `principalpixel` is a signed frustum-centre offset. For OpenCV
top-left-origin cx/cy, supply `(width/2 - cx, height/2 - cy)` after converting
the optical orientation to MuJoCo's viewing axes. Off-centre principal points
are tested against the compiled visualization frustum, including unequal
fx/fy and multiple proportional image sizes.
