# Linear 4310 finger collision parts

`linear_4310.json` contains derived convex collision vertices in each finger's
body frame. The visual STL files and their provenance remain unmodified in
`../grippers/linear_4310/`. These derived parts retain the source assets' MIT
license; see that directory's `LICENSE` and `provenance.json`.

Each finger has a triangular opening. A single convex hull fills that opening
and produces contacts in empty space. The replacement partitions the pinned
mesh into a distal pad, two supports (split at their rounded ends), a recessed
crossbar, and mounting-rail sections. Each section is clipped from the visual
triangles before taking its own convex hull. Coordinates are rounded to one
micrometre before hull construction to remove floating-point surface noise.
Source STL SHA-256 hashes are recorded in the JSON.

Each part is transformed into its original finger body frame. Runtime composition adds
the vertices as zero-density mesh geoms with identity local transforms.

The housing collision hull, visual geometry, inertia, joints, actuator gains,
contact dimension, priority, and solver parameters are unchanged. Gripper
collision friction is `[4, 0.005, 0.0001]`: sliding remains 4, while torsional
and rolling friction scales are reduced to 5 mm and 0.1 mm. These are provisional
simulation settings, not calibrated hardware parameters. The collision shapes
are convex approximations of individual solid sections, not triangle-mesh
collision. Contact tests cover probes through both openings,
pad-surface clearance/contact, free-cube lifts at two grasp depths, opening to
release, and a missed grasp below the fingertips. An eccentric shallow-grasp
regression checks that a cube offset 25 mm in either lateral direction rotates
toward a hanging equilibrium while remaining supported; a centered grasp stays
nearly upright.
