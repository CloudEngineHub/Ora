# Playground viewer wheels

The ABC simulator and YAM hardware environments install these wheels through their declared `uv` sources. Both wheels include their upstream licenses.

| Wheel | Playground behavior | SHA-256 |
| --- | --- | --- |
| `mjviser-0.0.14+colors.2` | Applies MuJoCo's geometry and material RGBA precedence when exporting meshes, primitives and textures to the viewer. | `8df93fa8407072100d6bcb9d0c61bb30c992889d0879e0513d5abe2d1f697891` |
| `viser-1.1.1+atomic.4` | Submits the station's composer form atomically. | `d0829ff7136e32fe82accb9fb05f8cb789ed1029dc434dec1e4e20222a7da785` |

The color build uses upstream `mjviser-0.0.14-py3-none-any.whl` (SHA-256 `4b09f8e90506fc4a71d76fc628872147157947e9292428213ab78cfe137c9a26`). An explicit geometry color takes precedence over its material. A geometry with the default RGBA inherits the material color, including its texture tint. Moving-body batching and textured-mesh merging use that resolved color.
