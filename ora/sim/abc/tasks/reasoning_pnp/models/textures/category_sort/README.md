# Category-sort image textures

These six textures use [Twemoji 14.0.2](https://github.com/twitter/twemoji/tree/v14.0.2)
artwork by Twitter and other contributors, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The full license is included in `LICENSE-CC-BY-4.0.txt`.

| Texture | Upstream PNG |
| --- | --- |
| `apple.png` | `assets/72x72/1f34e.png` |
| `pear.png` | `assets/72x72/1f350.png` |
| `cup.png` | `assets/72x72/2615.png` |
| `bowl.png` | `assets/72x72/1f963.png` |
| `hammer.png` | `assets/72x72/1f528.png` |
| `wrench.png` | `assets/72x72/1f527.png` |

Each upstream 72 × 72 RGBA image was composited onto a white 96 × 96 RGB
canvas at offset (12, 12), without resizing. These files are bundled with the
scene; simulation and viewing require no image downloads.

The scene maps each image onto a planar mesh with explicit UV coordinates.
The mesh is visual-only, 0.01 mm above the cube's top surface to avoid
z-fighting, and adds no mass or collision geometry. The sides remain plain.
