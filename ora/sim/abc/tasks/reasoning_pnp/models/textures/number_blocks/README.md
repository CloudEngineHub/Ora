# Number-block faces

The puzzle scenes load these 176 RGB textures. Ten styles use original stroke and
bitmap artwork. The spelling-cube style uses glyphs rendered from DejaVu Serif Bold.
Each style supplies digits 0–9, addition, subtraction, multiplication, division,
equals and a blank face.

| Style | Numerals and surface |
| --- | --- |
| `seven_segment` | Original segment proportions, white ink on flat slate |
| `bold` | Broad equation segments, white ink on graphite |
| `regular` | Narrow equation segments, dark ink on ivory |
| `compact` | Compact equation segments, dark ink on yellow |
| `rounded` | Connected rounded strokes, cream ink on navy |
| `stencil` | Interrupted strokes, cream ink on olive paper |
| `outline` | Hollow strokes, dark outlines on cream |
| `dot_matrix` | 5×7 dots, amber on charcoal |
| `slab` | Terminal serifs, brown ink over horizontal wood grain |
| `handwritten` | Slanted irregular strokes, blue ink on paper |
| `spelling_cube` | Bold serif numerals, ivory panel and red painted frame on wood |

The spelling-cube preset follows the wood body, inset light panel, colored border
and serif lettering of the ABC spelling cubes. It uses original face decoration
and rendered numerals. Its wooden sides match the face texture. Bitstream Vera
covers the original font, and the DejaVu changes are public domain. See the
[font license](LICENSE-DejaVu.txt).

Style selection depends on the episode seed independently of symbol identity.
All blocks and the query/equation use the same style within an episode.
The top faces keep fixed high-contrast palettes; cube side colors are sampled
independently, with the original slate cube retained for the seven-segment
number/query candidate. Each texture is 128×128 pixels, generated with supersampling.
Rows are stored bottom-to-top. Scene UVs map U along −Y and V along +X,
preserving the aligned numeral orientation.

Faces are massless, noncolliding meshes 0.01 mm above the original block surface.
Randomization records the material texture IDs for exact replay.
