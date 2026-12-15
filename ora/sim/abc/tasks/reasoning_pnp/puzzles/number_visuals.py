"""Names and side color for the committed number-block faces."""

WOOD_BODY_RGB = (213, 176, 132)
STYLES = (
    "seven_segment",
    "bold",
    "regular",
    "compact",
    "rounded",
    "stencil",
    "outline",
    "dot_matrix",
    "slab",
    "handwritten",
    "spelling_cube",
)


def texture_name(style: str, value: int) -> str:
    return f"number_{style}_{value}"
