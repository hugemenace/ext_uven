# ██╗   ██╗██╗   ██╗███████╗███╗   ██╗
# ██║   ██║██║   ██║██╔════╝████╗  ██║
# ██║   ██║██║   ██║█████╗  ██╔██╗ ██║
# ██║   ██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
# ╚██████╔╝ ╚████╔╝ ███████╗██║ ╚████║
#  ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═══╝
# UVen: GPU UV packing and hardware ray-traced texture baking
# Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
# ~~~


from typing import Any, Optional
from bpy.types import Image, Object
from collections.abc import Iterable

from .. import native


LEGEND_PROPERTY = "uven_id_legend"

Colour = tuple[float, float, float]

Legend = list[tuple[str, Colour]]


# Only a high-poly colours a texel, so a material that is only on a low-poly is not in the map. An
# object with no slots reads as entry zero, which has no name, so it adds nothing to the legend.
def material_legend(highs: list[Object], names: list[str], colours: Any, remaps: dict[str, Any], source: str) -> Legend:
    used = sorted({int(index) for obj in highs if obj.material_slots for index in remaps[obj.name]})
    table = colours.reshape(-1, 3)

    if source == "VIEWPORT":
        return [(names[index], _colour(table[index])) for index in used]

    return [(names[index], _colour(native.hue_colour(index))) for index in used]


# The objects are numbered across the whole set in the order the bake
# marshals them, which is the order `job.rs` assigns object IDs in.
def object_legend(highs: list[Object]) -> Legend:
    return [(obj.name, _colour(native.hue_colour(index))) for index, obj in enumerate(highs)]


def store(image: Image, legend: Legend) -> None:
    image[LEGEND_PROPERTY] = [{"name": name, "color": list(colour)} for name, colour in legend]


def read(image: Optional[Image]) -> Legend:
    if image is None:
        return []

    entries = image.get(LEGEND_PROPERTY) or []

    return [(str(entry["name"]), _colour(entry["color"])) for entry in entries]


def _colour(values: Iterable[float]) -> Colour:
    red, green, blue = values

    return float(red), float(green), float(blue)
