#
#     ▗ ▐▖  ▂▏  ▃▅ ▄▇▛▀▔
#    ▕█▁█▏▟▘▓▌▗▓▀▁ █▙▅▏
#    ▟█▜▓▕█▕█▘▓▘▝▒▏█▒▃▄▖ ▂           ▁  ▂▂▃▅▆▇▛
#    ▟▌▟▌▕█▓▀ ▜▅▆▛ ▀▀▔▔ ▟▓▏  ▅▅   ▄▇█▓▀▐██▛▀▀▔
#    ▔▏▓▘▕▃   ▁▂▂▄▄ ▃  ▗█▛  ▟█▓ ▕██▀▔  ▓█▂▃▖
#   ▗▆▖  ▓█▏▗▇█▒▛▀▔▐█▙ ▟▓▏ ▟█▜█▂▟█▏    ██▀▀▔
#   ███▏▟██▏▟█▒▂▂  ▓██▌█▛▗▆███▒▛▜█▄▂▂▃▃█▙▄▄▄▄▏
#  ▗██▒▓███▏██▓▛▘ ▕█████▌▐█▀▔▐█▙ ▀▜▓▛▀▔▀▀▀▀▔▔
#  ▟█▘██▛▓█▏█▙▂▂▃▃▕██░██▏▝▘  ▕██
#  █▌ ▝▘ ██▏▜▛▛▀▀▔ ▔▔ ▐█▏
#  ▝▏    ▜█▖
#        ▝█▏
#
# UVen: GPU UV packing and hardware ray-traced texture baking
# Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
# ~~~


import bpy

from collections.abc import Iterable
from typing import Any, Optional, cast
from bpy.types import Image, Object, Context, ShaderNodeTree, SpaceNodeEditor, ShaderNodeTexImage

from .. import native


LEGEND_PROPERTY = "uven_id_legend"

GROUP_NAME = "UVen ID Mask"

# Wide enough for 8-bit quantisation and dithering, and much narrower than the difference between two generated hues.
DEFAULT_TOLERANCE = 0.01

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


def active_image_node(context: Context) -> Optional[ShaderNodeTexImage]:
    space = context.space_data

    if space is None or space.type != "NODE_EDITOR":
        return None

    space = cast(SpaceNodeEditor, space)

    if space.tree_type != "ShaderNodeTree" or space.edit_tree is None:
        return None

    node = space.edit_tree.nodes.active

    if node is None or node.type != "TEX_IMAGE":
        return None

    return cast(ShaderNodeTexImage, node)


# The group is reused by name, so the user's edits inside the group are kept when another mask is added.
def node_group() -> ShaderNodeTree:
    existing = bpy.data.node_groups.get(GROUP_NAME)

    if existing is not None and existing.bl_idname == "ShaderNodeTree":
        return cast(ShaderNodeTree, existing)

    group = cast(ShaderNodeTree, bpy.data.node_groups.new(GROUP_NAME, "ShaderNodeTree"))
    interface = cast(Any, group.interface)

    interface.new_socket("ID", in_out="INPUT", socket_type="NodeSocketColor")
    interface.new_socket("Target", in_out="INPUT", socket_type="NodeSocketColor")

    tolerance = interface.new_socket("Tolerance", in_out="INPUT", socket_type="NodeSocketFloat")
    tolerance.default_value = DEFAULT_TOLERANCE
    tolerance.min_value = 0.0
    tolerance.max_value = 1.0

    # The previous mask's output, so masks chain together without a Math node between each pair.
    mask = interface.new_socket("Mask", in_out="INPUT", socket_type="NodeSocketFloat")
    mask.default_value = 0.0
    mask.min_value = 0.0
    mask.max_value = 1.0

    interface.new_socket("Mask", in_out="OUTPUT", socket_type="NodeSocketFloat")

    nodes = group.nodes
    links = group.links

    inputs = nodes.new("NodeGroupInput")
    inputs.location = (-400.0, 0.0)

    distance = cast(Any, nodes.new("ShaderNodeVectorMath"))
    distance.operation = "DISTANCE"
    distance.location = (-200.0, 100.0)

    within = cast(Any, nodes.new("ShaderNodeMath"))
    within.operation = "LESS_THAN"
    within.location = (0.0, 100.0)

    combined = cast(Any, nodes.new("ShaderNodeMath"))
    combined.operation = "MAXIMUM"
    combined.location = (200.0, 0.0)

    outputs = nodes.new("NodeGroupOutput")
    outputs.location = (400.0, 0.0)

    links.new(inputs.outputs["ID"], distance.inputs[0])
    links.new(inputs.outputs["Target"], distance.inputs[1])
    links.new(distance.outputs["Value"], within.inputs[0])
    links.new(inputs.outputs["Tolerance"], within.inputs[1])
    links.new(within.outputs[0], combined.inputs[0])
    links.new(inputs.outputs["Mask"], combined.inputs[1])
    links.new(combined.outputs[0], outputs.inputs["Mask"])

    return group


def _colour(values: Iterable[float]) -> Colour:
    red, green, blue = values

    return float(red), float(green), float(blue)
