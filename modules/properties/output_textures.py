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
# UVen: Ray-traced map and texture baker with fast GPU UV packing
# Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
# ~~~


import bpy

from bpy.types import Image, PropertyGroup
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty

from .bake_set import BIT_DEPTH_ITEMS
from ..lib.bake_maps import SINGLE_MAP_ITEMS
from ..lib.output_textures import DITHER_ITEMS, SOCKET_ITEMS, SOURCE_ITEMS, SWIZZLE_ITEMS


# A channel has a field for every kind of source, and the panel only draws the fields that the chosen source reads.
class UvenOutputChannel(PropertyGroup):
    source: EnumProperty(
        name="Source",
        description="Where this channel's values come from",
        items=SOURCE_ITEMS,
        default="NONE",
    )

    socket: EnumProperty(
        name="Socket",
        description="The material input to bake into this channel",
        items=SOCKET_ITEMS,
        default="BASE_COLOR",
    )

    map: EnumProperty(
        name="Map",
        description="The Map Baker map to read into this channel",
        items=SINGLE_MAP_ITEMS,
        default="AMBIENT_OCCLUSION",
    )

    image: PointerProperty(
        name="Image",
        description="The image to read into this channel",
        type=Image,
    )

    swizzle: EnumProperty(
        name="Swizzle",
        description="The source channel to read",
        items=SWIZZLE_ITEMS,
        default="R",
    )

    invert: BoolProperty(
        name="Invert",
        description="Invert the values. Turns roughness into smoothness",
        default=False,
    )

    constant: FloatProperty(
        name="Value",
        description="The value for the whole channel",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )


# One written file, composed channel by channel. The bit depth is set per output and
# not per set, because a normal needs sixteen bits and a mixmap of three masks does
# not. There is no colour space setting, because it comes from the channels' sources.
class UvenOutputTexture(PropertyGroup):
    name: StringProperty(
        name="Name",
        description='Name used in the filename. "mixmap" saves texture_mixmap.png',
        default="output",
    )

    enabled: BoolProperty(
        name="Enabled",
        description="Include this output texture in the bake",
        default=True,
    )

    bit_depth: EnumProperty(
        name="Depth",
        description="Bits per color channel in the saved PNG",
        items=BIT_DEPTH_ITEMS,
        default="8",
    )

    # On by default, because an eight-bit image bands without it, and the noise it adds is
    # one quantisation step. Only a normal map has a channel that is better left undithered.
    dither: EnumProperty(
        name="Dither",
        description="Reduce banding in 8-bit images. Ignored at 16-bit",
        items=DITHER_ITEMS,
        default="STANDARD",
    )

    r: PointerProperty(type=UvenOutputChannel)
    g: PointerProperty(type=UvenOutputChannel)
    b: PointerProperty(type=UvenOutputChannel)
    a: PointerProperty(type=UvenOutputChannel)


# `UvenOutputChannel` comes first, because a `PointerProperty` needs its type registered before the group that holds it.
CLASSES: tuple[type[PropertyGroup], ...] = (
    UvenOutputChannel,
    UvenOutputTexture,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
