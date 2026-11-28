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


import os
import bpy

from bpy.types import Context, Object, PropertyGroup
from bpy.props import (
    BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty,
)

from .output_textures import UvenOutputTexture
from ..config.limits import MAXIMUM_RESOLUTION
from .accessors import get_bake_set, get_pack_settings
from .bake_set import NORMAL_PRESET_FLIPS, NORMAL_PRESET_ITEMS


# EMIT ignores lighting, and the NORMAL pass is geometric, so neither gains anything
# from a second sample. This is not a setting, because no other value is useful.
SAMPLES = 1


def _is_mesh(self: "UvenShaderBakeSettings", obj: Object) -> bool:
    return obj.type == "MESH"


def _update_resolution_x(self: "UvenShaderBakeSettings", context: Context) -> None:
    if self.link_resolution and self.resolution_y != self.resolution_x:
        self.resolution_y = self.resolution_x


def _update_resolution_y(self: "UvenShaderBakeSettings", context: Context) -> None:
    if self.link_resolution and self.resolution_x != self.resolution_y:
        self.resolution_x = self.resolution_y


def _update_link_resolution(self: "UvenShaderBakeSettings", context: Context) -> None:
    if self.link_resolution:
        self.resolution_y = self.resolution_x


# If the user unlinks the resolution, the panel's current size is copied into these fields, so the user starts
# from the size that was shown. If the bake set follows the packer, the packer's size is the one that was shown.
def _update_follow_baker_resolution(self: "UvenShaderBakeSettings", context: Context) -> None:
    if self.follow_baker_resolution:
        return

    bake_set = get_bake_set(self.id_data)
    source = get_pack_settings(self.id_data) if bake_set.follow_pack_resolution else bake_set
    self.link_resolution = source.link_resolution
    self.resolution_x = source.resolution_x
    self.resolution_y = source.resolution_y


# The shader bake bakes a material on the low-poly to the low-poly's own UVs, so there is no high-poly, cage or skew
# here. It is a separate group from `scene.uven.bake_set`, because the two are separate steps with separate outputs.
class UvenShaderBakeSettings(PropertyGroup):
    target_object: PointerProperty(
        name="Object",
        description="The mesh to bake. Its material is baked onto its own UVs",
        type=Object,
        poll=_is_mesh,
    )

    uv_map: StringProperty(
        name="UV Map",
        description="The UV map to bake into. Leave empty to use the object's active UV map",
        default="",
    )

    outputs: CollectionProperty(type=UvenOutputTexture)

    active_output_index: IntProperty(
        name="Active Output",
        description="The output texture shown below the list",
        default=0,
        min=0,
    )

    resolution_x: IntProperty(
        name="Resolution X",
        description="Width of the baked images, in pixels",
        default=1024,
        min=1,
        max=MAXIMUM_RESOLUTION,
        soft_max=8192,
        update=_update_resolution_x,
    )

    resolution_y: IntProperty(
        name="Resolution Y",
        description="Height of the baked images, in pixels",
        default=1024,
        min=1,
        max=MAXIMUM_RESOLUTION,
        soft_max=8192,
        update=_update_resolution_y,
    )

    link_resolution: BoolProperty(
        name="Link Resolution",
        description="Keep the width and height equal",
        default=True,
        update=_update_link_resolution,
    )

    follow_baker_resolution: BoolProperty(
        name="Follow Map Baker Resolution",
        description="Use the map baker's resolution. Turn off to set it here",
        default=True,
        update=_update_follow_baker_resolution,
    )

    normal_preset: EnumProperty(
        name="Convention",
        description="Normal map convention of the target engine",
        items=NORMAL_PRESET_ITEMS,
        default="OPEN_GL",
    )

    flip_x: BoolProperty(name="Flip X", description="Flip the red channel", default=False)
    flip_y: BoolProperty(name="Flip Y", description="Flip the green channel", default=False)
    flip_z: BoolProperty(name="Flip Z", description="Flip the blue channel", default=False)

    seam_dilation: BoolProperty(
        name="Seam Aware",
        description="Fill pixels outside UV seams from the island across the seam",
        default=True,
    )

    smooth_dilation: BoolProperty(
        name="Smooth Fill",
        description="Blend the fill into a smooth gradient. Helps at low mip levels",
        default=False,
    )

    output_directory: StringProperty(
        name="Directory",
        description="Folder to save the baked images to",
        default="//textures/",
        subtype="DIR_PATH",
        options={"PATH_SUPPORTS_BLEND_RELATIVE"},
    )

    prefix: StringProperty(
        name="Prefix",
        description='Filename prefix. "crate" saves crate_mixmap.png',
        default="texture",
    )

    last_outputs: IntProperty(name="Outputs Written", default=0, options={"HIDDEN"})
    last_sockets: IntProperty(name="Sockets Shaded", default=0, options={"HIDDEN"})
    last_duration_ms: FloatProperty(name="Duration", default=0.0, options={"HIDDEN"})
    last_valid_texels: IntProperty(name="Valid Texels", default=0, options={"HIDDEN"})
    last_unshaded: IntProperty(name="Unshaded", default=0, options={"HIDDEN"})
    last_dilated: IntProperty(name="Dilated Texels", default=0, options={"HIDDEN"})
    last_overlaps: IntProperty(name="Overlaps", default=0, options={"HIDDEN"})
    last_skipped: IntProperty(name="Skipped Triangles", default=0, options={"HIDDEN"})

    # The usual order is pack, bake the maps, then bake the shader, so following the bake set keeps
    # the outputs the same size as the maps they pack. The bake set may follow the packer in turn.
    def resolve_resolution(self) -> tuple[int, int]:
        if not self.follow_baker_resolution:
            return (self.resolution_x, self.resolution_y)

        return get_bake_set(self.id_data).resolve_resolution()

    def resolve_flips(self) -> tuple[bool, bool, bool]:
        return NORMAL_PRESET_FLIPS.get(self.normal_preset, (self.flip_x, self.flip_y, self.flip_z))

    # The file name is the prefix and the output's name, so with the prefix
    # `crate_bake`, an output called `mixmap` writes `crate_bake_mixmap.png`.
    def resolve_output_path(self, name: str) -> str:
        directory = bpy.path.abspath(self.output_directory or "//")

        return os.path.join(directory, f"{self.prefix or 'texture'}_{name or 'output'}.png")


CLASSES: tuple[type[PropertyGroup], ...] = (
    UvenShaderBakeSettings,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
