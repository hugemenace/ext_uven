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

from bpy.props import IntProperty
from bpy.types import Context, Operator

from ..lib.polling import SWAP_RESOLUTION
from .operator_base import UvenOperatorBase
from ...common.operators import OperatorResult
from ...common.polling import poll_with_message
from ..properties.accessors import get_bake_set, get_pack_settings, get_shader_bake_settings


# A preset is one number, which can only mean a square texture. So a preset links
# the two axes again, to keep the resolution matching the preset that set it.
class UV_OT_uven_set_resolution(UvenOperatorBase):
    bl_idname = "uv.uven_set_resolution"
    bl_label = "Set Resolution"
    bl_description = "Set the texture width and height to this size"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    value: IntProperty(
        name="Resolution",
        description="Texture width and height, in pixels",
        default=2048,
        min=1,
        options={"HIDDEN"},
    )

    def execute(self, context: Context) -> OperatorResult:
        settings = get_pack_settings(context.scene)
        settings.link_resolution = True
        settings.resolution_x = self.value

        return {"FINISHED"}


# This is only offered while the width and height differ, which means they
# are unlinked. So neither assignment is changed back by the other's update.
class UV_OT_uven_swap_resolution(UvenOperatorBase):
    bl_idname = "uv.uven_swap_resolution"
    bl_label = "Swap Resolution"
    bl_description = "Swap the texture width and height"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context: Context) -> bool:
        return poll_with_message(cls, context, *SWAP_RESOLUTION)

    def execute(self, context: Context) -> OperatorResult:
        settings = get_pack_settings(context.scene)
        settings.resolution_x, settings.resolution_y = settings.resolution_y, settings.resolution_x

        return {"FINISHED"}


class OBJECT_OT_uven_set_resolution(UvenOperatorBase):
    bl_idname = "object.uven_set_resolution"
    bl_label = "Set Resolution"
    bl_description = "Set the bake width and height to this size"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    value: IntProperty(
        name="Resolution",
        description="Bake width and height, in pixels",
        default=1024,
        min=1,
        options={"HIDDEN"},
    )

    def execute(self, context: Context) -> OperatorResult:
        settings = get_bake_set(context.scene)
        settings.link_resolution = True
        settings.resolution_x = self.value

        return {"FINISHED"}


# The shader bake follows the bake set's resolution by default, and the bake set follows the packer's.
# These presets set the shader bake's own resolution, which is used if it does not follow the bake set.
class NODE_OT_uven_set_resolution(UvenOperatorBase):
    bl_idname = "node.uven_set_resolution"
    bl_label = "Set Resolution"
    bl_description = "Set the bake width and height to this size"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    value: IntProperty(
        name="Resolution",
        description="Bake width and height, in pixels",
        default=1024,
        min=1,
        options={"HIDDEN"},
    )

    def execute(self, context: Context) -> OperatorResult:
        settings = get_shader_bake_settings(context.scene)
        settings.link_resolution = True
        settings.resolution_x = self.value

        return {"FINISHED"}


CLASSES: tuple[type[Operator], ...] = (
    UV_OT_uven_set_resolution,
    UV_OT_uven_swap_resolution,
    OBJECT_OT_uven_set_resolution,
    NODE_OT_uven_set_resolution,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
