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

from typing import Optional
from bpy.types import Context, Operator
from bpy.props import EnumProperty, IntProperty

from ..lib import output_textures
from ..lib.output_textures import OutputPreset
from ...common.operators import OperatorResult
from ...common.polling import poll_with_message
from ..core.operator_base import UvenOperatorBase
from ..lib.polling import MOVE_OUTPUT, REMOVE_OUTPUT
from ..properties.accessors import get_shader_bake_settings
from ..properties.shader_bake_settings import UvenShaderBakeSettings


PRESET_ITEMS: list[tuple[str, str, str]] = [
    ("EMPTY", "Empty", "An output texture with no channels set"),
    *[
        (preset.name, preset.name.capitalize(), f"The default {preset.name} output texture")
        for preset in output_textures.DEFAULT_OUTPUTS
    ],
]


class NODE_OT_uven_add_output(UvenOperatorBase):
    bl_idname = "node.uven_add_output"
    bl_label = "Add Output"
    bl_description = "Add an output texture to the list"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    preset: EnumProperty(
        name="Preset",
        description="Which output to add",
        items=PRESET_ITEMS,
        default="EMPTY",
        options={"HIDDEN"},
    )

    def execute(self, context: Context) -> OperatorResult:
        settings = get_shader_bake_settings(context.scene)
        self._add(settings, output_textures.DEFAULT_BY_NAME.get(self.preset))
        settings.active_output_index = len(settings.outputs) - 1

        return {"FINISHED"}

    # The name is chosen before the output is added, so the uniqueness check does not see the new output.
    def _add(self, settings: UvenShaderBakeSettings, preset: Optional[OutputPreset]) -> None:
        name = _unique_name(settings, preset.name if preset is not None else "output")
        output = settings.outputs.add()

        if preset is not None:
            output_textures.apply_preset(output, preset)

        output.name = name


class NODE_OT_uven_remove_output(UvenOperatorBase):
    bl_idname = "node.uven_remove_output"
    bl_label = "Remove Output"
    bl_description = "Remove the active output texture"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context: Context) -> bool:
        return poll_with_message(cls, context, *REMOVE_OUTPUT)

    def execute(self, context: Context) -> OperatorResult:
        settings = get_shader_bake_settings(context.scene)
        index = min(settings.active_output_index, len(settings.outputs) - 1)

        settings.outputs.remove(index)
        settings.active_output_index = max(0, min(index, len(settings.outputs) - 1))

        return {"FINISHED"}


# The outputs do not depend on each other, so their order only changes how the list reads.
class NODE_OT_uven_move_output(UvenOperatorBase):
    bl_idname = "node.uven_move_output"
    bl_label = "Move Output"
    bl_description = "Move the active output texture up or down the list"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    offset: IntProperty(name="Offset", description="How far to move it", default=-1, options={"HIDDEN"})

    @classmethod
    def poll(cls, context: Context) -> bool:
        return poll_with_message(cls, context, *MOVE_OUTPUT)

    def execute(self, context: Context) -> OperatorResult:
        settings = get_shader_bake_settings(context.scene)
        index = settings.active_output_index
        target = index + self.offset

        if not 0 <= target < len(settings.outputs):
            return {"CANCELLED"}

        settings.outputs.move(index, target)
        settings.active_output_index = target

        return {"FINISHED"}


# Two outputs with the same name write the same file, so a new output takes the next free number.
def _unique_name(settings: UvenShaderBakeSettings, base: str) -> str:
    taken = {output.name for output in settings.outputs}

    if base not in taken:
        return base

    index = 1

    while f"{base}_{index}" in taken:
        index += 1

    return f"{base}_{index}"


CLASSES: tuple[type[Operator], ...] = (
    NODE_OT_uven_add_output,
    NODE_OT_uven_remove_output,
    NODE_OT_uven_move_output,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
