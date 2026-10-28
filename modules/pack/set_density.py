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

from bpy.props import FloatProperty
from bpy.types import Context, Operator

from ...common.operators import OperatorResult
from ..core.operator_base import UvenOperatorBase
from ..properties.accessors import get_pack_settings


# A preset button cannot set a property by itself, so the panel's density presets call this
# operator. The value is in the display unit, and the property's setter converts it to px/m.
class UV_OT_uven_set_density(UvenOperatorBase):
    bl_idname = "uv.uven_set_density"
    bl_label = "Set Target Density"
    bl_description = "Set the target texel density to this value"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    value: FloatProperty(
        name="Target Density",
        description="Target texel density, in pixels per centimeter",
        default=20.48,
        min=0.0,
        options={"HIDDEN"},
    )

    def execute(self, context: Context) -> OperatorResult:
        settings = get_pack_settings(context.scene)
        settings.density_target = self.value

        return {"FINISHED"}


CLASSES: tuple[type[Operator], ...] = (
    UV_OT_uven_set_density,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
