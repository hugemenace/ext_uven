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

from bpy.types import Context, Event, Operator

from ...common.operators import OperatorResult
from ..core.operator_base import UvenOperatorBase
from ..properties.accessors import get_pack_settings


# The UV map names the mesh's data and is not a packing setting, so the reset keeps it.
KEPT_PROPERTIES: tuple[str, ...] = ("rna_type", "uv_map")


class UV_OT_uven_reset_pack_settings(UvenOperatorBase):
    bl_idname = "uv.uven_reset_pack_settings"
    bl_label = "Reset Pack Settings"
    bl_description = "Reset all pack settings to their defaults and clear the results"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    def invoke(self, context: Context, event: Event) -> OperatorResult:
        window_manager = context.window_manager
        assert window_manager is not None

        return window_manager.invoke_confirm(
            self,
            event,
            title="Reset Pack Settings",
            message="Reset all pack settings to their defaults?",
            confirm_text="Reset",
            icon="WARNING",
        )

    # `property_unset` does not run update callbacks, so the stack overlay is updated for Show Stacks here.
    def execute(self, context: Context) -> OperatorResult:
        from ..ui import stack_overlay

        settings = get_pack_settings(context.scene)

        for prop in settings.bl_rna.properties:
            if prop.identifier not in KEPT_PROPERTIES:
                settings.property_unset(prop.identifier)

        stack_overlay.set_enabled(settings.show_stacks)

        return {"FINISHED"}


CLASSES: tuple[type[Operator], ...] = (
    UV_OT_uven_reset_pack_settings,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
