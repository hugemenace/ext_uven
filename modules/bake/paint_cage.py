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

from bpy.types import Context, Operator

from ... import HOST
from ..lib import paint_maps
from ..lib.polling import PAINT_MAP
from ...common.errors import report_error
from ...common.operators import OperatorResult
from ..properties.accessors import get_bake_set
from ...common.polling import poll_with_message
from ..core.operator_base import UvenOperatorBase
from .paint_skew import stamp_layout, start_painting


class OBJECT_OT_uven_paint_cage(UvenOperatorBase):
    bl_idname = "object.uven_paint_cage"
    bl_label = "Paint Cage"
    bl_description = (
        "Paint the cage map on the active group's low-poly"
    )

    @classmethod
    def poll(cls, context: Context) -> bool:
        return poll_with_message(cls, context, *PAINT_MAP)

    def execute(self, context: Context) -> OperatorResult:
        try:
            settings = get_bake_set(context.scene)
            low = settings.active_low()

            if low is None:
                self.report({"ERROR"}, "The active group has no low-poly to paint on")

                return {"CANCELLED"}

            image = paint_maps.ensure_map(settings, paint_maps.CAGE)

            stamp_layout(context, settings, image)
            start_painting(context, low, image)
            self.report({"INFO"}, f"Painting {image.name}. Black moves the cage in, white moves it out")

            return {"FINISHED"}
        except Exception as error:
            report_error(context, HOST, error)

            return {"CANCELLED"}


CLASSES: tuple[type[Operator], ...] = (
    OBJECT_OT_uven_paint_cage,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
