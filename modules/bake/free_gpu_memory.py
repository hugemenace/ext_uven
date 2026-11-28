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

from bpy.types import Context, Operator

from ..lib import bake_cache
from ..lib.polling import FREE_GPU_MEMORY
from ...common.operators import OperatorResult
from ...common.polling import poll_with_message
from ..core.operator_base import UvenOperatorBase


class OBJECT_OT_uven_free_gpu_memory(UvenOperatorBase):
    bl_idname = "object.uven_free_gpu_memory"
    bl_label = "Free GPU Memory"
    bl_description = (
        "Free the high-polys' acceleration structures that UVen keeps on the GPU between bakes. "
        "The next bake builds them again"
    )
    bl_options = {"REGISTER", "INTERNAL"}

    @classmethod
    def poll(cls, context: Context) -> bool:
        return poll_with_message(cls, context, *FREE_GPU_MEMORY)

    def execute(self, context: Context) -> OperatorResult:
        freed = bake_cache.clear()

        self.report({"INFO"}, f"Freed {freed} high-poly{'' if freed == 1 else 's'} from the GPU")

        return {"FINISHED"}


CLASSES: tuple[type[Operator], ...] = (
    OBJECT_OT_uven_free_gpu_memory,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
