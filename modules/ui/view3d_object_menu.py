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

from typing import Any, cast
from bpy.types import Context, Menu, UILayout


class UVEN_MT_object(Menu):
    bl_idname = "UVEN_MT_object"
    bl_label = "UVen"

    def draw(self, context: Context) -> None:
        cast(UILayout, self.layout).operator("object.uven_simplify_geometry", text="Simplify Geometry")


def _draw_object_menu(self: Menu, context: Context) -> None:
    layout = cast(UILayout, self.layout)
    layout.separator()
    layout.menu(UVEN_MT_object.bl_idname)


def register() -> None:
    bpy.utils.register_class(UVEN_MT_object)
    bpy.types.VIEW3D_MT_object.append(cast(Any, _draw_object_menu))
    bpy.types.VIEW3D_MT_object_context_menu.append(cast(Any, _draw_object_menu))


def unregister() -> None:
    bpy.types.VIEW3D_MT_object_context_menu.remove(cast(Any, _draw_object_menu))
    bpy.types.VIEW3D_MT_object.remove(cast(Any, _draw_object_menu))
    bpy.utils.unregister_class(UVEN_MT_object)
