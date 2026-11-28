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


class UVEN_MT_shader(Menu):
    bl_idname = "UVEN_MT_shader"
    bl_label = "UVen"

    def draw(self, context: Context) -> None:
        cast(UILayout, self.layout).operator("node.uven_add_id_mask", text="ID Mask")


# Every node editor shares `NODE_MT_add`, so the submenu is only drawn in the Shader Editor.
def _draw_add_menu(self: Menu, context: Context) -> None:
    space = cast(Any, context.space_data)

    if space is None or getattr(space, "tree_type", None) != "ShaderNodeTree":
        return

    layout = cast(UILayout, self.layout)
    layout.separator()
    layout.menu(UVEN_MT_shader.bl_idname)


def register() -> None:
    bpy.utils.register_class(UVEN_MT_shader)
    bpy.types.NODE_MT_add.append(cast(Any, _draw_add_menu))


def unregister() -> None:
    bpy.types.NODE_MT_add.remove(cast(Any, _draw_add_menu))
    bpy.utils.unregister_class(UVEN_MT_shader)
