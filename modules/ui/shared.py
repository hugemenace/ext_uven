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

from typing import Any
from collections.abc import Sequence
from bpy.types import Depsgraph, Object, UILayout


def draw_native_warning(layout: UILayout) -> None:
    col = layout.column(align=True)
    col.alert = True
    col.label(text="Native module not loaded", icon="ERROR")
    col.label(text="Restart Blender, then check UVen's preferences")


def register_classes(classes: Sequence[type[Any]]) -> None:
    for cls in classes:
        bpy.utils.register_class(cls)


# A class that is not registered is skipped, so that unregistering does not stop part way.
def unregister_classes(classes: Sequence[type[Any]]) -> None:
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass


# The panels are in the sidebar, so a change made there redraws the sidebar and not
# the editor the overlay draws in. So each overlay redraws its editor's areas itself.
def redraw_areas(area_type: str) -> None:
    window_manager = bpy.context.window_manager

    if window_manager is None:
        return

    for window in window_manager.windows:
        for area in window.screen.areas:
            if area.type == area_type:
                area.tag_redraw()


def objects_changed(depsgraph: Depsgraph, transforms: bool) -> bool:
    return any(
        isinstance(update.id, Object) and (update.is_updated_geometry or (transforms and update.is_updated_transform))
        for update in depsgraph.updates
    )
