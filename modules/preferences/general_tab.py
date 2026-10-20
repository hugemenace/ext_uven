# ██╗   ██╗██╗   ██╗███████╗███╗   ██╗
# ██║   ██║██║   ██║██╔════╝████╗  ██║
# ██║   ██║██║   ██║█████╗  ██╔██╗ ██║
# ██║   ██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
# ╚██████╔╝ ╚████╔╝ ███████╗██║ ╚████║
#  ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═══╝
# UVen: GPU UV packing and hardware ray-traced texture baking
# Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
# ~~~


from bpy.types import UILayout, AddonPreferences

from .. import native


NATIVE_MISSING = "UVen's native module failed to load — every tool is disabled until it does."


def draw_native(layout: UILayout) -> None:
    if native.NATIVE_AVAILABLE:
        layout.label(text=f"Native module loaded — v{native.version()}", icon="CHECKMARK")
        layout.separator()

        return

    column = layout.box().column(align=True)
    row = column.row()
    row.alert = True
    row.label(text=NATIVE_MISSING, icon="ERROR")

    # If Blender extensions do not support this platform, there is no binary path to show.
    try:
        column.label(text=f"Expected: {native.native_path()}")
    except ImportError as error:
        column.label(text=str(error))

    layout.separator()


def draw_general(layout: UILayout, preferences: AddonPreferences) -> None:
    draw_native(layout)
