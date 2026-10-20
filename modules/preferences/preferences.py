# ██╗   ██╗██╗   ██╗███████╗███╗   ██╗
# ██║   ██║██║   ██║██╔════╝████╗  ██║
# ██║   ██║██║   ██║█████╗  ██╔██╗ ██║
# ██║   ██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
# ╚██████╔╝ ╚████╔╝ ███████╗██║ ╚████║
#  ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═══╝
# UVen: GPU UV packing and hardware ray-traced texture baking
# Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
# ~~~


import bpy

from bpy.types import Context

from ... import HOST
from .tabs import TABS
from ...common import ui
from ...common.host import package
from ...common.preference_store import PreferenceStore


class UvenPreferences(bpy.types.AddonPreferences):
    bl_idname = package()

    tab: ui.tab_property(TABS)

    def draw(self, context: Context) -> None:
        ui.draw_preferences(self, HOST, TABS)


STORE = PreferenceStore(UvenPreferences)


def register() -> None:
    STORE.register()


def unregister() -> None:
    STORE.unregister()
