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

from bpy.types import Context
from bpy.props import BoolProperty, IntProperty

from ... import HOST
from .tabs import TABS
from ...common import ui
from ...common.host import package
from ...common.preference_store import PreferenceStore
from ...common.usage_stats import UsageStatsPreferences


class UvenPreferences(UsageStatsPreferences, bpy.types.AddonPreferences):
    bl_idname = package()

    tab: ui.tab_property(TABS)

    thread_count: IntProperty(
        name="Thread Count",
        description="Worker threads used for packing and baking. 0 uses every available core",
        default=0,
        min=0,
        soft_max=256,
    )

    free_bake_memory: BoolProperty(
        name="Free GPU Memory After Baking",
        description=(
            "Free the high-polys' acceleration structures from the GPU after every bake, leaving the memory to "
            "Blender. The next bake builds them again, which takes a few seconds on a dense high-poly"
        ),
        default=False,
    )

    debug_timings: BoolProperty(
        name="Bake Profile",
        description=(
            "Print a phase-by-phase timing report to the console after every bake, and write it "
            "beside the maps as a JSON file so runs can be compared"
        ),
        default=False,
    )

    def draw(self, context: Context) -> None:
        ui.draw_preferences(self, HOST, TABS)


STORE = PreferenceStore(UvenPreferences)


def register() -> None:
    STORE.register()


def unregister() -> None:
    STORE.unregister()
