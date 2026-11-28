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


from pathlib import Path
from tooling.lib.blender_session import Session, run, snapshot


SNAPSHOT = Path(__file__).resolve().parent / "snapshots" / "registration.json"

SCRIPT = """
import bpy
registered = scenes.registration_snapshot()
registered["scene"] = scenes.struct_properties(scenes.CONTEXT.scene.uven.bl_rna)
registered["node_add_menu"] = scenes.appended_draws(bpy.types.NODE_MT_add)
registered["object_menu"] = scenes.appended_draws(bpy.types.VIEW3D_MT_object)
registered["object_context_menu"] = scenes.appended_draws(bpy.types.VIEW3D_MT_object_context_menu)
scenes.record("registered", registered)
"""


# Property identifiers are saved in .blend files, and idnames are what keymaps, scripts and menus call. If either
# changes by accident, users lose settings or bindings, so every change has to appear in the snapshot's diff.
def test_what_the_add_on_registers_matches_the_snapshot(blender: Session, tmp_path: Path) -> None:
    registered = run(blender, SCRIPT, tmp_path).results["registered"]

    assert registered == snapshot(SNAPSHOT, registered)


def test_disabling_the_add_on_removes_its_handlers_and_scene_settings(blender: Session, tmp_path: Path) -> None:
    script = """
import os
import bpy
import addon_utils
module = scenes.module_name()
def ours(kind):
    return [handler for handler in getattr(bpy.app.handlers, kind) if handler.__module__.startswith(module)]
def state():
    return [len(ours("depsgraph_update_post")), len(ours("load_post")), hasattr(bpy.types.Scene, "uven")]
scenes.record("enabled", state())
addon_utils.disable(module, default_set=True)
scenes.record("disabled", state())
"""
    results = run(blender, script, tmp_path).results

    assert results == {"enabled": [4, 4, True], "disabled": [0, 0, False]}
