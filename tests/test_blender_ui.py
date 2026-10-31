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


from pathlib import Path
from tests.test_blender_bake import bake_scene
from tooling.lib.blender_session import Session, run
from tests.test_blender_pack import SCENE as PACK_SCENE


# Background Blender cannot draw, so these tests draw every panel, menu and preference tab into a recorder that
# checks each property, operator, menu and list the draw names against what is registered. The menus and the
# entry UVen adds to the Add menu belong to the Shader Editor, so they are drawn as if in the Shader Editor.
DRAW_EVERYTHING = """
import bpy
def draw_everything():
    return scenes.draw_everything("NODE_EDITOR", [bpy.types.NODE_MT_add])
"""


def test_every_panel_draws_in_a_new_scene(blender: Session, tmp_path: Path) -> None:
    script = DRAW_EVERYTHING + 'scenes.record("ui", draw_everything())\n'
    results = run(blender, script, tmp_path).results["ui"]

    assert results["problems"] == []
    assert {name: state for name, state in results["drawn"].items() if state not in ("drawn", "hidden")} == {}


# With a mesh in Edit Mode, a bake set, results from each tool and every output
# preset, each panel draws the parts that only appear once there is something to show.
def test_every_panel_draws_with_results_to_show(blender: Session, tmp_path: Path) -> None:
    script = DRAW_EVERYTHING + bake_scene(tmp_path) + PACK_SCENE.replace("scenes.clear_scene()\n", "") + """
pack = uven_scenes.pack_settings()
pack.last_island_count = 9
pack.last_fill = 0.8
pack.last_stacked_count = 2
pack.last_locked_count = 1
pack.stack_enabled = True
pack.texel_density_mode = "SET"
row = pack.solve_candidates.add()
row.resolution_x = 512
row.resolution_y = 512
row.status = "fits"
pack.solve_winner = 0
scenes.make_active([low, high])
scenes.call("object.uven_create_bake_set")
settings.last_maps = 4
settings.last_valid_texels = 100
settings.last_misses = 3
settings.baked_maps = {"NORMAL", "MATERIAL_ID"}
settings.maps = {entry.identifier for entry in scenes.addon("modules.lib.bake_maps").MAPS}
shader = bpy.context.scene.uven.shader_bake
shader.target_object = low
for preset in ("albedo", "normal", "mixmap", "EMPTY"):
    scenes.call("node.uven_add_output", preset=preset)
shader.last_outputs = 3
scenes.record("ui", scenes.in_edit_mode([grid], draw_everything))
"""
    results = run(blender, script, tmp_path).results["ui"]

    assert results["problems"] == []
    assert {name: state for name, state in results["drawn"].items() if state != "drawn"} == {}


def test_the_recorder_reports_names_that_are_not_registered(blender: Session, tmp_path: Path) -> None:
    script = """
problems = []
layout = scenes.LayoutRecorder(None, problems, "check")
settings = uven_scenes.pack_settings()
layout.prop(settings, "resolution_x")
layout.prop(settings, "not_a_setting")
layout.operator("uv.uven_pack_islands")
layout.operator("uv.uven_not_an_operator")
layout.operator("uv.uven_set_resolution").value = 512
layout.operator("uv.uven_set_resolution").not_a_property = 1
layout.menu("NOT_MT_a_menu")
layout.row().column().prop(None, "anything")
scenes.record("problems", problems)
"""
    results = run(blender, script, tmp_path).results

    assert results["problems"] == [
        "check: UvenPackSettings has no property not_a_setting",
        "check: no operator uv.uven_not_an_operator",
        "check: the operator has no property not_a_property",
        "check: no menu NOT_MT_a_menu",
        "check: anything is drawn from None",
    ]
