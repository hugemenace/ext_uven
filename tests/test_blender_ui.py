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


import pytest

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


# Each stat shows its change since the pack before, and a change too small to show at the stat's precision is left out.
def test_the_last_pack_report_shows_each_change_since_the_pack_before(blender: Session, tmp_path: Path) -> None:
    script = """
panel = scenes.addon("modules.ui.pack_panel")
pack = uven_scenes.pack_settings()
stats = {
    "island_count": (68, 68),
    "stacked_count": (2, 0),
    "locked_count": (1, 1),
    "fill": (0.645, 0.624),
    "scale": (1.0, 1.0123),
    "duration_ms": (3000.0, 3020.0),
    "padding_px": (4, 2),
    "packs_tried": (12000, 10800),
    "time_to_best_ms": (1500.0, 2000.0),
    "density_minimum": (900.0, 900.0),
    "density_maximum": (1100.0, 1000.0),
    "density_mean": (1000.0, 1000.0),
}
for name, (last, prior) in stats.items():
    setattr(pack, f"last_{name}", last)
    setattr(pack, f"prior_{name}", prior)
scenes.record("compared", panel.pack_report_lines(pack))
pack.prior_island_count = 0
scenes.record("first", panel.pack_report_lines(pack))
"""
    results = run(blender, script, tmp_path).results

    assert results["compared"] == [
        "68 UV islands, 64.5% fill (+2.1%)",
        "Padding 4 px (+2 px), scale ×1.000 (-0.012)",
        "2 stacked (+2), 1 locked",
        "Texel density 10.00 px/cm (mean)",
        "Range 9.00 to 11.00 (+1.00) px/cm",
        "Packed in 3.0 s",
        "12,000 packs tried (+1,200)",
        "Best found at 1.5 s (-0.5 s)",
    ]
    assert results["first"] == [
        "68 UV islands, 64.5% fill",
        "Padding 4 px, scale ×1.000",
        "2 stacked, 1 locked",
        "Texel density 10.00 px/cm (mean)",
        "Range 9.00 to 11.00 px/cm",
        "Packed in 3.0 s",
        "12,000 packs tried",
        "Best found at 1.5 s",
    ]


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


# Thickness casts its rays into the Spread cone but never culls, because the far side of a solid is a backface
# from inside it. So with only Thickness selected, the Occlusion box draws Spread and not Ignore Backfaces.
@pytest.mark.parametrize(
    ("maps", "drawn"),
    [
        ({"THICKNESS"}, {"occlusion_cone", "thickness_distance"}),
        ({"AMBIENT_OCCLUSION"}, {"occlusion_cone", "occlusion_cull_backfaces", "occlusion_distance"}),
        ({"BENT_NORMAL"}, {"occlusion_cone", "occlusion_cull_backfaces", "occlusion_distance"}),
    ],
)
def test_the_occlusion_box_draws_only_the_settings_its_maps_read(
    blender: Session, tmp_path: Path, maps: set[str], drawn: set[str]
) -> None:
    script = bake_scene(tmp_path) + f"""
scenes.call("object.uven_create_bake_set")
settings.maps = {maps!r}
def props(items):
    for item in items:
        if "prop" in item:
            yield item["prop"]
        yield from props(item.get("items") or [])
recorded = scenes.record_draw(bpy.types.VIEW3D_PT_uven_bake_maps)
scenes.record("props", sorted(props(recorded["items"])))
"""
    props = set(run(blender, script, tmp_path).results["props"])
    gather = {"occlusion_cone", "occlusion_cull_backfaces", "occlusion_distance", "thickness_distance"}

    assert props & gather == drawn
