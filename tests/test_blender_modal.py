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


# The long operators run modally when started from the interface. Background Blender has no window,
# so these tests call `invoke` and `modal` with recorded events and a replacement window manager.


from pathlib import Path
from tests.test_blender_bake import bake_scene
from tests.test_blender_shader import shader_scene
from tooling.lib.blender_session import Session, run
from tests.test_blender_pack import SCENE as PACK_SCENE
from tests.native_module import NEEDS_GPU, NEEDS_GPU_COMPUTE


# The window manager calls of a modal operator that started its timer, then removed it. The
# progress is drawn in the status bar, which belongs to the workspace and not the window manager.
MODAL_CALLS = [
    "event_timer_add",
    "modal_handler_add",
    "event_timer_remove",
]


@NEEDS_GPU_COMPUTE
def test_a_modal_pack_writes_its_best_layout_and_cleans_up(blender: Session, tmp_path: Path) -> None:
    script = PACK_SCENE + """
uven_scenes.select_quads(grid, range(9))
before = uven_scenes.read_uvs(grid)
cls = scenes.addon("modules.pack.pack_islands").UV_OT_uven_pack_islands
outcome = scenes.in_edit_mode([grid], lambda: scenes.drive_modal(cls))
scenes.record("outcome", outcome)
scenes.record("changed", uven_scenes.read_uvs(grid) != before)
"""
    results = run(blender, script, tmp_path).results

    assert results["outcome"]["result"] == ["FINISHED"]
    assert results["outcome"]["calls"] == MODAL_CALLS
    assert results["outcome"]["reports"][-1][1].startswith("Packed 9 UV islands")
    assert results["changed"] is True


# Esc stops the search and keeps the best layout it found, so a pack stopped after its first layout still finishes.
@NEEDS_GPU_COMPUTE
def test_esc_stops_a_modal_pack_and_keeps_the_best_layout(blender: Session, tmp_path: Path) -> None:
    script = PACK_SCENE + """
settings.search_seconds = 600.0
settings.stall_seconds = 600.0
uven_scenes.select_quads(grid, range(9))
cls = scenes.addon("modules.pack.pack_islands").UV_OT_uven_pack_islands
def has_a_layout(operator):
    return operator._best is not None
outcome = scenes.in_edit_mode([grid], lambda: scenes.drive_modal(cls, escape_when=has_a_layout))
scenes.record("outcome", outcome)
scenes.record("islands", settings.last_island_count)
"""
    results = run(blender, script, tmp_path).results

    assert results["outcome"]["result"] == ["FINISHED"], results["outcome"]["reports"]
    assert results["islands"] == 9


@NEEDS_GPU_COMPUTE
def test_a_modal_solve_stores_its_sizes(blender: Session, tmp_path: Path) -> None:
    script = PACK_SCENE + """
settings.texel_density_mode = "SET"
settings.density_px_per_meter = 48.0
settings.padding_mode = "MANUAL"
settings.solve_minimum_size = 64
settings.solve_maximum_size = 1024
uven_scenes.select_quads(grid, range(9))
cls = scenes.addon("modules.pack.solve_texture_size").UV_OT_uven_solve_texture_size
outcome = scenes.in_edit_mode([grid], lambda: scenes.drive_modal(cls))
scenes.record("outcome", outcome)
scenes.record("winner", settings.solve_winner)
"""
    results = run(blender, script, tmp_path).results

    assert results["outcome"]["result"] == ["FINISHED"]
    assert results["outcome"]["calls"] == MODAL_CALLS
    assert results["winner"] >= 0


@NEEDS_GPU
def test_a_modal_bake_writes_its_maps(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
scenes.call("object.uven_create_bake_set")
settings.maps = {"NORMAL", "OBJECT_ID"}
cls = scenes.addon("modules.bake.bake").OBJECT_OT_uven_bake
scenes.record("outcome", scenes.drive_modal(cls))
scenes.record("maps", settings.last_maps)
"""
    results = run(blender, script, tmp_path).results

    assert results["outcome"]["result"] == ["FINISHED"]
    assert results["outcome"]["calls"] == MODAL_CALLS
    assert results["maps"] == 2


@NEEDS_GPU
def test_esc_cancels_a_modal_bake(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
settings.follow_pack_resolution = False
settings.resolution_x = 4096
settings.resolution_y = 4096
scenes.call("object.uven_create_bake_set")
settings.maps = {"AMBIENT_OCCLUSION"}
cls = scenes.addon("modules.bake.bake").OBJECT_OT_uven_bake
scenes.record("outcome", scenes.drive_modal(cls, escape_when=lambda operator: True))
"""
    results = run(blender, script, tmp_path).results

    assert results["outcome"]["result"] == ["CANCELLED"]
    assert results["outcome"]["reports"] == [[["ERROR"], "Bake cancelled"]]


# The shader bake shades one socket per timer event, so Esc is read between sockets.
def test_a_modal_shader_bake_writes_its_outputs_and_esc_cancels_it(blender: Session, tmp_path: Path) -> None:
    script = shader_scene(tmp_path) + """
scenes.call("node.uven_add_output", preset="albedo")
cls = scenes.addon("modules.bake.bake_shader").OBJECT_OT_uven_bake_shader
scenes.record("finished", scenes.drive_modal(cls))
scenes.record("cancelled", scenes.drive_modal(cls, escape_when=lambda operator: True))
"""
    results = run(blender, script, tmp_path).results

    assert results["finished"]["result"] == ["FINISHED"]
    assert results["finished"]["reports"][-1][1].startswith("Baked 1 texture at 16 × 16")
    assert results["cancelled"]["result"] == ["CANCELLED"]
    assert results["cancelled"]["reports"][-1] == [["WARNING"], "Bake cancelled after 0 of 1 sockets"]


# A stand-in job reports each stage, so the status bar's text is checked without a GPU.
# Each stage has its own bar, and the group is only named if the set has more than one.
def test_the_bake_status_names_each_stage(blender: Session, tmp_path: Path) -> None:
    script = """
import bpy
native = scenes.addon("modules.native")
bake_maps = scenes.addon("modules.lib.bake_maps")
operator = scenes.plain_instance(scenes.addon("modules.bake.bake").OBJECT_OT_uven_bake)
operator._maps = bake_maps.maps_in_order({"NORMAL", "AMBIENT_OCCLUSION"})

class Job:
    reported = (0, 0, 0, 0)

    def stage(self):
        return self.reported[:2]

    def progress(self):
        return self.reported[2:]

operator._job = Job()
seen = []

def report(stage, step, done, total):
    operator._job.reported = (stage, step, done, total)
    operator._report_progress(bpy.context)
    seen.append([operator._progress_status.text, operator._progress_status.fraction])

operator._group_names = ["lid", "panel"]
report(native.BAKE_STAGE_PREPARING, 0, 0, 0)
report(native.BAKE_STAGE_TRACING, 1, 30, 40)
report(native.BAKE_STAGE_CURVATURE, 0, 40, 40)
report(native.BAKE_STAGE_WRITING, 1, 40, 40)
operator._group_names = ["panel"]
report(native.BAKE_STAGE_TRACING, 0, 3, 40)
operator.end_progress(bpy.context)
scenes.record("seen", seen)
"""
    results = run(blender, script, tmp_path).results

    assert results["seen"] == [
        ["Preparing the bake", None],
        ["Baking panel · group 2 of 2 · tile 30 of 40", 0.75],
        ["Measuring curvature", 1.0],
        ["Baking maps · map 2 of 2", 0.5],
        ["Baking · tile 03 of 40", 0.075],
    ]
