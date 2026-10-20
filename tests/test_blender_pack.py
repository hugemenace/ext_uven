# ██╗   ██╗██╗   ██╗███████╗███╗   ██╗
# ██║   ██║██║   ██║██╔════╝████╗  ██║
# ██║   ██║██║   ██║█████╗  ██╔██╗ ██║
# ██║   ██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
# ╚██████╔╝ ╚████╔╝ ███████╗██║ ╚████║
#  ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═══╝
# UVen: GPU UV packing and hardware ray-traced texture baking
# Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
# ~~~


from pathlib import Path
from tests.native_module import NEEDS_GPU_COMPUTE
from tests.blender_session import NEEDS_BLENDER, Session, run


pytestmark = NEEDS_BLENDER

SCENE = """
scenes.clear_scene()
grid = scenes.quad_grid("Grid", 3, 3, 0.05)
settings = scenes.pack_settings()
settings.resolution_x = 512
settings.resolution_y = 512
# The operator has no round limit, so with both clocks at zero only Esc would stop the search. The clocks are long
# enough for a debug build of the native module to place every island.
settings.search_seconds = 5.0
settings.stall_seconds = 1.0
"""


def test_the_pack_operators_need_edit_mode(blender: Session, tmp_path: Path) -> None:
    script = SCENE + """
for idname in ("uv.uven_pack_islands", "uv.uven_stack_islands", "uv.uven_unstack_islands"):
    scenes.make_active([grid])
    scenes.record(f"object {idname}", scenes.polls(idname))
    scenes.record(f"edit {idname}", scenes.in_edit_mode([grid], lambda: scenes.polls(idname)))
"""
    results = run(blender, script, tmp_path).results

    for idname in ("pack_islands", "stack_islands", "unstack_islands"):
        assert results[f"object uv.uven_{idname}"] is False
        assert results[f"edit uv.uven_{idname}"] is True


def test_pack_islands_moves_every_selected_island_into_the_tile(blender: Session, tmp_path: Path) -> None:
    script = SCENE + """
before = scenes.read_uvs(grid)
scenes.select_quads(grid, range(9))
scenes.record("result", scenes.in_edit_mode([grid], lambda: scenes.call("uv.uven_pack_islands")))
after = scenes.read_uvs(grid)
scenes.record("changed", before != after)
scenes.record("range", [min(after), max(after)])
scenes.record("islands", settings.last_island_count)
scenes.record("fill", settings.last_fill)
scenes.record("mode", grid.mode)
"""
    outcome = run(blender, script, tmp_path)
    results = outcome.results

    assert results["result"] == ["FINISHED"]
    assert results["changed"] is True
    assert 0.0 <= results["range"][0] and results["range"][1] <= 1.0
    assert results["islands"] == 9
    assert 0.0 < results["fill"] <= 1.0
    assert results["mode"] == "OBJECT"
    assert "Packed 9 UV islands" in outcome.output


@NEEDS_GPU_COMPUTE
def test_pack_islands_leaves_unselected_faces_where_they_were(blender: Session, tmp_path: Path) -> None:
    script = SCENE + """
before = scenes.read_uvs(grid)
scenes.select_quads(grid, [0, 1])
scenes.in_edit_mode([grid], lambda: scenes.call("uv.uven_pack_islands"))
after = scenes.read_uvs(grid)
corners = 2 * scenes.CORNERS_PER_QUAD * 2
scenes.record("selected changed", before[:corners] != after[:corners])
scenes.record("others kept", before[corners:] == after[corners:])
scenes.record("islands", settings.last_island_count)
"""
    results = run(blender, script, tmp_path).results

    assert results == {"selected changed": True, "others kept": True, "islands": 2}


@NEEDS_GPU_COMPUTE
def test_pack_islands_keeps_pinned_islands_when_locking_pins(blender: Session, tmp_path: Path) -> None:
    script = SCENE + """
settings.lock_mode = "PINNED"
scenes.pin_quads(grid, [4])
before = scenes.read_uvs(grid)
scenes.select_quads(grid, range(9))
scenes.in_edit_mode([grid], lambda: scenes.call("uv.uven_pack_islands"))
after = scenes.read_uvs(grid)
pinned = slice(4 * scenes.CORNERS_PER_QUAD * 2, 5 * scenes.CORNERS_PER_QUAD * 2)
scenes.record("pinned kept", before[pinned] == after[pinned])
scenes.record("locked", settings.last_locked_count)
"""
    results = run(blender, script, tmp_path).results

    assert results == {"pinned kept": True, "locked": 1}


def test_stack_islands_marks_the_selected_islands_with_one_group(blender: Session, tmp_path: Path) -> None:
    script = SCENE + """
scenes.select_quads(grid, [0, 2])
scenes.record("result", scenes.in_edit_mode([grid], lambda: scenes.call("uv.uven_stack_islands")))
scenes.record("groups", scenes.read_face_attribute(grid, "uven_stack"))
scenes.select_quads(grid, [3, 4])
scenes.in_edit_mode([grid], lambda: scenes.call("uv.uven_stack_islands"))
scenes.record("second", scenes.read_face_attribute(grid, "uven_stack"))
"""
    outcome = run(blender, script, tmp_path)
    results = outcome.results

    assert results["result"] == ["FINISHED"]
    assert results["groups"] == [1, 0, 1, 0, 0, 0, 0, 0, 0]
    assert results["second"] == [1, 0, 1, 2, 2, 0, 0, 0, 0]
    assert "Stacked 2 UV islands in stack group 1" in outcome.output


def test_stack_islands_needs_two_whole_islands(blender: Session, tmp_path: Path) -> None:
    script = SCENE + """
scenes.select_quads(grid, [0])
scenes.record("result", scenes.in_edit_mode([grid], lambda: scenes.call("uv.uven_stack_islands")))
scenes.record("groups", scenes.read_face_attribute(grid, "uven_stack"))
"""
    outcome = run(blender, script, tmp_path)

    assert outcome.results == {"result": ["ERROR_REPORTED"], "groups": None}
    assert outcome.errors == ["Error: Select at least two whole UV islands"]


# If unstacking leaves a group with one island, that group is cleared too, since a stack needs two islands.
def test_unstack_islands_clears_the_selection_and_any_group_left_with_one(blender: Session, tmp_path: Path) -> None:
    script = SCENE + """
scenes.select_quads(grid, [0, 1, 2])
scenes.in_edit_mode([grid], lambda: scenes.call("uv.uven_stack_islands"))
scenes.select_quads(grid, [3, 4])
scenes.in_edit_mode([grid], lambda: scenes.call("uv.uven_stack_islands"))
scenes.select_quads(grid, [0, 3])
scenes.record("result", scenes.in_edit_mode([grid], lambda: scenes.call("uv.uven_unstack_islands")))
scenes.record("groups", scenes.read_face_attribute(grid, "uven_stack"))
"""
    outcome = run(blender, script, tmp_path)

    assert outcome.results["result"] == ["FINISHED"]
    assert outcome.results["groups"] == [0, 1, 1, 0, 0, 0, 0, 0, 0]
    assert "Unstacked 2 UV islands, cleared stack group 2 with one island left" in outcome.output


def test_unstack_all_groups_removes_the_attribute(blender: Session, tmp_path: Path) -> None:
    script = SCENE + """
scenes.select_quads(grid, [0, 1])
scenes.in_edit_mode([grid], lambda: scenes.call("uv.uven_stack_islands"))
scenes.select_quads(grid, [])
scenes.record("result", scenes.in_edit_mode([grid], lambda: scenes.call("uv.uven_unstack_islands", all_groups=True)))
scenes.record("groups", scenes.read_face_attribute(grid, "uven_stack"))
scenes.record("again", scenes.in_edit_mode([grid], lambda: scenes.call("uv.uven_unstack_islands", all_groups=True)))
"""
    outcome = run(blender, script, tmp_path)

    assert outcome.results == {"result": ["FINISHED"], "groups": None, "again": ["ERROR_REPORTED"]}
    assert "Reset 1 stack (2 UV islands)" in outcome.output
    assert outcome.errors == ["Error: No UV islands are stacked"]


def test_reset_pack_settings_keeps_only_the_uv_map(blender: Session, tmp_path: Path) -> None:
    script = SCENE + """
settings.uv_map = "UVMap"
settings.padding_px = 3
settings.stack_enabled = True
scenes.record("result", scenes.call("uv.uven_reset_pack_settings"))
scenes.record("uv map", settings.uv_map)
scenes.record("padding set", settings.is_property_set("padding_px"))
scenes.record("stack set", settings.is_property_set("stack_enabled"))
"""
    results = run(blender, script, tmp_path).results

    assert results == {"result": ["FINISHED"], "uv map": "UVMap", "padding set": False, "stack set": False}


def test_set_density_writes_the_target_in_the_display_unit(blender: Session, tmp_path: Path) -> None:
    script = SCENE + """
scenes.record("result", scenes.call("uv.uven_set_density", value=10.24))
scenes.record("display", round(settings.density_target, 4))
scenes.record("stored", round(settings.density_px_per_meter, 2))
"""
    results = run(blender, script, tmp_path).results

    assert results["result"] == ["FINISHED"]
    assert results["display"] == 10.24
    assert results["stored"] == 1024.0


# If the search places nothing, the error names the cause, so
# the user is not told to change a setting that would not help.
def test_a_failed_pack_names_its_cause(blender: Session, tmp_path: Path) -> None:
    script = SCENE + """
from types import SimpleNamespace
cls = scenes.addon("modules.pack.pack_islands").UV_OT_uven_pack_islands
def failure(error, island=None, detail=None):
    result = SimpleNamespace(error=error, error_island=island, error_detail=detail)
    return cls._failure(None, result, settings)
messages = {
    "too large": failure("too_large", island=3),
    "too large unnamed": failure("too_large"),
    "out of time": failure("out_of_time"),
    "device": failure("device", detail="The card was lost"),
    "device unnamed": failure("device"),
    "does not fit": failure("does_not_fit"),
    "no islands": failure("no_islands"),
    "unknown": failure("something_new"),
}
settings.search_seconds = 0.0
settings.stall_seconds = 0.0
messages["stopped"] = failure("out_of_time")
scenes.record("messages", messages)
"""
    results = run(blender, script, tmp_path).results

    assert results["messages"] == {
        "too large": "UV island 3 is larger than the texture at its current scale",
        "too large unnamed": "A UV island is larger than the texture at its current scale",
        "out of time": "The UV islands did not fit within Search Time or Stall Time",
        "device": "The card was lost",
        "device unnamed": "The GPU could not run the packer",
        "does not fit": "The UV islands do not fit at the current settings",
        "no islands": "No unlocked UV islands are selected",
        "unknown": "something_new",
        "stopped": "Stopped before the UV islands fit",
    }


# The progress bar shows how close the search is to stopping, by whichever
# clock stops it first. Stall Time counts from the last improvement.
def test_the_pack_progress_follows_the_clock_that_stops_it_first(blender: Session, tmp_path: Path) -> None:
    script = SCENE + """
cls = scenes.addon("modules.pack.pack_islands").UV_OT_uven_pack_islands
settings.search_seconds = 10.0
settings.stall_seconds = 2.0
scenes.record("search", cls._progress_fraction(None, settings, 5000, 4000))
scenes.record("stall", cls._progress_fraction(None, settings, 5000, 3500))
scenes.record("capped", cls._progress_fraction(None, settings, 20000, 0))
settings.search_seconds = 0.0
settings.stall_seconds = 0.0
scenes.record("no clock", cls._progress_fraction(None, settings, 5000, 0))
"""
    results = run(blender, script, tmp_path).results

    assert results == {"search": 0.5, "stall": 0.75, "capped": 1.0, "no clock": None}
