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


# Background Blender cannot draw, so these tests check the data each overlay
# draws from, and that the toggles add and remove the draw handlers.


import pytest

from pathlib import Path
from tests.native_module import NEEDS_GPU
from tests.test_blender_bake import bake_scene
from tooling.lib.blender_session import Session, run
from tests.test_blender_pack import SCENE as PACK_SCENE


# Each stacked island is labelled with its group at the centre of its UVs, and unstacked islands get no label.
def test_the_stack_overlay_labels_each_stacked_island_at_its_centre(blender: Session, tmp_path: Path) -> None:
    script = PACK_SCENE + """
uven_scenes.select_quads(grid, [0, 2])
scenes.in_edit_mode([grid], lambda: scenes.call("uv.uven_stack_islands"))
uven_scenes.select_quads(grid, [4, 5])
scenes.in_edit_mode([grid], lambda: scenes.call("uv.uven_stack_islands"))
overlay = scenes.addon("modules.ui.stack_overlay")
meshes = scenes.addon("common.meshes")
with meshes.temporary_mesh(grid, bpy.context.evaluated_depsgraph_get()) as mesh:
    read = overlay._read_mesh(mesh, grid, settings)
    labels = overlay._build_labels([read], settings)
scenes.record("corner groups", sorted(set(read[1].tolist())))
scenes.record("labels", sorted([round(u, 4), round(v, 4), group] for u, v, group in labels))
"""
    results = run(blender, "import bpy\n" + script, tmp_path).results

    assert results["corner groups"] == [1, 2]
    # Quad (column, row) spans U from column × 0.1 to column × 0.1 + 0.05, and the same in V.
    assert results["labels"] == [
        [0.025, 0.025, 1],
        [0.125, 0.125, 2],
        [0.225, 0.025, 1],
        [0.225, 0.125, 2],
    ]


def test_the_stack_overlay_skips_a_mesh_with_no_stacks(blender: Session, tmp_path: Path) -> None:
    script = PACK_SCENE + """
overlay = scenes.addon("modules.ui.stack_overlay")
meshes = scenes.addon("common.meshes")
with meshes.temporary_mesh(grid, bpy.context.evaluated_depsgraph_get()) as mesh:
    scenes.record("read", overlay._read_mesh(mesh, grid, settings))
"""
    results = run(blender, "import bpy\n" + script, tmp_path).results

    assert results == {"read": None}


# Labels of one group that fall in the same screen cell are drawn as one number at their mean position.
def test_nearby_labels_of_one_group_are_drawn_once(blender: Session, tmp_path: Path) -> None:
    script = """
from types import SimpleNamespace
overlay = scenes.addon("modules.ui.stack_overlay")
view = SimpleNamespace(view_to_region=lambda u, v, clip: (u * 100.0, v * 100.0))
region = SimpleNamespace(view2d=view)
labels = [(0.01, 0.01, 1), (0.05, 0.05, 1), (0.05, 0.05, 2), (0.5, 0.5, 1)]
scenes.record("clusters", sorted(overlay._cluster(labels, region, 10.0)))
"""
    results = run(blender, script, tmp_path).results

    assert results == {"clusters": [[3.0, 3.0, 1], [5.0, 5.0, 2], [50.0, 50.0, 1]]}


# The cage shell is the low-poly moved along its averaged normals, by the group's maximum
# offset when there is no painted map, and by a distance between its two offsets when there is.
def test_the_cage_overlay_moves_the_low_poly_along_its_averaged_normals(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
import numpy as np
scenes.call("object.uven_create_bake_set")
group = settings.groups[0]
group.cage_minimum = 0.02
group.cage_maximum = 0.1
overlay = scenes.addon("modules.ui.overlays")
positions, triangles, normals, vertex_uvs = overlay._build_geometry(settings, low)
scenes.record("counts", [len(positions), len(triangles) // 3])
scenes.record("normals", np.round(normals, 4).tolist())
scenes.record("uvs", sorted(np.round(vertex_uvs, 4).tolist()))
def rounded(values, digits=4):
    return [round(float(value), digits) for value in values]
scenes.record("unpainted", rounded(overlay._offsets(group, None, len(positions))))
weights = overlay._sample_map(settings.cage_map, vertex_uvs)
scenes.record("weights", rounded(weights, 3))
scenes.record("painted", rounded(overlay._offsets(group, weights, len(positions))))
"""
    results = run(blender, script, tmp_path).results

    assert results["counts"] == [4, 2]
    assert results["normals"] == [[0.0, 0.0, 1.0]] * 4
    assert results["uvs"] == [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    assert results["unpainted"] == [0.1] * 4
    assert results["weights"] == [0.502] * 4
    assert results["painted"] == [0.0602] * 4


# The state is built once and kept until a change the key holds, or an invalidation. Recording the
# drawing replaces `gpu` and `batch_for_shader`, so the fill batch can be built in background Blender.
def test_the_stack_overlay_keeps_its_state_until_it_is_invalidated(blender: Session, tmp_path: Path) -> None:
    script = PACK_SCENE + """
uven_scenes.select_quads(grid, [0, 2])
scenes.in_edit_mode([grid], lambda: scenes.call("uv.uven_stack_islands"))
overlay = scenes.addon("modules.ui.stack_overlay")
def resolve():
    with scenes.recorded_drawing():
        first = overlay._resolve_state()
        second = overlay._resolve_state()
        overlay.invalidate()
        third = overlay._resolve_state()
    scenes.record("kept", first is second)
    scenes.record("rebuilt", third is not first)
    scenes.record("labels", sorted([round(u, 4), round(v, 4), group] for u, v, group in third.labels))
scenes.in_edit_mode([grid], resolve)
"""
    results = run(blender, "import bpy\n" + script, tmp_path).results

    assert results == {"kept": True, "rebuilt": True, "labels": [[0.025, 0.025, 1], [0.225, 0.025, 1]]}


def test_the_stack_overlay_has_no_state_without_a_stack(blender: Session, tmp_path: Path) -> None:
    script = PACK_SCENE + """
overlay = scenes.addon("modules.ui.stack_overlay")
scenes.record("state", scenes.in_edit_mode([grid], overlay._resolve_state))
"""
    results = run(blender, script, tmp_path).results

    assert results == {"state": None}


# Each of the shell's three caches is rebuilt only by a change to its own key or to a key above it.
def test_the_cage_overlay_rebuilds_only_the_caches_a_change_reaches(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
scenes.call("object.uven_create_bake_set")
group = settings.groups[0]
overlay = scenes.addon("modules.ui.overlays")
shell = overlay._shell
def snapshot():
    batch = overlay._resolve_batch(settings, group, low)
    return {"geometry": shell.geometry, "weights": shell.weights, "batch": batch}
def changed(before, after):
    return sorted(name for name in before if before[name] is not after[name])
with scenes.recorded_drawing():
    overlay.invalidate()
    first = snapshot()
    scenes.record("weights sampled", shell.weights is not None)
    scenes.record("same", changed(first, snapshot()))
    group.cage_maximum += 0.05
    second = snapshot()
    scenes.record("distance", changed(first, second))
    shell.paint_token = b"stroke"
    third = snapshot()
    scenes.record("stroke", changed(second, third))
    overlay.invalidate()
    scenes.record("invalidated", changed(third, snapshot()))
"""
    results = run(blender, script, tmp_path).results

    assert results == {
        "weights sampled": True,
        "same": [],
        "distance": ["batch"],
        "stroke": ["batch", "weights"],
        "invalidated": ["batch", "geometry", "weights"],
    }


@pytest.mark.parametrize(
    ("settings", "flag", "module", "handle"),
    [
        ("pack", "show_stacks", "stack_overlay", "_overlay.fill_handle"),
        ("bake_set", "show_cage", "overlays", "_shell.handle"),
    ],
)
def test_each_overlay_toggle_adds_and_removes_its_draw_handler(
    blender: Session, tmp_path: Path, settings: str, flag: str, module: str, handle: str
) -> None:
    script = f"""
import bpy
settings = bpy.context.scene.uven.{settings}
overlay = scenes.addon("modules.ui.{module}")
scenes.record("off", overlay.{handle} is not None)
settings.{flag} = True
scenes.record("on", overlay.{handle} is not None)
bpy.ops.wm.read_homefile(use_factory_startup=True)
scenes.record("after loading", overlay.{handle} is not None)
bpy.context.scene.uven.{settings}.{flag} = True
bpy.context.scene.uven.{settings}.{flag} = False
scenes.record("off again", overlay.{handle} is not None)
"""
    results = run(blender, script, tmp_path).results

    assert results == {"off": False, "on": True, "after loading": False, "off again": False}


# A changed mesh already gets a new key, so the cache is cleared to free memory, not to avoid using an old structure.
@NEEDS_GPU
@pytest.mark.parametrize("change", ["transform", "load"])
def test_the_bvh_cache_is_dropped_when_the_scene_changes(blender: Session, tmp_path: Path, change: str) -> None:
    script = bake_scene(tmp_path) + f"""
native = scenes.addon("modules.native")
scenes.call("object.uven_create_bake_set")
settings.maps = {{"NORMAL"}}
scenes.call("object.uven_bake")
scenes.record("after bake", native.bvh_cache_size())
if "{change}" == "transform":
    high.location.x += 1.0
    bpy.context.view_layer.update()
else:
    bpy.ops.wm.read_homefile(use_factory_startup=True)
scenes.record("after change", native.bvh_cache_size())
"""
    results = run(blender, script, tmp_path).results

    assert results == {"after bake": 1, "after change": 0}


@NEEDS_GPU
def test_a_bake_frees_the_gpu_memory_it_kept_with_the_preference_on(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
native = scenes.addon("modules.native")
scenes.call("object.uven_create_bake_set")
settings.maps = {"NORMAL"}
scenes.call("object.uven_bake")
scenes.record("off", native.bvh_cache_size())
scenes.preferences().free_bake_memory = True
scenes.call("object.uven_bake")
scenes.record("on", native.bvh_cache_size())
"""
    results = run(blender, script, tmp_path).results

    assert results == {"off": 1, "on": 0}


@NEEDS_GPU
def test_free_gpu_memory_frees_what_a_bake_kept_and_then_has_nothing_to_free(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
native = scenes.addon("modules.native")
operator = scenes.operator_classes()["object.uven_free_gpu_memory"]
scenes.call("object.uven_create_bake_set")
settings.maps = {"NORMAL"}
scenes.call("object.uven_bake")
count, byte_count = native.bvh_cache_usage()
scenes.record("kept", [count, byte_count > 0])
scenes.record("poll before", scenes.poll_message(operator))
scenes.record("result", scenes.call("object.uven_free_gpu_memory"))
scenes.record("freed", list(native.bvh_cache_usage()))
scenes.record("poll after", scenes.poll_message(operator))
"""
    results = run(blender, script, tmp_path).results

    assert results == {
        "kept": [1, True],
        "poll before": None,
        "result": ["FINISHED"],
        "freed": [0, 0],
        "poll after": "UVen is keeping nothing on the GPU",
    }


# Loading a bake's maps back sends a shading update to every object whose material uses them, so a cache cleared on
# shading would be empty after every bake. Background Blender sends no such update, so the handler is given one.
@NEEDS_GPU
def test_the_bvh_cache_survives_a_shading_update_and_not_a_geometry_one(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
from types import SimpleNamespace
native = scenes.addon("modules.native")
bake_cache = scenes.addon("modules.lib.bake_cache")
scenes.call("object.uven_create_bake_set")
settings.maps = {"NORMAL"}
scenes.call("object.uven_bake")
def update(geometry=False, shading=False):
    change = SimpleNamespace(
        id=high, is_updated_geometry=geometry, is_updated_transform=False, is_updated_shading=shading
    )
    bake_cache._depsgraph_handler(bpy.context.scene, SimpleNamespace(updates=[change]))
update(shading=True)
scenes.record("after shading", native.bvh_cache_size())
update(geometry=True)
scenes.record("after geometry", native.bvh_cache_size())
"""
    results = run(blender, script, tmp_path).results

    assert results == {"after shading": 1, "after geometry": 0}
