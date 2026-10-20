# ██╗   ██╗██╗   ██╗███████╗███╗   ██╗
# ██║   ██║██║   ██║██╔════╝████╗  ██║
# ██║   ██║██║   ██║█████╗  ██╔██╗ ██║
# ██║   ██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
# ╚██████╔╝ ╚████╔╝ ███████╗██║ ╚████║
#  ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═══╝
# UVen: GPU UV packing and hardware ray-traced texture baking
# Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
# ~~~


# Background Blender cannot draw, so these tests check the data each overlay
# draws from, and that the toggles add and remove the draw handlers.


import pytest

from pathlib import Path
from tests.test_blender_pack import SCENE as PACK_SCENE
from tests.blender_session import NEEDS_BLENDER, Session, run


pytestmark = NEEDS_BLENDER


# Each stacked island is labelled with its group at the centre of its UVs, and unstacked islands get no label.
def test_the_stack_overlay_labels_each_stacked_island_at_its_centre(blender: Session, tmp_path: Path) -> None:
    script = PACK_SCENE + """
scenes.select_quads(grid, [0, 2])
scenes.in_edit_mode([grid], lambda: scenes.call("uv.uven_stack_islands"))
scenes.select_quads(grid, [4, 5])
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


@pytest.mark.parametrize(
    ("settings", "flag", "module", "handle"),
    [
        ("pack", "show_stacks", "stack_overlay", "_fill_handle"),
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
