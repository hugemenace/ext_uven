# ██╗   ██╗██╗   ██╗███████╗███╗   ██╗
# ██║   ██║██║   ██║██╔════╝████╗  ██║
# ██║   ██║██║   ██║█████╗  ██╔██╗ ██║
# ██║   ██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
# ╚██████╔╝ ╚████╔╝ ███████╗██║ ╚████║
#  ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═══╝
# UVen: GPU UV packing and hardware ray-traced texture baking
# Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
# ~~~


import pytest

from pathlib import Path
from tests.blender_session import NEEDS_BLENDER, Session, run


pytestmark = NEEDS_BLENDER


# Each preset sets a square size, so it links the two axes again.
@pytest.mark.parametrize(
    ("idname", "settings"),
    [
        ("uv.uven_set_resolution", "pack"),
    ],
)
def test_a_resolution_preset_sets_a_linked_square(blender: Session, tmp_path: Path, idname: str, settings: str) -> None:
    script = f"""
import bpy
settings = bpy.context.scene.uven.{settings}
settings.link_resolution = False
settings.resolution_x = 300
settings.resolution_y = 100
scenes.record("result", scenes.call("{idname}", value=512))
scenes.record("state", [settings.resolution_x, settings.resolution_y, settings.link_resolution])
"""
    results = run(blender, script, tmp_path).results

    assert results == {"result": ["FINISHED"], "state": [512, 512, True]}


def test_swap_resolution_swaps_the_axes_only_when_they_differ(blender: Session, tmp_path: Path) -> None:
    script = """
settings = scenes.pack_settings()
settings.link_resolution = False
settings.resolution_x = 1024
settings.resolution_y = 1024
scenes.record("square", scenes.polls("uv.uven_swap_resolution"))
settings.resolution_y = 256
scenes.record("oblong", scenes.polls("uv.uven_swap_resolution"))
scenes.record("result", scenes.call("uv.uven_swap_resolution"))
scenes.record("state", [settings.resolution_x, settings.resolution_y])
"""
    results = run(blender, script, tmp_path).results

    assert results == {"square": False, "oblong": True, "result": ["FINISHED"], "state": [256, 1024]}


@pytest.mark.parametrize("settings", ["pack"])
def test_linked_axes_follow_the_width(blender: Session, tmp_path: Path, settings: str) -> None:
    script = f"""
import bpy
settings = bpy.context.scene.uven.{settings}
settings.link_resolution = True
settings.resolution_x = 640
scenes.record("linked", [settings.resolution_x, settings.resolution_y])
settings.link_resolution = False
settings.resolution_x = 320
scenes.record("unlinked", [settings.resolution_x, settings.resolution_y])
"""
    results = run(blender, script, tmp_path).results

    assert results == {"linked": [640, 640], "unlinked": [320, 640]}
