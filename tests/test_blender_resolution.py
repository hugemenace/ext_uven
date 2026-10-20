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
        ("object.uven_set_resolution", "bake_set"),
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


@pytest.mark.parametrize("settings", ["pack", "bake_set"])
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


# The map baker follows the packer's size by default. If following is turned off, the
# packer's size is copied in, so the bake keeps the same size until it is changed.
def test_the_map_baker_follows_the_packer_until_told_not_to(blender: Session, tmp_path: Path) -> None:
    script = """
pack = scenes.pack_settings()
settings = scenes.bake_settings()
pack.link_resolution = False
pack.resolution_x = 2048
pack.resolution_y = 512
settings.resolution_x = 64
settings.resolution_y = 64
scenes.record("following", list(settings.resolve_resolution()))
settings.follow_pack_resolution = False
scenes.record("copied", [settings.resolution_x, settings.resolution_y, settings.link_resolution])
"""
    results = run(blender, script, tmp_path).results

    assert results == {"following": [2048, 512], "copied": [2048, 512, False]}
