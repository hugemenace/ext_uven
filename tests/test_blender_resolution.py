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
from tooling.lib.blender_session import Session, run


# Each preset sets a square size, so it links the two axes again.
@pytest.mark.parametrize(
    ("idname", "settings"),
    [
        ("uv.uven_set_resolution", "pack"),
        ("object.uven_set_resolution", "bake_set"),
        ("node.uven_set_resolution", "shader_bake"),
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
settings = uven_scenes.pack_settings()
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


@pytest.mark.parametrize("settings", ["pack", "bake_set", "shader_bake"])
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
pack = uven_scenes.pack_settings()
settings = uven_scenes.bake_settings()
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


# The shader bake follows the map baker, which may itself follow the packer. If the
# shader bake stops following, it copies whichever size the map baker is using.
def test_the_shader_bake_follows_the_map_baker(blender: Session, tmp_path: Path) -> None:
    script = """
import bpy
pack = uven_scenes.pack_settings()
baker = uven_scenes.bake_settings()
shader = bpy.context.scene.uven.shader_bake
pack.link_resolution = False
pack.resolution_x = 2048
pack.resolution_y = 512
scenes.record("through the baker", list(shader.resolve_resolution()))
baker.follow_pack_resolution = False
baker.link_resolution = False
baker.resolution_x = 256
baker.resolution_y = 128
scenes.record("the baker's own", list(shader.resolve_resolution()))
shader.follow_baker_resolution = False
scenes.record("copied", [shader.resolution_x, shader.resolution_y, shader.link_resolution])
"""
    results = run(blender, script, tmp_path).results

    assert results == {"through the baker": [2048, 512], "the baker's own": [256, 128], "copied": [256, 128, False]}
