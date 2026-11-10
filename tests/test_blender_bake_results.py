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


import pytest

from pathlib import Path
from tests.test_blender_bake import bake_scene
from tooling.lib.blender_session import Session, run


# The preview only reads the maps' files, so these tests write small PNGs where a bake would, with no
# GPU. Each image is removed from the file after it is saved, as if it had been baked in another session.
WRITE_MAPS = """
import bpy
bake_maps = scenes.addon("modules.lib.bake_maps")
scenes.call("object.uven_create_bake_set")

def write_maps(identifiers):
    for identifier in identifiers:
        entry = bake_maps.BY_IDENTIFIER[identifier]
        image = bpy.data.images.new(entry.suffix, 4, 4)
        image.filepath_raw = settings.resolve_output_path(entry.suffix)
        image.file_format = "PNG"
        image.save()
        bpy.data.images.remove(image)
    settings.baked_maps = set(settings.baked_maps) | set(identifiers)
"""


def results_scene(folder: Path) -> str:
    return bake_scene(folder) + WRITE_MAPS


# Each triangle corner gets its own position and UV, so a UV seam does not blend the two
# sides. A hidden low-poly and the low-poly of an excluded group are left out of the preview.
def test_the_preview_draws_each_visible_low_poly_with_the_chosen_map(blender: Session, tmp_path: Path) -> None:
    script = results_scene(tmp_path) + """
import numpy as np
write_maps(["NORMAL", "AMBIENT_OCCLUSION"])
preview = scenes.addon("modules.ui.map_preview")
positions, uvs = preview.build_geometry(settings, low)
scenes.record("corners", [len(positions), len(uvs)])
scenes.record("uvs", sorted({tuple(np.round(uv, 4).tolist()) for uv in uvs}))
scenes.record("found", bake_maps.find_map_image(settings, bake_maps.BY_IDENTIFIER["NORMAL"]))
for identifier in ["NORMAL", "AMBIENT_OCCLUSION"]:
    bpy.data.images.load(settings.resolve_output_path(bake_maps.BY_IDENTIFIER[identifier].suffix))
scenes.record("found after loading", bake_maps.find_map_image(settings, bake_maps.BY_IDENTIFIER["NORMAL"]).name)
scenes.record("objects", [obj.name for obj in preview.preview_objects(settings)])
low.hide_set(True)
scenes.record("hidden", [obj.name for obj in preview.preview_objects(settings)])
low.hide_set(False)
settings.groups[0].enabled = False
scenes.record("excluded", [obj.name for obj in preview.preview_objects(settings)])
settings.groups[0].enabled = True
settings.preview_map = "AMBIENT_OCCLUSION"
settings.show_map_preview = True
with scenes.recorded_drawing() as calls:
    preview._draw()
scenes.record("calls", [name for name, _ in calls if not name.startswith("gpu.types.")])
"""
    results = run(blender, script, tmp_path).results

    assert results["corners"] == [6, 6]
    assert results["uvs"] == [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    assert results["found"] is None
    assert results["found after loading"] == "bake_normal.png"
    assert results["objects"] == ["panel_low"]
    assert results["hidden"] == []
    assert results["excluded"] == []
    assert results["calls"] == [
        "gpu.shader.create_from_info",
        "batch_for_shader",
        "gpu.shader.create_from_info().uniform_float",
        "gpu.texture.from_image",
        "gpu.shader.create_from_info().uniform_sampler",
        "gpu.state.depth_test_set",
        "gpu.state.face_culling_set",
        "batch_for_shader().draw",
        "gpu.state.depth_test_set",
    ]


@pytest.mark.parametrize("enabled", [True, False])
def test_the_preview_toggle_adds_and_removes_its_draw_handler(blender: Session, tmp_path: Path, enabled: bool) -> None:
    script = f"""
import bpy
preview = scenes.addon("modules.ui.map_preview")
settings = bpy.context.scene.uven.bake_set
settings.show_map_preview = True
scenes.record("on", preview._handle is not None)
settings.show_map_preview = {enabled}
scenes.record("after", preview._handle is not None)
bpy.ops.wm.read_homefile(use_factory_startup=True)
scenes.record("after loading", preview._handle is not None)
"""
    results = run(blender, script, tmp_path).results

    assert results == {"on": True, "after": enabled, "after loading": False}
