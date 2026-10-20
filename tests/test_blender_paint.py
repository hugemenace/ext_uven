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
from tests.test_blender_bake import bake_scene
from tests.blender_session import NEEDS_BLENDER, Session, run


pytestmark = NEEDS_BLENDER


def test_a_new_cage_map_is_mid_grey_and_a_new_skew_map_is_white(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
settings.paint_map_resolution_x = 32
settings.paint_map_resolution_y = 16
paint_maps = scenes.addon("modules.lib.paint_maps")
images = scenes.addon("common.images")
for kind in (paint_maps.CAGE, paint_maps.SKEW):
    image = paint_maps.ensure_map(settings, kind)
    values = images.read_data_values(image)
    extremes = [round(float(values.min()), 3), round(float(values.max()), 3)]
    scenes.record(kind, [image.name, list(images.image_size(image)), *extremes])
    scenes.record(kind + " again", paint_maps.ensure_map(settings, kind).name)
"""
    results = run(blender, script, tmp_path).results

    assert results["CAGE"] == ["bake_cage", [32, 16], 0.502, 0.502]
    assert results["SKEW"] == ["bake_skew", [32, 16], 1.0, 1.0]
    assert results["CAGE again"] == "bake_cage"
    assert results["SKEW again"] == "bake_skew"


@pytest.mark.parametrize(("idname", "kind"), [("object.uven_paint_cage", "cage"), ("object.uven_paint_skew", "skew")])
def test_painting_needs_a_group_with_a_low_poly(blender: Session, tmp_path: Path, idname: str, kind: str) -> None:
    script = bake_scene(tmp_path) + f"""
scenes.record("no set", scenes.polls("{idname}"))
scenes.call("object.uven_create_bake_set")
scenes.record("set", scenes.polls("{idname}"))
"""
    results = run(blender, script, tmp_path).results

    assert results == {"no set": False, "set": True}


# Background Blender has no window, so the operator's `execute` is called with the
# factory Layout screen in the context, which is what a 3D View would give it.
@pytest.mark.parametrize(
    ("operator", "kind", "message"),
    [
        ("OBJECT_OT_uven_paint_cage", "cage", "Black moves the cage in, white moves it out"),
        ("OBJECT_OT_uven_paint_skew", "skew", "Black adds skew correction"),
    ],
)
def test_painting_starts_texture_paint_on_the_active_low_poly(
    blender: Session, tmp_path: Path, operator: str, kind: str, message: str
) -> None:
    module = "paint_cage" if kind == "cage" else "paint_skew"
    script = bake_scene(tmp_path) + f"""
from types import SimpleNamespace
scenes.call("object.uven_create_bake_set")
reports = []
stand_in = SimpleNamespace(report=lambda kinds, text: reports.append(text))
cls = getattr(scenes.addon("modules.bake.{module}"), "{operator}")
with bpy.context.temp_override(screen=bpy.data.screens["Layout"]):
    scenes.record("result", sorted(cls.execute(stand_in, bpy.context)))
    scenes.record("mode", bpy.context.object.mode)
paint = bpy.context.scene.tool_settings.image_paint
scenes.record("canvas", paint.canvas.name)
scenes.record("active", bpy.context.view_layer.objects.active.name)
scenes.record("stamped", "uven_uv_state" in paint.canvas)
scenes.record("reports", reports)
"""
    results = run(blender, script, tmp_path).results

    assert results["result"] == ["FINISHED"]
    assert results["mode"] == "TEXTURE_PAINT"
    assert results["canvas"] == f"bake_{kind}"
    assert results["active"] == "panel_low"
    assert results["stamped"] is True
    assert results["reports"] == [f"Painting bake_{kind}. {message}"]


# A painted map records the UV layout it was painted on. If the layout changes, the map no longer lines up.
def test_a_map_painted_on_another_uv_layout_is_detected(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
import numpy as np
paint_maps = scenes.addon("modules.lib.paint_maps")
image = paint_maps.ensure_map(settings, paint_maps.CAGE)
uvs = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0], dtype=np.float32)
scenes.record("unstamped", paint_maps.uv_state_differs(image, uvs))
paint_maps.stamp_uv_state(image, uvs)
scenes.record("same", paint_maps.uv_state_differs(image, uvs))
scenes.record("moved", paint_maps.uv_state_differs(image, uvs * 0.5))
scenes.record("no image", paint_maps.uv_state_differs(None, uvs))
"""
    results = run(blender, script, tmp_path).results

    assert results == {"unstamped": False, "same": False, "moved": True, "no image": False}
