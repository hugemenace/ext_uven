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


# Create Material and the preview only read the maps' files, so these tests write small PNGs where a bake would,
# with no GPU. Each image is removed from the file after it is saved, as if it had been baked in another session.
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

def links(material):
    return sorted(
        f"{link.from_node.label or link.from_node.bl_idname}.{link.from_socket.name} -> "
        f"{link.to_node.label or link.to_node.bl_idname}.{link.to_socket.name}"
        for link in material.node_tree.links
    )
"""


def results_scene(folder: Path) -> str:
    return bake_scene(folder) + WRITE_MAPS


# A DirectX map has its green channel inverted back to OpenGL, the ambient occlusion darkens a grey base, the
# height map drives displacement at twice the extent, and a map with no input in the shader is added unlinked.
def test_create_material_links_each_baked_map_and_assigns_it(blender: Session, tmp_path: Path) -> None:
    script = results_scene(tmp_path) + """
settings.normal_preset = "DIRECT_X"
settings.last_height_extent = 0.1
write_maps(["NORMAL", "AMBIENT_OCCLUSION", "HEIGHT", "CURVATURE"])
scenes.record("result", scenes.call("object.uven_create_bake_material"))
material = low.active_material
nodes = material.node_tree.nodes
scenes.record("material", material.name)
scenes.record("high", len(high.data.materials))
scenes.record("links", links(material))
images = sorted((node.label, node.image.colorspace_settings.name) for node in nodes if node.type == "TEX_IMAGE")
scenes.record("images", images)
displacement = next(node for node in nodes if node.type == "DISPLACEMENT")
inputs = displacement.inputs
scenes.record("displacement", [inputs["Midlevel"].default_value, round(inputs["Scale"].default_value, 4)])
mix = next(node for node in nodes if node.type == "MIX")
grey = next(socket for socket in mix.inputs if socket.name == "A" and socket.type == "RGBA")
scenes.record("mix", [mix.blend_type, list(grey.default_value)])
normal_map = next(node for node in nodes if node.type == "NORMAL_MAP")
# Blender 4.5 and 5.0 have no `base`, and always use the original surface.
scenes.record("normal map", [normal_map.space, normal_map.uv_map, getattr(normal_map, "base", "ORIGINAL")])
"""
    outcome = run(blender, script, tmp_path)
    results = outcome.results

    assert results["result"] == ["FINISHED"]
    assert results["material"] == "bake_material"
    assert results["high"] == 2
    assert results["links"] == sorted(
        [
            "Ambient Occlusion.Color -> Ambient Occlusion.B",
            "Ambient Occlusion.Result -> ShaderNodeBsdfPrincipled.Base Color",
            "Height.Color -> ShaderNodeDisplacement.Height",
            "Normal.Color -> ShaderNodeSeparateColor.Color",
            "ShaderNodeBsdfPrincipled.BSDF -> ShaderNodeOutputMaterial.Surface",
            "ShaderNodeCombineColor.Color -> ShaderNodeNormalMap.Color",
            "ShaderNodeDisplacement.Displacement -> ShaderNodeOutputMaterial.Displacement",
            "ShaderNodeMath.Value -> ShaderNodeCombineColor.Green",
            "ShaderNodeNormalMap.Normal -> ShaderNodeBsdfPrincipled.Normal",
            "ShaderNodeSeparateColor.Blue -> ShaderNodeCombineColor.Blue",
            "ShaderNodeSeparateColor.Green -> ShaderNodeMath.Value",
            "ShaderNodeSeparateColor.Red -> ShaderNodeCombineColor.Red",
        ]
    )
    assert results["images"] == [
        ["Ambient Occlusion", "Non-Color"],
        ["Curvature", "Non-Color"],
        ["Height", "Non-Color"],
        ["Normal", "Non-Color"],
    ]
    assert results["displacement"] == [0.5, 0.2]
    assert results["mix"] == ["MULTIPLY", [0.5, 0.5, 0.5, 1.0]]
    assert results["normal map"] == ["TANGENT", "", "ORIGINAL"]
    assert "Created bake_material with 4 maps on 1 low-poly" in outcome.output


# With no tangent space map, the object space map is used in the space it was baked
# in. If the bake set names a UV map, every image reads it through one UV Map node.
def test_create_material_uses_the_object_space_map_and_the_bake_sets_uv_map(blender: Session, tmp_path: Path) -> None:
    script = results_scene(tmp_path) + """
settings.normal_space = "OBJECT"
settings.uv_map = "UVMap"
write_maps(["NORMAL_OBJECT", "WIREFRAME"])
scenes.call("object.uven_create_bake_material")
material = low.active_material
normal_map = next(node for node in material.node_tree.nodes if node.type == "NORMAL_MAP")
uv_node = next(node for node in material.node_tree.nodes if node.type == "UVMAP")
scenes.record("links", links(material))
scenes.record("space", normal_map.space)
scenes.record("uv map", uv_node.uv_map)
"""
    results = run(blender, script, tmp_path).results

    assert results["links"] == sorted(
        [
            "Normal (Object).Color -> ShaderNodeNormalMap.Color",
            "ShaderNodeBsdfPrincipled.BSDF -> ShaderNodeOutputMaterial.Surface",
            "ShaderNodeNormalMap.Normal -> ShaderNodeBsdfPrincipled.Normal",
            "ShaderNodeUVMap.UV -> Normal (Object).Vector",
            "ShaderNodeUVMap.UV -> Wireframe.Vector",
        ]
    )
    assert results["space"] == "OBJECT"
    assert results["uv map"] == "UVMap"


# A second group whose low-poly already has a material, used by another object as well as by
# the low-poly. The first group's low-poly has its own material, which nothing else uses.
TEXTURED_LOWS = """
write_maps(["NORMAL"])
bpy.ops.mesh.primitive_plane_add(size=2.0, location=(4.0, 0.0, 0.0))
lid = bpy.context.object
lid.name = "lid_low"
lid.modifiers.new("Triangulate", "TRIANGULATE")
shared = bpy.data.materials.new("Shared")
lid.data.materials.append(shared)
bpy.ops.mesh.primitive_cube_add(location=(8.0, 0.0, 0.0))
bpy.context.object.data.materials.append(shared)
own = bpy.data.materials.new("Own")
low.data.materials.append(own)
scenes.make_active([low, high, lid])
scenes.call("object.uven_create_bake_set")
count = len(bpy.data.materials)
"""


# Every low-poly gets the same material or none, so a low-poly with no material is left alone too.
def test_create_material_refuses_to_replace_a_material_unless_asked(blender: Session, tmp_path: Path) -> None:
    script = results_scene(tmp_path) + TEXTURED_LOWS + """
low.data.materials.clear()
scenes.record("result", scenes.call("object.uven_create_bake_material"))
scenes.record("kept", [low.active_material, lid.active_material.name, len(bpy.data.materials) == count])
"""
    outcome = run(blender, script, tmp_path)

    assert outcome.results == {"result": ["ERROR_REPORTED"], "kept": [None, "Shared", True]}
    assert outcome.errors == ["Error: lid_low already has a material"]


# A replaced material stays in the file. Only the one that nothing else uses needs a fake user to be saved.
def test_create_material_replaces_every_low_polys_material_when_asked(blender: Session, tmp_path: Path) -> None:
    script = results_scene(tmp_path) + TEXTURED_LOWS + """
scenes.record("result", scenes.call("object.uven_create_bake_material", replace=True))
scenes.record("assigned", [[slot.material.name for slot in obj.material_slots] for obj in (low, lid)])
scenes.record("own", [own.name in bpy.data.materials, own.use_fake_user, own.users])
scenes.record("shared", [shared.use_fake_user, shared.users])
"""
    results = run(blender, script, tmp_path).results

    assert results["result"] == ["FINISHED"]
    assert results["assigned"] == [["bake_material"], ["bake_material"]]
    assert results["own"] == [True, True, 1]
    assert results["shared"] == [False, 1]


# Background Blender cannot open a dialog, so a stand-in window manager records
# the confirmation it is asked for. Cancelling the dialog never calls `execute`.
def test_create_material_asks_before_replacing_a_material(blender: Session, tmp_path: Path) -> None:
    script = results_scene(tmp_path) + TEXTURED_LOWS + """
from types import SimpleNamespace

class WindowManager:
    def invoke_confirm(self, operator, event, **options):
        scenes.record("dialog", [options["title"], options["message"], options["confirm_text"]])

        return {"CANCELLED"}

cls = scenes.addon("modules.bake.create_bake_material").OBJECT_OT_uven_create_bake_material
operator = scenes.plain_instance(cls)
context = SimpleNamespace(scene=bpy.context.scene, window_manager=WindowManager())
scenes.record("result", sorted(operator.invoke(context, scenes.Event("LEFTMOUSE", "PRESS"))))
scenes.record("replace", operator.replace)
scenes.record("kept", [low.active_material.name, lid.active_material.name, len(bpy.data.materials) == count])
"""
    results = run(blender, script, tmp_path).results

    assert results["dialog"] == [
        "Create Material",
        "Existing materials detected (2). Replace the materials of every low-poly?",
        "Replace",
    ]
    assert results["result"] == ["CANCELLED"]
    assert results["replace"] is True
    assert results["kept"] == ["Own", "Shared", True]


# A map whose file was moved or deleted after the bake has nothing to load.
def test_create_material_needs_a_baked_map_on_disk(blender: Session, tmp_path: Path) -> None:
    script = results_scene(tmp_path) + """
settings.baked_maps = {"NORMAL"}
scenes.record("result", scenes.call("object.uven_create_bake_material"))
scenes.record("material", low.active_material)
"""
    outcome = run(blender, script, tmp_path)

    assert outcome.results == {"result": ["ERROR_REPORTED"], "material": None}
    assert outcome.errors == ["Error: None of the baked maps are in the output folder. Bake them again"]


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
scenes.record("on", preview._preview.handle is not None)
settings.show_map_preview = {enabled}
scenes.record("after", preview._preview.handle is not None)
bpy.ops.wm.read_homefile(use_factory_startup=True)
scenes.record("after loading", preview._preview.handle is not None)
"""
    results = run(blender, script, tmp_path).results

    assert results == {"on": True, "after": enabled, "after loading": False}
