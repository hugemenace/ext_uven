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


from pathlib import Path
from tests.png_files import read_png
from tooling.lib.blender_session import Session, run
from tests.bake_scenes import EIGHT_BIT_MAXIMUM, texel_values


COLOUR = (0.2, 0.4, 0.6)

# The sRGB transfer function's linear segment, its slope, and the power curve above it.
SRGB_LINEAR_LIMIT = 0.0031308
SRGB_LINEAR_SLOPE = 12.92
SRGB_SCALE = 1.055
SRGB_OFFSET = 0.055
SRGB_EXPONENT = 1.0 / 2.4

# The sheet is small, so the bake is quick and every texel is inside the plane's single UV island.
SHADER_SCENE = """
import bpy

scenes.clear_scene()
bpy.ops.mesh.primitive_plane_add(size=2.0)
panel = bpy.context.object
panel.name = "panel"
panel.modifiers.new("Triangulate", "TRIANGULATE")
material = bpy.data.materials.new("Paint")
material.use_nodes = True
principled = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
principled.inputs["Base Color"].default_value = (*COLOUR, 1.0)
panel.data.materials.append(material)
settings = bpy.context.scene.uven.shader_bake
settings.target_object = panel
settings.follow_baker_resolution = False
settings.resolution_x = 16
settings.resolution_y = 16
settings.output_directory = OUTPUT
settings.prefix = "panel"
scenes.make_active([panel])
"""


def shader_scene(folder: Path) -> str:
    return f"OUTPUT = {str(folder) + '/'!r}\nCOLOUR = {COLOUR!r}\n" + SHADER_SCENE


def srgb_code(value: float) -> int:
    if value <= SRGB_LINEAR_LIMIT:
        encoded = value * SRGB_LINEAR_SLOPE
    else:
        encoded = SRGB_SCALE * value**SRGB_EXPONENT - SRGB_OFFSET

    return round(encoded * EIGHT_BIT_MAXIMUM)


def test_add_output_names_each_new_output_uniquely(blender: Session, tmp_path: Path) -> None:
    script = shader_scene(tmp_path) + """
for preset in ("albedo", "albedo", "normal", "EMPTY", "EMPTY"):
    scenes.call("node.uven_add_output", preset=preset)
scenes.record("names", [output.name for output in settings.outputs])
scenes.record("active", settings.active_output_index)
scenes.record("normal", [settings.outputs["normal"].bit_depth, settings.outputs["normal"].dither])
"""
    results = run(blender, script, tmp_path).results

    assert results["names"] == ["albedo", "albedo_1", "normal", "output", "output_1"]
    assert results["active"] == 4
    assert results["normal"] == ["16", "NORMAL_MAP"]


def test_outputs_can_be_moved_and_removed(blender: Session, tmp_path: Path) -> None:
    script = shader_scene(tmp_path) + """
scenes.record("remove empty", scenes.polls("node.uven_remove_output"))
for preset in ("albedo", "normal"):
    scenes.call("node.uven_add_output", preset=preset)
scenes.record("move", scenes.call("node.uven_move_output", offset=-1))
scenes.record("moved", [[output.name for output in settings.outputs], settings.active_output_index])
scenes.record("past the top", scenes.call("node.uven_move_output", offset=-1))
scenes.record("remove", scenes.call("node.uven_remove_output"))
scenes.record("left", [[output.name for output in settings.outputs], settings.active_output_index])
scenes.record("move one", scenes.polls("node.uven_move_output"))
"""
    results = run(blender, script, tmp_path).results

    assert results["remove empty"] is False
    assert results["move"] == ["FINISHED"]
    assert results["moved"] == [["normal", "albedo"], 0]
    assert results["past the top"] == ["CANCELLED"]
    assert results["remove"] == ["FINISHED"]
    assert results["left"] == [["albedo"], 0]
    assert results["move one"] is False


def test_the_shader_bake_needs_a_target_and_an_enabled_output(blender: Session, tmp_path: Path) -> None:
    script = shader_scene(tmp_path) + """
scenes.record("no outputs", scenes.polls("object.uven_bake_shader"))
scenes.call("node.uven_add_output", preset="albedo")
scenes.record("ready", scenes.polls("object.uven_bake_shader"))
settings.outputs[0].enabled = False
scenes.record("disabled", scenes.polls("object.uven_bake_shader"))
settings.outputs[0].enabled = True
settings.target_object = None
scenes.record("no target", scenes.polls("object.uven_bake_shader"))
"""
    results = run(blender, script, tmp_path).results

    assert results == {"no outputs": False, "ready": True, "disabled": False, "no target": False}


# A Base Color that is not linked is the same everywhere, so it is written without asking Cycles to shade it.
def test_a_constant_socket_is_written_without_cycles(blender: Session, tmp_path: Path) -> None:
    script = shader_scene(tmp_path) + """
scenes.call("node.uven_add_output", preset="albedo")
# Dithering moves texels by up to one code, so it is turned off to give one value.
settings.outputs["albedo"].dither = "NONE"
materials = sorted(material.name for material in bpy.data.materials)
scenes.record("result", scenes.call("object.uven_bake_shader"))
scenes.record("sockets", settings.last_sockets)
scenes.record("outputs", settings.last_outputs)
scenes.record("copies removed", sorted(material.name for material in bpy.data.materials) == materials)
"""
    outcome = run(blender, script, tmp_path)
    image = read_png(tmp_path / "panel_albedo.png")

    assert outcome.results["result"] == ["FINISHED"]
    assert outcome.results["sockets"] == 1
    assert outcome.results["outputs"] == 1
    assert outcome.results["copies removed"] is True
    assert texel_values(image).tolist() == [[srgb_code(value) for value in COLOUR]]
    assert "Baked 1 texture at 16 × 16" in outcome.output


# Blender does not save an image with no users, so an output that no material uses yet needs a fake user.
def test_an_output_texture_is_loaded_with_a_fake_user(blender: Session, tmp_path: Path) -> None:
    script = shader_scene(tmp_path) + """
scenes.call("node.uven_add_output", preset="albedo")
scenes.call("object.uven_bake_shader")
image = next(image for image in bpy.data.images if image.filepath.endswith("panel_albedo.png"))
scenes.record("loaded", [image.colorspace_settings.name, image.use_fake_user])
"""
    outcome = run(blender, script, tmp_path)

    assert outcome.results["loaded"] == ["sRGB", True]


# Cycles shades a linked socket, and the result must match the same colour given as a constant.
def test_a_linked_socket_is_shaded_by_cycles_and_the_scene_is_restored(blender: Session, tmp_path: Path) -> None:
    script = shader_scene(tmp_path) + """
tree = material.node_tree
rgb = tree.nodes.new("ShaderNodeRGB")
rgb.outputs[0].default_value = (*COLOUR, 1.0)
tree.links.new(rgb.outputs[0], principled.inputs["Base Color"])
scene = bpy.context.scene
before = [scene.render.engine, scene.view_settings.view_transform, scene.render.bake.margin]
scenes.call("node.uven_add_output", preset="albedo")
# Dithering moves texels by up to one code, so it is turned off to give one value.
settings.outputs["albedo"].dither = "NONE"
materials = sorted(material.name for material in bpy.data.materials)
scenes.record("result", scenes.call("object.uven_bake_shader"))
scenes.record("restored", [scene.render.engine, scene.view_settings.view_transform, scene.render.bake.margin] == before)
scenes.record("slot", panel.material_slots[0].material.name)
scenes.record("copies removed", sorted(material.name for material in bpy.data.materials) == materials)
"""
    outcome = run(blender, script, tmp_path)
    image = read_png(tmp_path / "panel_albedo.png")

    assert outcome.results["result"] == ["FINISHED"]
    assert outcome.results["restored"] is True
    assert outcome.results["slot"] == "Paint"
    assert outcome.results["copies removed"] is True
    assert texel_values(image).tolist() == [[srgb_code(value) for value in COLOUR]]
    assert "View Transform set to Standard for the bake, then restored" in outcome.output


# A Baked Map source reads the map baker's file. The file is written here, so the test needs no GPU.
def test_a_baked_map_source_reads_the_map_bakers_file(blender: Session, tmp_path: Path) -> None:
    script = shader_scene(tmp_path) + """
import numpy as np
baker = uven_scenes.bake_settings()
baker.output_directory = OUTPUT
occlusion = bpy.data.images.new("occlusion", 16, 16)
occlusion.pixels.foreach_set(np.tile(np.array([0.25, 0.25, 0.25, 1.0], dtype=np.float32), 16 * 16))
occlusion.filepath_raw = baker.resolve_output_path("ao")
occlusion.file_format = "PNG"
occlusion.save()
principled.inputs["Roughness"].default_value = 0.5
principled.inputs["Metallic"].default_value = 1.0
scenes.call("node.uven_add_output", preset="mixmap")
# 0.5 falls exactly between two 8-bit codes, so dithering is turned off to give one value.
settings.outputs["mixmap"].dither = "NONE"
scenes.record("result", scenes.call("object.uven_bake_shader"))
"""
    outcome = run(blender, script, tmp_path)
    image = read_png(tmp_path / "panel_mixmap.png")

    assert outcome.results["result"] == ["FINISHED"]
    assert texel_values(image).tolist() == [[round(0.25 * EIGHT_BIT_MAXIMUM), round(0.5 * EIGHT_BIT_MAXIMUM), 255]]


def test_an_output_whose_map_is_not_baked_is_skipped(blender: Session, tmp_path: Path) -> None:
    script = shader_scene(tmp_path) + """
uven_scenes.bake_settings().output_directory = OUTPUT
scenes.call("node.uven_add_output", preset="mixmap")
scenes.record("result", scenes.call("object.uven_bake_shader"))
scenes.record("outputs", settings.last_outputs)
"""
    outcome = run(blender, script, tmp_path)

    assert outcome.results == {"result": ["ERROR_REPORTED"], "outputs": 0}
    assert "bake_ao.png has not been baked yet" in outcome.output
    assert "Skipped 'mixmap'. R has no source to read" in outcome.output
    assert outcome.errors == ["Error: All 1 output textures were skipped. See the Info log"]


def test_the_shader_bake_refuses_a_target_that_is_not_triangulated(blender: Session, tmp_path: Path) -> None:
    script = shader_scene(tmp_path) + """
panel.modifiers.clear()
scenes.call("node.uven_add_output", preset="albedo")
scenes.record("result", scenes.call("object.uven_bake_shader"))
"""
    outcome = run(blender, script, tmp_path)

    assert outcome.results == {"result": ["ERROR_REPORTED"]}
    assert outcome.errors == ["Error: panel must be triangulated. Add a Triangulate modifier to fix it"]


# An unsaved file has no folder for `//` to be relative to, so Bake is greyed out until the file is saved.
def test_the_shader_bake_needs_a_saved_file_for_a_relative_output_folder(blender: Session, tmp_path: Path) -> None:
    script = shader_scene(tmp_path) + """
import os
scenes.call("node.uven_add_output", preset="albedo")
scenes.record("absolute", scenes.polls("object.uven_bake_shader"))
settings.output_directory = "//textures/"
scenes.record("result", scenes.call("object.uven_bake_shader"))
scenes.record("created", os.path.exists("textures"))
"""
    outcome = run(blender, script, tmp_path)

    assert outcome.results == {"absolute": True, "result": ["ERROR_REPORTED"], "created": False}
    assert outcome.errors == [
        "Operator bpy.ops.object.uven_bake_shader.poll() Save the .blend file, or choose an absolute output folder",
    ]


def test_the_shader_bake_refuses_a_target_without_a_node_material(blender: Session, tmp_path: Path) -> None:
    script = shader_scene(tmp_path) + """
panel.data.materials.clear()
scenes.call("node.uven_add_output", preset="albedo")
scenes.record("result", scenes.call("object.uven_bake_shader"))
"""
    outcome = run(blender, script, tmp_path)

    assert outcome.results == {"result": ["ERROR_REPORTED"]}
    assert outcome.errors == ["Error: panel has no node-based material to bake"]
