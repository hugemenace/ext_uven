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


import math
import numpy as np

from pathlib import Path
from tests.png_files import read_png
from tests.native_module import NEEDS_GPU
from tooling.lib.blender_session import Session, run


# Each map's file is named `{prefix}_{suffix}.png`, so a changed suffix renames the user's files.
MAP_SUFFIXES = {
    "NORMAL": "normal",
    "NORMAL_OBJECT": "normal_object",
    "POSITION": "position",
    "HEIGHT": "height",
    "MATERIAL_ID": "id",
    "OBJECT_ID": "object_id",
    "WIREFRAME": "wireframe",
    "AMBIENT_OCCLUSION": "ao",
    "THICKNESS": "thickness",
    "BENT_NORMAL": "bent_normal",
    "CURVATURE": "curvature",
    "CONVEXITY": "convexity",
    "CONCAVITY": "concavity",
    "EXPOSURE": "exposure",
    "DERIVATIVE": "derivative",
    "TRANSFER": "transfer",
}

# A low-poly plane and a high-poly plane above it, named so they form one
# group. The low-poly is triangulated by a modifier, as the bake requires.
BAKE_SCENE = """
import bpy

scenes.clear_scene()
bpy.ops.mesh.primitive_plane_add(size=2.0)
low = bpy.context.object
low.name = "panel_low"
low.modifiers.new("Triangulate", "TRIANGULATE")
bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.02))
high = bpy.context.object
high.name = "panel_high"
for name in ("Red", "Blue"):
    high.data.materials.append(bpy.data.materials.new(name))
high.data.polygons[0].material_index = 1
settings = uven_scenes.bake_settings()
# If Follow Pack Resolution is turned off, the packer's size is copied in, so the size is set afterwards.
settings.follow_pack_resolution = False
settings.resolution_x = 64
settings.resolution_y = 64
settings.output_directory = OUTPUT
scenes.make_active([low, high])
"""

# Two bakes of the same map in the same space can differ by a step of the encoding, from rounding in the transforms.
WORLD_TOLERANCE = 1


def bake_scene(folder: Path) -> str:
    return f"OUTPUT = {str(folder) + '/'!r}\n" + BAKE_SCENE


def test_every_map_keeps_its_file_name_and_is_written_as_data(blender: Session, tmp_path: Path) -> None:
    script = """
maps = scenes.addon("modules.lib.bake_maps")
scenes.record("suffixes", {entry.identifier: entry.suffix for entry in maps.MAPS})
scenes.record("srgb", sorted(entry.identifier for entry in maps.MAPS if entry.srgb))
scenes.record("path", uven_scenes.bake_settings().resolve_output_path("normal"))
"""
    results = run(blender, script, tmp_path).results

    assert results["suffixes"] == MAP_SUFFIXES
    assert results["srgb"] == []
    assert results["path"].endswith("bake_normal.png")


# The slots are read from the material index attribute, and must be what each polygon's own `material_index`
# says. A mesh whose faces all use slot 0 has no such attribute, so that case is read as zeros without one.
def test_polygon_materials_match_each_polygons_material_index(blender: Session, tmp_path: Path) -> None:
    script = """
import bpy
import numpy as np
mesh_data = scenes.addon("modules.lib.mesh_data")
scenes.clear_scene()
bpy.ops.mesh.primitive_monkey_add()
mesh = bpy.context.object.data
for name in ("Red", "Green", "Blue"):
    mesh.materials.append(bpy.data.materials.new(name))
for index, polygon in enumerate(mesh.polygons):
    polygon.material_index = index % 3
one_by_one = np.empty(len(mesh.polygons), dtype=np.int32)
mesh.polygons.foreach_get("material_index", one_by_one)
read = mesh_data.polygon_materials(mesh)
scenes.record("slotted", [read.dtype.name, sorted(set(read.tolist())), bool(np.array_equal(read, one_by_one))])
bpy.ops.mesh.primitive_cube_add()
cube = bpy.context.object.data
scenes.record("unslotted", [cube.attributes.get("material_index") is None, mesh_data.polygon_materials(cube).tolist()])
"""
    results = run(blender, script, tmp_path).results

    assert results == {"slotted": ["int32", [0, 1, 2], True], "unslotted": [True, [0, 0, 0, 0, 0, 0]]}


def test_create_bake_set_groups_the_selection_by_name(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
bpy.ops.mesh.primitive_plane_add()
bpy.context.object.name = "panel_high.001"
bpy.ops.mesh.primitive_plane_add()
bpy.context.object.name = "lid_high"
bpy.ops.mesh.primitive_plane_add()
bpy.context.object.name = "Stray"
scenes.make_active(list(bpy.context.scene.objects))
scenes.record("object mode", scenes.polls("object.uven_create_bake_set"))
scenes.record("result", scenes.call("object.uven_create_bake_set"))
groups = [[group.name, group.low.name if group.low else None, sorted(source.object.name for source in group.highs)]
          for group in settings.groups]
scenes.record("groups", groups)
maps = [settings.cage_map, settings.skew_map]
scenes.record("maps", [[image.name, image.colorspace_settings.name, image.use_fake_user] for image in maps])
"""
    outcome = run(blender, script, tmp_path)
    results = outcome.results

    assert results["object mode"] is True
    assert results["result"] == ["FINISHED"]
    assert results["groups"] == [["lid", None, ["lid_high"]], ["panel", "panel_low", ["panel_high", "panel_high.001"]]]
    assert all(colour_space == "Non-Color" and kept for _, colour_space, kept in results["maps"])
    assert "Created a bake set with 2 groups and 3 high-poly meshes" in outcome.output
    assert "'lid' has no selected low-poly" in outcome.output
    assert "Stray match neither suffix and were left out" in outcome.output


# Each group's cage is sized from its own low-poly, after its scale and modifiers. A
# group with no low-poly keeps the property defaults, since there is nothing to measure.
def test_create_bake_set_sizes_each_cage_from_its_low_poly(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
low.scale = (3.0, 4.0, 1.0)
array = low.modifiers.new("Array", "ARRAY")
array.count = 2
bpy.ops.mesh.primitive_plane_add()
bpy.context.object.name = "lid_high"
scenes.make_active([low, high, bpy.context.object])
scenes.call("object.uven_create_bake_set")
cages = {group.name: [round(group.cage_maximum, 5), round(group.cage_inward, 5)] for group in settings.groups}
scenes.record("cages", cages)
scenes.record("minimum", settings.groups["panel"].cage_minimum)
scenes.record("share", scenes.addon("modules.lib.bake_groups").CAGE_SHARE)
"""
    results = run(blender, script, tmp_path).results

    # The array doubles the plane's width before the scale, so the low-poly measures 12 by 8.
    panel = round(math.hypot(12.0, 8.0) * results["share"], 5)

    assert results["cages"] == {"lid": [0.1, 0.1], "panel": [panel, panel]}
    assert results["minimum"] == 0.0


def test_create_bake_set_needs_a_mesh_with_a_suffix(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
low.name = "Plane"
high.name = "Plane.001"
scenes.record("result", scenes.call("object.uven_create_bake_set"))
scenes.record("groups", len(settings.groups))
"""
    outcome = run(blender, script, tmp_path)

    assert outcome.results == {"result": ["CANCELLED"], "groups": 0}
    assert "No selected meshes end in '_low' or '_high'" in outcome.output


def test_clear_bake_set_keeps_the_painted_maps(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
scenes.call("object.uven_create_bake_set")
cage, skew = settings.cage_map.name, settings.skew_map.name
scenes.record("result", scenes.call("object.uven_clear_bake_set"))
scenes.record("groups", len(settings.groups))
scenes.record("images kept", cage in bpy.data.images and skew in bpy.data.images)
scenes.record("empty", scenes.polls("object.uven_clear_bake_set"))
"""
    results = run(blender, script, tmp_path).results

    assert results == {"result": ["FINISHED"], "groups": 0, "images kept": True, "empty": False}


def test_bake_needs_object_mode_and_a_bake_set(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
uven_scenes.fake_gpu()
scenes.record("no set", scenes.polls("object.uven_bake"))
scenes.call("object.uven_create_bake_set")
scenes.record("object", scenes.polls("object.uven_bake"))
scenes.record("edit", scenes.in_edit_mode([low], lambda: scenes.polls("object.uven_bake")))
"""
    results = run(blender, script, tmp_path).results

    assert results == {"no set": False, "object": True, "edit": False}


@NEEDS_GPU
def test_bake_writes_each_map_and_loads_it_as_data(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
import os
scenes.call("object.uven_create_bake_set")
settings.maps = {"NORMAL", "HEIGHT", "MATERIAL_ID", "AMBIENT_OCCLUSION"}
scenes.record("result", scenes.call("object.uven_bake"))
files = sorted(name for name in os.listdir(OUTPUT) if name.endswith(".png"))
scenes.record("files", files)
loaded = {image.name: [image.colorspace_settings.name, image.use_fake_user] for image in bpy.data.images
          if bpy.path.abspath(image.filepath).startswith(OUTPUT)}
scenes.record("loaded", loaded)
legend = scenes.addon("modules.lib.id_masks").read(bpy.data.images.get("bake_id.png"))
scenes.record("legend", [name for name, _ in legend])
scenes.record("stats", [settings.last_maps, settings.last_valid_texels, settings.last_misses])
scenes.record("baked", sorted(settings.baked_maps))
scenes.record("extent", round(settings.last_height_extent, 4))
"""
    outcome = run(blender, script, tmp_path)
    results = outcome.results
    names = ["bake_ao.png", "bake_height.png", "bake_id.png", "bake_normal.png"]

    assert results["result"] == ["FINISHED"]
    assert results["files"] == names
    assert results["loaded"] == {name: ["Non-Color", True] for name in names}
    assert results["legend"] == ["Red", "Blue"]
    assert results["stats"][0] == 4
    assert results["stats"][1] > 0 and results["stats"][2] == 0
    assert results["baked"] == ["AMBIENT_OCCLUSION", "HEIGHT", "MATERIAL_ID", "NORMAL"]
    assert results["extent"] > 0.0
    assert "Fitted Extent to" in outcome.output
    assert "Baked 4 maps at 64 × 64" in outcome.output


@NEEDS_GPU
def test_bake_refuses_a_low_poly_that_is_not_triangulated(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
low.data.polygons  # A quad plane.
bpy.ops.mesh.primitive_plane_add(size=2.0)
quad = bpy.context.object
low.modifiers.clear()
scenes.make_active([low, high])
scenes.call("object.uven_create_bake_set")
settings.maps = {"NORMAL"}
scenes.record("result", scenes.call("object.uven_bake"))
"""
    outcome = run(blender, script, tmp_path)

    assert outcome.results == {"result": ["ERROR_REPORTED"]}
    assert outcome.errors == ["Error: panel_low must be triangulated. Add a Triangulate modifier to fix it"]


@NEEDS_GPU
def test_bake_refuses_a_set_with_no_maps(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
scenes.call("object.uven_create_bake_set")
settings.maps = set()
scenes.record("result", scenes.call("object.uven_bake"))
"""
    outcome = run(blender, script, tmp_path)

    assert outcome.results == {"result": ["ERROR_REPORTED"]}
    assert outcome.errors == ["Error: No maps are selected"]


# An unsaved file has no folder for `//` to be relative to, so Bake is greyed out until the file is saved.
def test_bake_needs_a_saved_file_for_a_relative_output_folder(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
import os
uven_scenes.fake_gpu()
scenes.call("object.uven_create_bake_set")
scenes.record("absolute", scenes.polls("object.uven_bake"))
settings.output_directory = "//textures/"
scenes.record("result", scenes.call("object.uven_bake"))
scenes.record("created", os.path.exists("textures"))
"""
    outcome = run(blender, script, tmp_path)

    assert outcome.results == {"absolute": True, "result": ["ERROR_REPORTED"], "created": False}
    assert outcome.errors == [
        "Operator bpy.ops.object.uven_bake.poll() Save the .blend file, or choose an absolute output folder",
    ]


# A group with no high-poly bakes against its own low-poly.
@NEEDS_GPU
def test_a_group_without_a_high_poly_bakes_against_itself(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
bpy.data.objects.remove(high)
scenes.make_active([low])
scenes.call("object.uven_create_bake_set")
settings.maps = {"AMBIENT_OCCLUSION"}
scenes.record("result", scenes.call("object.uven_bake"))
scenes.record("misses", settings.last_misses)
"""
    outcome = run(blender, script, tmp_path)

    assert outcome.results == {"result": ["FINISHED"], "misses": 0}
    assert "'panel' has no high-poly and will bake against itself" in outcome.output


# An occluder shadows the set without being baked, so a lid over the panel darkens its ambient occlusion.
@NEEDS_GPU
def test_an_occluder_collection_darkens_the_set(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
import numpy as np
scenes.call("object.uven_create_bake_set")
settings.maps = {"AMBIENT_OCCLUSION"}
def mean_occlusion():
    scenes.call("object.uven_bake")
    image = bpy.data.images["bake_ao.png"]
    image.reload()
    pixels = np.empty(len(image.pixels), dtype=np.float32)
    image.pixels.foreach_get(pixels)
    return float(pixels.reshape(-1, 4)[:, 0].mean())
scenes.record("open", mean_occlusion())
bpy.ops.mesh.primitive_plane_add(size=4.0, location=(0.0, 0.0, 0.2))
lid = bpy.context.object
shadows = bpy.data.collections.new("Shadows")
bpy.context.scene.collection.children.link(shadows)
shadows.objects.link(lid)
settings.occluders = shadows
scenes.record("covered", mean_occlusion())
"""
    results = run(blender, script, tmp_path).results

    assert results["covered"] < results["open"]


# A painted map records the UV layout it was painted on, and its colour space must be
# Non-Color for the paint to be read as weights. The bake warns about both and still bakes.
@NEEDS_GPU
def test_the_bake_warns_about_a_painted_map_it_cannot_trust(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
import numpy as np
scenes.call("object.uven_create_bake_set")
settings.maps = {"NORMAL"}
paint_maps = scenes.addon("modules.lib.paint_maps")
paint_maps.stamp_uv_state(settings.cage_map, np.zeros(8, dtype=np.float32))
settings.skew_map.colorspace_settings.name = "sRGB"
scenes.record("result", scenes.call("object.uven_bake"))
"""
    outcome = run(blender, script, tmp_path)

    assert outcome.results == {"result": ["FINISHED"]}
    assert "bake_cage was painted on a different UV layout" in outcome.output
    assert "bake_skew should use the Non-Color color space" in outcome.output


# With Debug Timings on, the bake prints where its time went and writes the same figures beside the maps.
@NEEDS_GPU
def test_debug_timings_print_and_save_the_bake_profile(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
import os
import json
module = scenes.module_name()
preferences = bpy.context.preferences.addons[module].preferences
preferences.debug_timings = True
scenes.call("object.uven_create_bake_set")
settings.maps = {"NORMAL", "HEIGHT"}
scenes.record("result", scenes.call("object.uven_bake"))
profiles = [name for name in os.listdir(OUTPUT) if name.startswith("uven-profile-")]
scenes.record("profiles", len(profiles))
with open(os.path.join(OUTPUT, profiles[0]), encoding="utf-8") as handle:
    scenes.record("context", json.load(handle)["context"]["maps"])
"""
    outcome = run(blender, script, tmp_path)

    assert outcome.results == {"result": ["FINISHED"], "profiles": 1, "context": ["NORMAL", "HEIGHT"]}
    assert "[uven] Profile written to" in outcome.output


# A World map stores directions, and positions within a cube centred on the high-poly's bounds, so moving the
# objects together leaves it the same and only a rotation changes it. In Object space a rotation changes nothing.
@NEEDS_GPU
def test_only_a_rotation_changes_a_world_space_map(blender: Session, tmp_path: Path) -> None:
    script = bake_scene(tmp_path) + """
import os
scenes.call("object.uven_create_bake_set")
settings.maps = {"POSITION", "NORMAL_OBJECT"}
# The high-poly is parented to the low-poly, so the two move and rotate as one. The rays start halfway up the
# cage on a new set, so the cage is raised past the high-poly for every ray to hit it, and none to fall back to
# the closest surface, which is searched along fixed directions in the scene.
high.parent = low
settings.groups[0].cage_maximum = 0.05
def bake(name, space, location=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0)):
    settings.position_space = space
    settings.normal_space = space
    settings.output_directory = os.path.join(OUTPUT, name) + "/"
    low.location = location
    low.rotation_euler = rotation
    scenes.record(name, [scenes.call("object.uven_bake"), settings.last_recovered + settings.last_nearest])
bake("world", "WORLD")
bake("world_moved", "WORLD", location=(3.0, -2.0, 1.0))
bake("world_rotated", "WORLD", rotation=(0.4, 0.0, 0.0))
bake("object", "OBJECT")
bake("object_rotated", "OBJECT", rotation=(0.4, 0.0, 0.0))
"""
    results = run(blender, script, tmp_path).results

    assert all(result == [["FINISHED"], 0] for result in results.values())

    def difference(first: str, second: str, suffix: str) -> int:
        before = read_png(tmp_path / first / f"bake_{suffix}.png").astype(np.int32)
        after = read_png(tmp_path / second / f"bake_{suffix}.png").astype(np.int32)

        return int(np.abs(before - after).max())

    for suffix in ("position", "normal_object"):
        assert difference("world", "world_moved", suffix) <= WORLD_TOLERANCE
        assert difference("object", "object_rotated", suffix) <= WORLD_TOLERANCE
        assert difference("world", "world_rotated", suffix) > WORLD_TOLERANCE


# The ray outcome map is turned on beside the ray counts and not chosen with the maps. It is baked with
# them and can be previewed, and Create Material leaves it out, because it is not for use in a game.
@NEEDS_GPU
def test_the_ray_outcome_map_is_baked_and_previewed_but_left_out_of_the_material(
    blender: Session, tmp_path: Path
) -> None:
    script = bake_scene(tmp_path) + """
import os
bake_maps = scenes.addon("modules.lib.bake_maps")
scenes.call("object.uven_create_bake_set")
settings.maps = {"NORMAL"}
settings.ray_outcome_map = True
scenes.record("result", scenes.call("object.uven_bake"))
scenes.record("files", sorted(name for name in os.listdir(OUTPUT) if name.endswith(".png")))
scenes.record("baked", sorted(settings.baked_maps))
settings.preview_map = "RAY_OUTCOME"
scenes.record("previewed", bake_maps.find_map_image(settings, bake_maps.RAY_OUTCOME) is not None)
scenes.record("material", scenes.call("object.uven_create_bake_material"))
nodes = low.active_material.node_tree.nodes
scenes.record("images", sorted(node.label for node in nodes if node.type == "TEX_IMAGE"))
"""
    results = run(blender, script, tmp_path).results

    assert results == {
        "result": ["FINISHED"],
        "files": ["bake_normal.png", "bake_ray_outcomes.png"],
        "baked": ["NORMAL", "RAY_OUTCOME"],
        "previewed": True,
        "material": ["FINISHED"],
        "images": ["Normal"],
    }
